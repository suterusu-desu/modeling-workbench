"""Offline, content-addressed batch ingest for provider-exported raw GLBs."""

import base64
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

from filelock import FileLock

from .. import blender, workspace
from ..shape_rig import read_glb
from .packs import SLOTS, sha

AREA = "exports/tripo-bakeoff-v2"
TAGS = ("tripo-h3.5-4view", "tripo-h3.5-3view", "hy3d-3.6", "v1-baseline")


def key(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def object_at(items, index, name):
    if type(index) is not int or not 0 <= index < len(items):
        raise ValueError(f"Invalid glTF {name} index")
    return items[index]


def self_contained(path):
    """Check the GLB container and local resource ranges before opening it with Blender."""
    doc, data = read_glb(path)
    if doc.get("asset", {}).get("version") != "2.0":
        raise ValueError("Expected glTF 2.0")

    def resources(node):
        if isinstance(node, list):
            for child in node:
                resources(child)
        elif isinstance(node, dict):
            for k, v in node.items():
                if k == "uri":
                    if not isinstance(v, str) or not re.fullmatch(
                        r"data:[a-zA-Z0-9.+/-]+;base64,[A-Za-z0-9+/]*={0,2}", v
                    ):
                        raise ValueError("External resource URI in raw GLB")
                    base64.b64decode(v.partition(",")[2], validate=True)
                else:
                    resources(v)

    resources(doc)
    buffers = doc.get("buffers", [])
    if (
        len(buffers) != 1
        or "uri" in buffers[0]
        or type(buffers[0].get("byteLength")) is not int
    ):
        raise ValueError("Expected one embedded binary GLB buffer")
    n = buffers[0]["byteLength"]
    if n <= 0 or not 0 <= len(data) - n <= 3:
        raise ValueError("GLB binary length mismatch")
    views = doc.get("bufferViews", [])
    for v in views:
        size = v.get("byteLength")
        off = v.get("byteOffset", 0)
        if (
            v.get("buffer") != 0
            or type(size) is not int
            or type(off) is not int
            or min(off, size) < 0
            or not size
            or off + size > n
        ):
            raise ValueError("Invalid glTF bufferView range")
    accessors = doc.get("accessors", [])
    components = {
        "SCALAR": 1,
        "VEC2": 2,
        "VEC3": 3,
        "VEC4": 4,
        "MAT2": 4,
        "MAT3": 9,
        "MAT4": 16,
    }
    sizes = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
    for a in accessors:
        cnt = a.get("count")
        if (
            type(cnt) is not int
            or cnt <= 0
            or a.get("type") not in components
            or a.get("componentType") not in sizes
        ):
            raise ValueError("Invalid glTF accessor")
        if "bufferView" in a:
            v = object_at(views, a["bufferView"], "bufferView")
            b = sizes[a["componentType"]]
            width = b * components[a["type"]]
            if a["type"].startswith("MAT"):
                columns = int(a["type"][-1])
                width = columns * ((columns * b + 3) // 4 * 4)
            stride = v.get("byteStride", width)
            off = a.get("byteOffset", 0)
            if (
                type(stride) is not int
                or stride < width
                or type(off) is not int
                or off < 0
                or off + (cnt - 1) * stride + width > v["byteLength"]
            ):
                raise ValueError("Accessor exceeds its bufferView")
    meshes = doc.get("meshes", [])
    faces = 0
    for m in meshes:
        for p in m.get("primitives", []):
            pos = object_at(
                accessors, p.get("attributes", {}).get("POSITION"), "POSITION"
            )
            if pos["type"] != "VEC3":
                raise ValueError("Expected three position components")
            for a in p["attributes"].values():
                object_at(accessors, a, "vertex attribute")
            if "indices" in p:
                object_at(accessors, p["indices"], "indices")
            if p.get("mode", 4) in (4, 5, 6):
                faces += 1
    if not faces:
        raise ValueError("No triangle primitives in raw GLB")
    for image in doc.get("images", []):
        if "uri" not in image:
            object_at(views, image.get("bufferView"), "image view")
    return {
        "meshes": len(meshes),
        "triangle_primitives": faces,
        "embedded_images": len(doc.get("images", [])),
        "gltf_generator": doc["asset"].get("generator"),
        "binary_bytes": n,
    }


def inbox_file(base, name, suffix):
    if (
        not isinstance(name, str)
        or Path(name).is_absolute()
        or ".." in Path(name).parts
    ):
        raise ValueError("Expected an inbox-relative file")
    path = (base / name).resolve(strict=True)
    if (
        not path.is_relative_to(base)
        or path.suffix.lower() != suffix
        or not path.is_file()
    ):
        raise ValueError("Invalid inbox file")
    return path


def validate_entry(item, base, root):
    if not isinstance(item, dict):
        raise TypeError("Expected candidate object")
    allowed = {
        "file",
        "project_file",
        "slot",
        "generator",
        "model",
        "settings",
        "sha256",
        "recipe",
        "project_recipe",
        "job_id",
    }
    if set(item) - allowed:
        raise ValueError(
            "Unknown candidate manifest fields: " + str(sorted(set(item) - allowed))
        )
    tag = item.get("generator")
    settings = item.get("settings")
    model = item.get("model")
    if (
        not isinstance(tag, str)
        or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", tag)
        or item.get("slot") not in SLOTS
    ):
        raise ValueError("Expected a generator tag and known subject slot")
    if (
        not isinstance(model, str)
        or not model.strip()
        or not isinstance(settings, dict)
    ):
        raise ValueError("Declare the model and a settings object")
    if tag.startswith("tripo-h3.5-") and (
        not re.search(r"3[.]5", model) or re.search(r"3[.]1", model)
    ):
        raise ValueError("Tripo H3.5 provenance conflicts with declared model")
    if tag == "hy3d-3.6" and "3.6" not in model:
        raise ValueError("Hy3D 3.6 provenance conflicts with declared model")
    if "sha256" in item and not re.fullmatch(r"[0-9a-f]{64}", str(item["sha256"])):
        raise ValueError("Invalid source SHA-256")
    if "file" in item and "project_file" in item:
        raise ValueError("Declare one input location")
    if "project_file" in item:
        if tag != "v1-baseline":
            raise ValueError(
                "Project candidate paths are reserved for an existing v1 baseline"
            )
        source = workspace.local(root, item["project_file"]).resolve(strict=True)
        if source.parent != root / "candidates" or source.suffix.lower() != ".glb":
            raise ValueError("Expected a raw GLB in the project's candidates directory")
    else:
        source = inbox_file(base, item.get("file"), ".glb")
    if tag.startswith("tripo-h3.5-") and "views" in settings:
        expected = {"tripo-h3.5-3view": 3, "tripo-h3.5-4view": 4}.get(tag)
        supplied = settings["views"]
        count = len(supplied) if isinstance(supplied, list) else supplied
        if expected and count != expected:
            raise ValueError("Generator tag conflicts with the declared view count")

    metadata = {
        k: item[k]
        for k in ("slot", "generator", "model", "settings", "job_id")
        if k in item
    }
    if "recipe" in item or "project_recipe" in item:
        if "project_recipe" in item:
            if "recipe" in item:
                raise ValueError("Choose one recipe location")
            recipe = workspace.local(root, item["project_recipe"])
            handoff = root / "turnaround/tripo-v2/studio-upload"
            if recipe.parent.parent != handoff or recipe.name != "recipe.json":
                raise ValueError("Expected the published slot handoff recipe")
        else:
            recipe = inbox_file(base, item["recipe"], ".json")
        document = json.loads(recipe.read_text(encoding="utf8"))
        if (
            not isinstance(document, dict)
            or not document
            or document.get("slot", item["slot"]) != item["slot"]
        ):
            raise ValueError("Handoff recipe does not match the candidate slot")
        if document.get("format") != "studio-handoff/2" or tag not in document.get(
            "providers", {}
        ):
            raise ValueError(
                "Expected a published handoff recipe for the declared generator"
            )
        metadata["recipe_sha256"] = sha(recipe)
        metadata["recipe_settings"] = document["providers"][tag]
    return source, metadata


def ingest_batch(root, manifest, *, seam_mm=None):
    root = Path(root).resolve(strict=True)
    path = Path(manifest)
    if not path.is_absolute():
        path = root / path
    path = path.resolve(strict=True)
    blob = path.read_bytes()
    return _ingest_document(root, path.parent, blob, seam_mm)


def _ingest_document(root, base_inputs, blob, seam_mm):
    doc = json.loads(blob)
    if (
        doc.get("format") != "tripo-inbox/1"
        or not isinstance(doc.get("candidates"), list)
        or not doc["candidates"]
    ):
        raise ValueError("Expected tripo-inbox/1 with one or more candidates")
    if seam_mm is not None and (
        type(seam_mm) not in (int, float) or not math.isfinite(seam_mm) or seam_mm <= 0
    ):
        raise ValueError("Seam distance must be a positive number of millimetres")
    manifest_sha = hashlib.sha256(blob).hexdigest()
    entries = [validate_entry(e, base_inputs, root) for e in doc["candidates"]]
    workspace.read(root)
    base = workspace.local(root, AREA)
    base.mkdir(parents=True, exist_ok=True)
    assets = workspace.local(root, AREA + "/assets")
    assets.mkdir(exist_ok=True)
    with (
        FileLock(str(base / ".ingest.lock"), timeout=180),
        tempfile.TemporaryDirectory(dir=base, prefix=".ingest-") as tmp,
    ):
        state = workspace.read(root).get("tripo_bakeoff", {})
        prior = state.get("candidates", {})
        batch = []
        additions = {}
        staged = {}
        for index, (source, metadata) in enumerate(entries):
            digest = sha(source)
            if doc["candidates"][index].get("sha256", digest) != digest:
                raise ValueError(f"Source SHA-256 mismatch for {source.name}")
            record_id = key(dict(metadata, sha256=digest))
            batch.append(
                {
                    "id": record_id,
                    "file": doc["candidates"][index].get(
                        "file", doc["candidates"][index].get("project_file")
                    ),
                }
            )
            dst = assets / (digest + ".glb")
            if dst.exists() and sha(dst) != digest:
                raise ValueError("Content-addressed source changed")
            if digest not in staged and not dst.exists():
                copy = Path(tmp) / (digest + ".glb")
                shutil.copyfile(source, copy)
                if sha(copy) != digest:
                    raise ValueError("Source changed during import")
                staged[digest] = copy
            current = additions.get(record_id, prior.get(record_id))
            if current and (
                seam_mm is None or str(float(seam_mm)) in current.get("seam_checks", {})
            ):
                continue
            raw = staged.get(digest, dst)
            structure = self_contained(raw)
            native = blender.run(
                {
                    "source": str(raw),
                    "output": tmp,
                    "tripo_raw": "inspect",
                    "seam_mm": seam_mm,
                },
                timeout=175,
            )
            record = dict(
                current or {},
                **metadata,
                id=record_id,
                sha256=digest,
                source=workspace.relative(root, dst),
                glb=structure,
                native={k: v for k, v in native.items() if k != "seam"},
            )
            if seam_mm is not None:
                record["seam_checks"] = {
                    **record.get("seam_checks", {}),
                    str(float(seam_mm)): native["seam"],
                }
            additions[record_id] = record
        receipt = {"manifest_sha256": manifest_sha, "files": batch}
        if (
            not additions
            and state.get("batches", {}).get(manifest_sha) == receipt
            and not staged
        ):
            return receipt
        for digest, src in staged.items():
            os.replace(src, assets / (digest + ".glb"))
        with workspace.change(root) as s:
            registry = s.setdefault("tripo_bakeoff", {})
            registry.setdefault("candidates", {}).update(additions)
            registry.setdefault("batches", {})[manifest_sha] = receipt
        return receipt


def discover_inbox(root):
    """Consume a manifest and unambiguously named raw exports without editing the drop."""
    root = Path(root).resolve(strict=True)
    inbox = workspace.local(root, "candidates/tripo-v2-inbox")
    if not inbox.is_dir():
        return None, []
    entries = []
    for control in sorted(inbox.rglob("manifest.json")):
        if control.resolve() != control:
            raise ValueError("Redirected Tripo inbox manifest")
        doc = json.loads(control.read_bytes())
        if doc.get("format") != "tripo-inbox/1" or not isinstance(
            doc.get("candidates"), list
        ):
            raise ValueError("Invalid Tripo inbox manifest: " + str(control.name))
        for source_entry in doc["candidates"]:
            e = dict(source_entry)
            e["file"] = (
                inbox_file(control.parent, e.get("file"), ".glb")
                .relative_to(inbox)
                .as_posix()
            )
            if "recipe" in e:
                e["recipe"] = (
                    inbox_file(control.parent, e["recipe"], ".json")
                    .relative_to(inbox)
                    .as_posix()
                )
            entries.append(e)
    listed = set()
    for e in entries:
        name = e.get("file")
        path = inbox_file(inbox, name, ".glb")
        if path in listed:
            raise ValueError(f"Ambiguous duplicate inbox declaration for {name}")
        listed.add(path)
    for path in sorted(inbox.rglob("*")):
        if (
            not path.is_file()
            or path.suffix.lower() != ".glb"
            or path.resolve() in listed
        ):
            continue
        match = re.fullmatch(
            r"([a-z0-9-]+)__(tripo-h3\.5-[34]view|hy3d-3\.6)", path.stem
        )
        if not match or match[1] not in SLOTS:
            raise ValueError(
                f"Ambiguous inbox file {path.name}. Use <slot>__<generator>.glb or declare its provenance in manifest.json"
            )
        slot, tag = match.groups()
        count = 3 if tag == "tripo-h3.5-3view" else 4
        item = {
            "file": path.relative_to(inbox).as_posix(),
            "generator": tag,
            "slot": slot,
            "model": "Hy3D 3.6" if tag == "hy3d-3.6" else "Tripo H3.5 Preview",
            "settings": {
                "views": count,
                "provenance": "Slot, model and view count declared by export filename. Other executed settings unreported.",
            },
        }
        name = slot + "-3view" if count == 3 else slot
        recipe = root / "turnaround/tripo-v2/studio-upload" / name / "recipe.json"
        if recipe.is_file():
            item["project_recipe"] = workspace.relative(root, recipe)
        entries.append(item)
    if not entries:
        return None, []
    blob = json.dumps(
        {"format": "tripo-inbox/1", "candidates": entries},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return _ingest_document(root, inbox, blob, None), sorted(
        {r["slot"] for r in entries}
    )
