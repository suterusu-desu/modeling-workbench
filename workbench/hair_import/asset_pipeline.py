"""Local artist hair workflow. Scalp and facial geometry always come from a named asset."""

import hashlib
import json
from pathlib import Path
import os
from tempfile import TemporaryDirectory

from filelock import FileLock

from ..trials import fingerprint
from .pipeline import blender_call

STAGES = ("import", "edit", "verify", "export", "review")


def add_cli(commands):
    parser = commands.add_parser(
        "hero-hair",
        description="Canonical realistic scalp and facial hair starts with private artist-authored cards or curves. Import, edit, verify against five poses, and export locally.",
        help="Canonical realistic hair: import and edit artist cards and grooms",
    )
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument(
        "recipe",
        type=Path,
        help="Private JSON case with an actor, named artist layers, poses and cameras",
    )
    parser.add_argument("--threads", type=int, default=16, help="CPU Cycles threads")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_record(file, data):
    tmp = file.with_name(file.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    os.replace(tmp, file)


def sources(cfg):
    files = [
        Path(cfg[k])
        for k in (
            "actor",
            "surface",
            "dna",
            "rest",
            "topology",
            "contract",
            "cameras",
            "landmarks",
        )
        if k in cfg
    ]
    files.extend(map(Path, cfg["poses"].values()))
    for layer in cfg["layers"]:
        files.extend(map(Path, layer.get("photo_masks", {}).values()))
        if "source" in layer:
            files.append(Path(layer["source"]))
        files.extend(
            Path(e["offsets_m"]) for e in layer.get("edits", []) if "offsets_m" in e
        )
    tables = [
        cfg.get("card_maps", {}),
        *(a["channels"] for a in cfg.get("atlases", {}).values()),
    ]
    for table in tables:
        files.extend(
            Path(c if isinstance(c, str) else c["file"]) for c in table.values()
        )
    return digest({str(p): fingerprint(p) for p in sorted(set(files))})


def import_inputs(cfg):
    """Changing a brush, optical control or review label does not reimport a donor."""
    base = {
        k: cfg[k]
        for k in (
            "actor",
            "surface",
            "rest",
            "topology",
            "dna",
            "dna_sha256",
            "head_object",
            "poses",
            "rigid_vertices",
        )
        if k in cfg
    }
    base["layers"] = [
        {
            k: item[k]
            for k in ("name", "objects", "source", "role", "transform")
            if k in item
        }
        for item in cfg["layers"]
    ]
    return {"recipe": digest(base), "sources": sources(base)}


def captured_inputs(root, cfg):
    files = [root / "qualified/objects.json"]
    for layer in cfg["layers"]:
        for name in layer["objects"]:
            files.append(root / "qualified" / (name + ".npz"))
            if layer["role"] != "cards":
                files.append(root / "bindings" / (name + ".npz"))
    return digest({p.relative_to(root).as_posix(): fingerprint(p) for p in files})


def require_record(root, name, expected):
    file = root / (name + ".json")
    record = json.loads(file.read_text(encoding="utf8")) if file.is_file() else {}
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Run hero-hair {name} on the current inputs first")


def deploy(path, root, roles, scene, threads):
    """Validate a fresh file set before replacing the previous private delivery."""
    dst = root / "deployment"
    previous = root / ".previous-hero-deployment"
    if previous.exists():
        if not dst.exists():
            previous.rename(dst)
        else:
            raise ValueError(f"Recover the interrupted prior delivery at {previous}")
    with TemporaryDirectory(dir=root, prefix=".artist-hair-") as staging:
        temp = Path(staging)
        new = temp / "new"
        new.mkdir()
        if "cards" in roles:
            from .channels import prepare
            from .card_check import check

            prepare(path, new)
            blender_call("card_delivery", "export", [path, new], scene=scene, threads=2)
            check(path, new)
        if roles - {"cards", "guides"}:
            from .lss_delivery import emit

            emit(path, new)
        outputs = {
            p.relative_to(new).as_posix(): fingerprint(p)
            for p in sorted(new.rglob("*"))
            if p.is_file()
        }
        if dst.exists():
            receipt = root / "export.json"
            if receipt.exists():
                known = json.loads(receipt.read_text())["files"]
                extra = {
                    p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_file()
                } - set(known)
                if extra:
                    raise ValueError(
                        f"Preserve the additional files in the previous delivery: {sorted(extra)}"
                    )
            else:
                raise ValueError(
                    f"Use a fresh case or move the untracked delivery at {dst}"
                )
            dst.rename(previous)
        try:
            new.rename(dst)
        except BaseException:
            if previous.exists():
                previous.rename(dst)
            raise
        if previous.exists():
            previous.rename(temp / "previous")
        return outputs


def assert_clearance(poses, required):
    if not poses or any(set(rows) != set(required) for rows in poses.values()):
        raise ValueError("Incomplete pose clearance evidence")
    for name, rows in poses.items():
        for pose, row in rows.items():
            if (
                any(
                    row.get(k, 0)
                    for k in (
                        "affected_curves",
                        "card_skin_pairs",
                        "shaft_contacts",
                        "radius_contacts_after_emergence",
                    )
                )
                or row.get("max_binding_error_mm", 0) > 0.001
            ):
                raise ValueError(f"{name} failed the {pose} clearance check")


def run(args):
    from .asset_scene import load_case

    path = args.recipe.resolve(strict=True)
    root, cfg = load_case(path)
    if not 1 <= args.threads <= 256:
        raise ValueError("Choose 1 to 256 CPU threads")
    with FileLock(str(root / ".hero-hair.lock"), timeout=0):
        return stage(args.stage, path, root, cfg, args.threads)


def stage(action, path, root, cfg, threads):
    from .corridors import audit

    imported = root / "imported.blend"
    scene = root / "artist-editable.blend"
    roles = {item["role"] for item in cfg["layers"]}
    inputs = {
        "recipe": digest(
            {k: v for k, v in cfg.items() if k != "simulation_vector_axis"}
        ),
        "sources": sources(cfg),
    }
    if action == "import":
        blender_call("asset_scene", "compose", [path], scene=cfg["actor"], threads=1)
        blender_call("asset_scene", "capture", [path], scene=imported, threads=2)
        audit(path, label="imported-clearance", swept=False)
        result = {**import_inputs(cfg), "scene": fingerprint(imported)}
    elif action == "edit":
        require_record(
            root, "import", {**import_inputs(cfg), "scene": fingerprint(imported)}
        )
        from .card_clip import cards
        from .clearance_edit import shaft_offset

        fitted = imported
        # Regenerate caches if a previously enabled fit was removed.
        last_fit = root / "fitted-inputs.json"
        if any(layer.get("edits") for layer in cfg["layers"]):
            blender_call("asset_scene", "fit", [path], scene=imported, threads=1)
            fitted = root / "fitted.blend"
            blender_call("asset_scene", "capture", [path], scene=fitted, threads=2)
            audit(path, label="fitted-clearance", swept=False)
            write_record(last_fit, {"scene": fingerprint(fitted)})
        elif last_fit.exists():
            blender_call("asset_scene", "capture", [path], scene=imported, threads=2)
            audit(path, label="imported-clearance", swept=False)
            last_fit.unlink()
        if "cards" in roles:
            cards(path)
        if roles - {"cards"}:
            shaft_offset(path)
            audit(path, label="qualifying-strands", select=True)
        if any(layer.get("photo_masks") for layer in cfg["layers"]):
            from .photo_mask import apply

            apply(root, cfg)
        blender_call("deploy_scene", "apply", [path], scene=fitted, threads=1)
        result = {**inputs, "scene": fingerprint(scene)}
    elif action == "verify":
        # Manual Curve Sculpt changes are welcome. Reopen that actual file and
        # requalify it; the actor and artist source hashes must still match.
        require_record(root, "edit", inputs)
        blender_call(
            "asset_scene", "capture", [path, "qualified"], scene=scene, threads=2
        )
        raw = json.loads((root / "geometry/objects.json").read_text())
        qualified = json.loads((root / "qualified/objects.json").read_text())
        if raw.get("protected") != qualified.get("protected"):
            raise ValueError("A protected head component changed")
        rows = audit(path, "qualified", "pose-clearance")
        assert_clearance(rows, cfg["poses"])
        result = {
            **inputs,
            "scene": fingerprint(scene),
            "poses": list(cfg["poses"]),
            "clearance_sha256": fingerprint(root / "pose-clearance.json"),
            "captured": captured_inputs(root, cfg),
        }
    elif action == "export":
        signed = {
            **inputs,
            "scene": fingerprint(scene),
            "clearance_sha256": fingerprint(root / "pose-clearance.json"),
            "captured": captured_inputs(root, cfg),
        }
        require_record(root, "verify", signed)
        result = {
            **signed,
            "export_recipe": digest(cfg),
            "files": deploy(path, root, roles, scene, threads),
        }
    elif action == "review":
        from .asset_review import publish
        from .asset_render import render_comparisons

        signed = {
            **inputs,
            "scene": fingerprint(scene),
            "clearance_sha256": fingerprint(root / "pose-clearance.json"),
        }
        require_record(root, "export", {**signed, "export_recipe": digest(cfg)})
        exported = json.loads((root / "export.json").read_text())
        for relative, expected in exported["files"].items():
            if fingerprint(root / "deployment" / relative) != expected:
                raise ValueError(f"Deployment file changed: {relative}")
        render_comparisons(path, root, cfg, threads)
        result = publish(root, cfg, signed)
    else:
        raise ValueError(action)
    write_record(root / (action + ".json"), result)
    return {
        "stage": action,
        "receipt": str(root / (action + ".json")),
        "review": str(root / "review.html") if action == "review" else None,
    }
