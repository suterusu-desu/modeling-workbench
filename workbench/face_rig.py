"""Fit and inspect an ICT Light facial rig in a private, isolated Blender trial."""

import json
import shutil
import struct
from pathlib import Path

ICT = Path(__file__).with_name("ict")
PAIRS = [
    "browDown",
    "browOuterUp",
    "cheekSquint",
    "eyeBlink",
    "eyeLookDown",
    "eyeLookIn",
    "eyeLookOut",
    "eyeLookUp",
    "eyeSquint",
    "eyeWide",
    "mouthDimple",
    "mouthFrown",
    "mouthLowerDown",
    "mouthPress",
    "mouthSmile",
    "mouthStretch",
    "mouthUpperUp",
    "noseSneer",
]
SINGLES = [
    "browInnerUp",
    "cheekPuff",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthFunnel",
    "mouthLeft",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "tongueOut",
]
SHAPES = tuple(sorted(SINGLES + [p + s for p in PAIRS for s in ("Left", "Right")]))
PANELS = (
    "Neutral",
    "Blink",
    "Gaze left / right",
    "Jaw open + funnel",
    "Brow down + squint",
    "Smile",
)


def read_glb(path):
    """Read the two standard chunks produced by the Blender GLB exporter."""
    with Path(path).open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20:
            raise ValueError("Incomplete GLB header")
        magic, version, total, length, kind = struct.unpack("<4sIIII", header)
        if (magic, version, kind) != (b"glTF", 2, 0x4E4F534A) or total != Path(
            path
        ).stat().st_size:
            raise ValueError("Invalid GLB 2 container")
        doc = json.loads(stream.read(length))
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError("Missing binary chunk")
        size, kind = struct.unpack("<II", header)
        payload = stream.read()
        if kind != 0x004E4942 or size != len(payload):
            raise ValueError("Invalid binary chunk")
    return doc, memoryview(payload)


def displaced(doc, binary, accessor):
    """Check actual packed float deltas, including Blender's sparse position streams."""

    def records(view_id, offset, count, fmt):
        view = doc["bufferViews"][view_id]
        start = view.get("byteOffset", 0)
        width = struct.calcsize(fmt)
        stride = view.get("byteStride", width)
        size = view["byteLength"]
        if (
            view["buffer"] != 0
            or min(count, start, offset, size) < 0
            or stride < width
            or start + size > len(binary)
            or count
            and offset + (count - 1) * stride + width > size
        ):
            raise ValueError("Invalid morph buffer range")
        for i in range(count):
            yield struct.unpack_from(fmt, binary, start + offset + i * stride)

    count = accessor["count"]
    replacements = {}
    if sparse := accessor.get("sparse"):
        indices, values = sparse["indices"], sparse["values"]
        fmt = {5121: "<B", 5123: "<H", 5125: "<I"}[indices["componentType"]]
        indexes = [
            i
            for (i,) in records(
                indices["bufferView"],
                indices.get("byteOffset", 0),
                sparse["count"],
                fmt,
            )
        ]
        if indexes != sorted(set(indexes)) or any(i >= count for i in indexes):
            raise ValueError("Invalid sparse morph indices")
        replacements = dict(
            zip(
                indexes,
                records(
                    values["bufferView"],
                    values.get("byteOffset", 0),
                    len(indexes),
                    "<3f",
                ),
                strict=True,
            )
        )

    def moving(values):
        return any(any(abs(x) > 1e-8 for x in v) for v in values)

    if moving(replacements.values()):
        return True
    if "bufferView" in accessor:
        base = records(
            accessor["bufferView"], accessor.get("byteOffset", 0), count, "<3f"
        )
        return moving(v for i, v in enumerate(base) if i not in replacements)
    return False


def exported_targets(path):
    """Read actual primitive accessors in the exported GLB, including sparse targets."""
    doc, binary = read_glb(path)
    found = set()
    for mesh in doc["meshes"]:
        names = mesh.get("extras", {}).get("targetNames", [])
        if not set(SHAPES).issubset(names):
            continue
        if len(names) != len(set(names)):
            raise ValueError("Duplicate exported target name")
        for primitive in mesh["primitives"]:
            count = doc["accessors"][primitive["attributes"]["POSITION"]]["count"]
            targets = primitive.get("targets", [])
            if len(targets) != len(names):
                raise ValueError("Missing primitive morph targets")
            for name, target in zip(names, targets, strict=True):
                if name not in SHAPES:
                    continue
                accessor = doc["accessors"][target["POSITION"]]
                if (accessor["type"], accessor["componentType"], accessor["count"]) != (
                    "VEC3",
                    5126,
                    count,
                ):
                    raise ValueError(f"Invalid POSITION target for {name}")
                if name not in found and displaced(doc, binary, accessor):
                    found.add(name)
    missing = set(SHAPES) - found
    if missing:
        raise ValueError(
            "Missing or empty exported morphs: " + ", ".join(sorted(missing))
        )
    return sorted(found)


def contact_sheet(folder):
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (3 * 320, 2 * 348), "#e9eae8")
    draw = ImageDraw.Draw(canvas)
    for i, label in enumerate(PANELS):
        x, y = i % 3 * 320, i // 3 * 348
        with Image.open(folder / f"face-{i}.png") as frame:
            canvas.paste(
                frame.convert("RGB").resize((320, 320), Image.Resampling.LANCZOS),
                (x, y),
            )
        if i == 2:
            with Image.open(folder / "gaze-right.png") as right:
                # Both gaze directions in one panel, each showing both eyes.
                left = canvas.crop((x, y + 77, x + 320, y + 233))
                canvas.paste(left, (x, y))
                draw.rectangle((x, y + 156, x + 319, y + 163), fill="#e9eae8")
                canvas.paste(
                    right.convert("RGB")
                    .resize((320, 320), Image.Resampling.LANCZOS)
                    .crop((0, 77, 320, 233)),
                    (x, y + 164),
                )
        draw.text((x + 8, y + 326), label, fill="#202624")
    canvas.save(folder / "expressions.png")


def face_test(root, key, fit=None, *, revision=None):
    from . import blender
    from . import workspace as ws
    from .tripo import digest

    if fit is not None and not isinstance(fit, dict):
        raise ValueError("Expected a JSON object for facial registration")
    state = ws.read(root)
    if revision is not None and revision != state["revision"]:
        raise ValueError("Project changed before face fitting")
    entry = state["candidates"][key]
    if entry.get("art_hold"):
        raise ValueError("Art review hold: " + entry["art_hold"])
    if fit is None and entry.get("face_test"):
        old_report = ws.local(root, entry["face_test"]["report"])
        fit = json.loads(old_report.read_text(encoding="utf-8")).get("fit_options", {})
    source = ws.local(root, entry["source"])
    if digest(source) != key:
        raise ValueError("Candidate source bytes have changed")
    with ws.artifact(root, "edits") as folder:
        report = blender.run(
            {"source": str(source), "output": str(folder), "face_rig": fit or {}},
            timeout=600,
        )
        report["source_sha256"] = key
        report["export_sha256"] = digest(folder / "face.glb")
        report["fit_options"] = fit or {}
        report["exported_targets"] = exported_targets(folder / "face.glb")
        if fit and fit.get("whole_head") and fit.get("neutral_only"):
            shutil.copyfile(ICT / "LICENSE", folder / "ICT-LICENSE.txt")
            (folder / "face-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            return {"neutral": ws.relative(root, folder), "master_sha256": fit["master_sha256"],
                    "status": "awaiting cage overlay and visual inspection"}
        contact_sheet(folder)
        shutil.copyfile(ICT / "LICENSE", folder / "ICT-LICENSE.txt")
        (folder / "face-report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        files = {
            "sheet": "expressions.png",
            "report": "face-report.json",
            "glb": "face.glb",
            "binding": "clean-face.json",
            "license": "ICT-LICENSE.txt",
            "bone_blink": "bone-blink.png",
        }
        result = {k: ws.relative(root, folder / name) for k, name in files.items()}
        result["views"] = {
            label: ws.relative(root, folder / f"face-{i}.png")
            for i, label in enumerate(PANELS)
        }
        result["views"]["Gaze right"] = ws.relative(root, folder / "gaze-right.png")
        result["geometry_pass"] = report["geometry_pass"]
        with ws.change(root, state["revision"]) as updated:
            updated["candidates"][key]["face_test"] = result
            updated["candidates"][key].pop("layers", None)
            updated["candidates"][key].pop("motion", None)
            if updated["selected"] == key:
                updated["decisions"].pop("3", None)
        return result
