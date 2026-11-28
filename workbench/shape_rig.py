"""Named shape-key animation, inspection, and review for generic authored rigs."""
import json
import struct
from pathlib import Path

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

def set_expression(values):
    import bpy
    for keys in bpy.data.shape_keys:
        for key in list(keys.key_blocks)[1:]:
            key.value = values.get(key.name, 0.0)
    bpy.context.view_layer.update()


REVIEW_EXPRESSIONS = [
    {},
    {"eyeBlinkLeft": 1, "eyeBlinkRight": 1},
    {"eyeLookOutLeft": 1, "eyeLookInRight": 1},
    {"jawOpen": 0.78, "mouthFunnel": 0.60},
    {
        "browDownLeft": 0.7,
        "browDownRight": 0.7,
        "eyeSquintLeft": 0.5,
        "eyeSquintRight": 0.5,
    },
    {"mouthSmileLeft": 0.42, "mouthSmileRight": 0.42},
]


def rig_source(root, candidate, key):
    """Resolve a registered rig, including previously exported shape-key characters."""
    from . import workspace
    from .tripo import digest

    legacy = candidate.get("face_test")
    if legacy:
        path = workspace.local(root, legacy["glb"])
        receipt = json.loads(workspace.local(root, legacy["report"]).read_text(encoding="utf8"))
        if receipt["source_sha256"] != key:
            raise ValueError("Facial export belongs to a different candidate")
        expected = receipt["export_sha256"]
    else:
        path = workspace.local(root, candidate["source"])
        expected = key
    if digest(path) != expected:
        raise ValueError("Registered rig changed on disk")
    return path, expected


def material(name, color, rough=0.5, transmission=0):
    import bpy
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*color, 1)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Transmission Weight"].default_value = transmission
    bs.inputs["IOR"].default_value = 1.376
    if name == "Facial skin":
        bs.inputs["Subsurface Weight"].default_value = 0.065
        bs.inputs["Subsurface Scale"].default_value = 0.00085
    if transmission:
        bs.inputs["Alpha"].default_value = 1.0
        mat.surface_render_method = "DITHERED"
    return mat
