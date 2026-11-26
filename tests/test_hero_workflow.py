import json

import pytest
from PIL import Image

from workbench import face_motion, review_ui, turnaround
from workbench import workspace as ws


def test_independent_part_selections_and_turnaround_revision(tmp_path):
    root = tmp_path / "character"
    ws.init(root)
    picture = tmp_path / "concept.png"
    Image.new("RGB", (32, 16), "orange").save(picture)
    turnaround.prepare(root, picture)
    record = turnaround.register(root, picture)
    assert list(record["views"]) == [
        f"{part}-{side}"
        for part in ("body", "head")
        for side in ("front", "left", "back", "right")
    ]

    def decide(gate, action, target=None):
        return review_ui.decide(
            root, gate, action, target, "review", ws.read(root)["revision"]
        )

    with ws.change(root) as state:
        state["turnaround"]["art_hold"] = "Baked strand across the left eyelid"
    with pytest.raises(ValueError, match="left eyelid"):
        decide("1", "approve")
    with ws.change(root) as state:
        del state["turnaround"]["art_hold"]
    decide("1", "approve")
    with ws.change(root) as state:
        for key, slot in (("A", "body"), ("B", "head"), ("C", "head")):
            state["candidates"][key] = {"slot": slot}
    decide("2", "approve", "A")
    decide("2", "approve", "B")
    with ws.change(root) as state:
        state["assembly"] = {"parts": state["selected_parts"].copy()}
    changed = decide("2", "approve", "C")
    assert changed["selected_parts"] == {"body": "A", "head": "C"}
    assert changed["assembly"] is None
    rejected = decide("1", "revise")
    assert not rejected["selected_parts"]
    assert "2-head" not in rejected["decisions"]


def test_audio2face_timing_and_channel_order(tmp_path):
    src = tmp_path / "take.json"
    src.write_text(
        json.dumps(
            {
                "exportFps": 24,
                "facsNames": ["JAWOPEN", "mouthFunnel"],
                "weightMat": [[0, 0.3], [0.75, 0.15]],
            }
        )
    )
    data = face_motion.coefficients(src)
    assert data[1] == {
        "time": 1 / 24,
        "weights": {"jawOpen": 0.75, "mouthFunnel": 0.15},
    }
    csv = tmp_path / "take.csv"
    csv.write_text("TimeCode,JawOpen\n0,0.5\n0,0.6\n")
    with pytest.raises(ValueError, match="increasing"):
        face_motion.coefficients(csv)


def test_skin_resolution_follows_each_primitive_material(tmp_path):
    import struct
    from io import BytesIO
    from workbench.skin_maps import inspect

    binary = bytearray()
    views = []
    for size in (4096, 2048, 1024, 512):
        buffer = BytesIO()
        Image.new("1", (size, size)).save(buffer, format="PNG")
        data = buffer.getvalue()
        views.append(dict(buffer=0, byteOffset=len(binary), byteLength=len(data)))
        binary.extend(data)
        binary.extend(bytes(-len(binary) % 4))
    doc = {
        "asset": {"version": "2.0"},
        "nodes": [{"name": "Bust", "mesh": 0}],
        "meshes": [{"primitives": [{"material": 1}, {"material": 0}]}],
        "materials": [
            {
                "name": name,
                "pbrMetallicRoughness": {"baseColorTexture": {"index": color}},
                "normalTexture": {"index": normal},
            }
            for name, color, normal in (("Coat", 0, 1), ("Face", 2, 3))
        ],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views,
        "textures": [{"source": i} for i in range(4)],
        "images": [{"bufferView": i, "mimeType": "image/png"} for i in range(4)],
    }
    header = json.dumps(doc).encode()
    header += b" " * (-len(header) % 4)
    path = tmp_path / "skin.glb"
    path.write_bytes(
        struct.pack(
            "<4sIIII",
            b"glTF",
            2,
            28 + len(header) + len(binary),
            len(header),
            0x4E4F534A,
        )
        + header
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )
    face, coat = inspect(path)
    assert (face["material"], face["base_color"]["width"], face["normal"]["width"]) == (
        "Face",
        1024,
        512,
    )
    assert not face["meets_face_dimensions"]
    assert coat["meets_face_dimensions"]
