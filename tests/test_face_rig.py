import json
import struct
import subprocess
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from workbench import blender, face_rig
from workbench import workspace as ws
from workbench.review_ui import media_paths
from workbench.tripo import digest


def test_canonical_shapes():
    assert len(set(face_rig.SHAPES)) == 52
    for name in (
        "tongueOut",
        "mouthClose",
        "jawOpen",
        "eyeLookInLeft",
        "mouthShrugLower",
    ):
        assert name in face_rig.SHAPES


def test_gate_three_face_action_requires_current_selection(tmp_path, monkeypatch):
    from threading import Thread

    import httpx

    from workbench.review_ui import server

    ws.init(tmp_path)
    with ws.change(tmp_path) as state:
        state["selected"] = "fixture"
    runs = []
    monkeypatch.setattr(
        face_rig, "face_test", lambda root, key, revision: runs.append((key, revision))
    )
    with server(tmp_path, 0) as http:
        worker = Thread(target=http.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{http.server_port}"
            with httpx.Client(
                base_url=url, trust_env=False, headers={"Origin": url}
            ) as client:
                assert (
                    client.post(
                        "/api/face-test", json={"candidate": "fixture", "revision": 0}
                    ).status_code
                    == 409
                )
                assert (
                    client.post(
                        "/api/face-test", json={"candidate": "other", "revision": 1}
                    ).status_code
                    == 409
                )
                assert (
                    client.post(
                        "/api/face-test", json={"candidate": "fixture", "revision": 1}
                    ).status_code
                    == 200
                )
            assert runs == [("fixture", 1)]
        finally:
            http.shutdown()
            worker.join(2)


def test_morph_payload_rejects_empty_and_invalid_sparse_data():
    doc = {
        "bufferViews": [
            {"buffer": 0, "byteLength": 1},
            {"buffer": 0, "byteOffset": 1, "byteLength": 12},
        ]
    }
    accessor = {
        "count": 2,
        "sparse": {
            "count": 1,
            "indices": {"bufferView": 0, "componentType": 5121},
            "values": {"bufferView": 1},
        },
    }
    assert not face_rig.displaced(doc, bytes(13), accessor)
    assert face_rig.displaced(
        doc, bytes([1]) + struct.pack("<3f", 0.03, 0, 0), accessor
    )
    with pytest.raises(ValueError, match="sparse morph indices"):
        face_rig.displaced(doc, bytes([2]) + bytes(12), accessor)


def assert_skin_textures(path):
    doc, binary = face_rig.read_glb(path)
    skin = next(m for m in doc["materials"] if m["name"] == "Facial skin")
    pbr = skin["pbrMetallicRoughness"]

    def pixels(texture):
        image = doc["images"][doc["textures"][texture["index"]]["source"]]
        view = doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        with Image.open(BytesIO(binary[start : start + view["byteLength"]])) as im:
            raw = im.convert("RGB").tobytes()
            return list(struct.iter_unpack("BBB", raw))

    color = pixels(pbr["baseColorTexture"])
    rough = pixels(pbr["metallicRoughnessTexture"])
    normal = pixels(skin["normalTexture"])
    # Stay inside an actual skin UV island; unused atlas texels can be black.
    samples = [i for i, p in enumerate(color) if p[0] > 70 and p[0] > p[2] + 15]
    assert len(samples) > len(color) * 0.15

    def variation(values, channel):
        values = sorted(values[i][channel] for i in samples)
        return values[len(values) * 9 // 10] - values[len(values) // 10]

    assert variation(color, 0) > 5
    assert variation(rough, 1) > 5
    assert variation(normal, 0) > 5


def test_facial_blender_round_trip(tmp_path):
    try:
        exe = blender.executable()
    except ValueError:
        pytest.skip("Blender unavailable")
    root = tmp_path / "character"
    ws.init(root)
    source = root / "candidates" / "synthetic.glb"
    subprocess.run(
        [
            exe,
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "-t",
            "2",
            "--python-exit-code",
            "7",
            "-P",
            str(Path(__file__).with_name("face_fixture.py")),
            "--",
            str(source),
        ],
        capture_output=True,
        check=True,
        timeout=70,
    )
    key = digest(source)
    with ws.change(root) as state:
        state["candidates"][key] = {
            "source": ws.relative(root, source),
            "pose": None,
            "report": "",
            "sheet": "",
            "upper": "",
            "frames": [],
        }
    result = face_rig.face_test(root, key, {"texture_size": 64})
    report = json.loads(ws.local(root, result["report"]).read_text())
    assert len(report["exported_targets"]) == 52
    assert report["mouth_interior_visible_rays"] > 0
    assert report["geometry_pass"], report["eyelid_intersections"]
    assert result["sheet"] in media_paths(ws.read(root))
    post = blender.run(
        {
            "source": str(ws.local(root, result["glb"])),
            "output": str(tmp_path),
            "render": False,
        }
    )
    joints = {b["name"] for arm in post["armatures"] for b in arm["bones"]}
    assert {
        "Root",
        "Head",
        "eye_L",
        "eye_R",
        "jaw",
        "eyelid_lower_L_2",
        "eyelid_upper_R_0",
    } <= joints
    assert any(set(face_rig.SHAPES) <= set(m["shape_keys"]) for m in post["meshes"])
    assert {"DIFFUSE", "ROUGHNESS", "NORMAL"} == set(report["maps"])
    assert_skin_textures(ws.local(root, result["glb"]))
    assert report["visible_eye_samples"]["bone_blink"] == {"L": 0, "R": 0}
    assert digest(source) == key
    graft = report["front_graft"]
    assert 0 < graft["removed_front_faces"] < graft["source_faces"]
    assert graft["stationary_rim_vertices"] >= 3
    from workbench import face_motion

    take = tmp_path / "offline-take.json"
    take.write_text(
        json.dumps(
            {
                "exportFps": 6,
                "facsNames": ["jawOpen", "mouthFunnel"],
                "weightMat": [[0, 0], [0.8, 0.55], [0, 0]],
            }
        )
    )
    clip = face_motion.publish(root, key, take, fps=6)
    animated, _ = face_rig.read_glb(ws.local(root, clip["glb"]))
    assert any(
        c["target"]["path"] == "weights"
        for anim in animated["animations"]
        for c in anim["channels"]
    )
    import av

    with av.open(str(ws.local(root, clip["video"]))) as movie:
        frames = [f.to_image().tobytes() for f in movie.decode(video=0)]
    assert len(frames) == 3 and frames[0] != frames[1]
