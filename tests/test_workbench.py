import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Thread
from uuid import uuid4

import httpx
import pytest
from PIL import Image

from workbench import blender, review_ui, tripo, turnaround
from workbench import workspace as ws
from workbench.cli import inspection


def make_turn(root, tmp):
    concept = tmp / "ref.png"
    Image.new("RGB", (8, 8), "red").save(concept)
    turnaround.prepare(root, concept)
    source = tmp / "sheet.png"
    im = Image.new("RGB", (64, 32))
    for i in range(8):
        x, y = i % 4 * 16, i // 4 * 16
        im.paste((i * 30, 0, 0), (x, y, x + 16, y + 16))
    im.save(source)
    return turnaround.register(root, source)


def test_turnaround_registration_and_revisions(tmp_path):
    root = tmp_path / "project"
    ws.init(root)
    record = make_turn(root, tmp_path)
    for i, path in enumerate(record["views"].values()):
        with Image.open(root / path) as im:
            assert im.getpixel((0, 0))[0] == i * 30
    rev = ws.read(root)["revision"]
    review_ui.decide(root, "1", "approve", None, "consistent", rev)
    with pytest.raises(ValueError, match="Reload"):
        review_ui.decide(root, "1", "revise", None, "different pose", rev)
    with pytest.raises(ValueError):
        turnaround.register(root, tmp_path / "ref.png")
    assert ws.read(root)["turnaround"] == record
    turnaround.prepare(root, tmp_path / "ref.png")
    assert ws.read(root)["decisions"] == {}


def test_concurrent_state_updates(tmp_path):
    ws.init(tmp_path)

    def add(i):
        with ws.change(tmp_path) as s:
            s["candidates"][str(i)] = i

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(add, range(8)))
    assert len(ws.read(tmp_path)["candidates"]) == 8


def test_loopback_review(tmp_path):
    root = tmp_path / "project"
    ws.init(root)
    rec = make_turn(root, tmp_path)
    with review_ui.server(root, 0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with httpx.Client(base_url=base, trust_env=False) as client:
                assert client.get("/media/" + rec["sheet"]).headers["content-type"] == "image/png"
                assert client.get("/media/project.json").status_code == 404
                body = {
                    "gate": "1",
                    "action": "approve",
                    "candidate": None,
                    "note": "",
                    "revision": 2,
                }
                assert client.post("/api/decision", json=body).status_code == 403
                reply = client.post("/api/decision", json=body, headers={"Origin": base})
                assert reply.json()["decisions"]["1"]["target"] == rec["sheet"]
        finally:
            server.shutdown()
            thread.join(timeout=2)


def test_api_contract(tmp_path, monkeypatch):
    root = tmp_path / "project"
    ws.init(root)
    make_turn(root, tmp_path)
    monkeypatch.setenv("TRIPO_API_KEY", "fixture-only")
    calls = []
    task_id = str(uuid4())

    def reply(req):
        assert req.url.host == "openapi.tripo3d.ai"
        calls.append(req)
        if req.url.path.endswith("/files"):
            return httpx.Response(
                200, json={"code": 0, "data": {"file_token": f"file_{len(calls)}"}}
            )
        return httpx.Response(
            200, json={"code": 0, "data": {"task_id": task_id, "status": "success"}}
        )

    async def exercise():
        async with tripo.OpenAPI(transport=httpx.MockTransport(reply)) as api:
            with pytest.raises(ValueError, match="Approve"):
                await api.multiview(root, "specified-model")
            assert not calls
            review_ui.decide(root, "1", "approve", None, "", 2)
            await api.multiview(root, "specified-model", True)
            assert [r.url.path for r in calls] == ["/v3/files"] * 4 + [
                "/v3/generation/multiview-to-model"
            ]
            assert json.loads(calls[-1].content) == {
                "model": "specified-model",
                "texture": True,
                "pbr": True,
                "quad": True,
                "inputs": [
                    {"front": "file_1"},
                    {"left": "file_2"},
                    {"back": "file_3"},
                    {"right": "file_4"},
                ],
            }
            await api.postprocess("retopo", task_id)
            assert json.loads(calls[-1].content)["input"] == task_id
            await api.status(task_id)
            assert calls[-1].url.path.endswith("/tasks/" + task_id)

    asyncio.run(exercise())


def test_native_ingest_and_pose(tmp_path, asset, monkeypatch):
    try:
        blender.executable()
    except ValueError:
        pytest.skip("Install Blender for the native import test")
    monkeypatch.delenv("TRIPO_API_KEY", raising=False)
    root = tmp_path / "character"
    ws.init(root)
    candidate = tripo.ingest(root, asset)
    assert tripo.ingest(root, asset) == candidate
    report = inspection(root)
    assert report["floor_z"] == pytest.approx(0.3)
    assert sum(m["triangles"] for m in report["meshes"]) == 4
    assert set(report["meshes"][0]["slots"]) == {"Copper", "Jade"}
    assert report["meshes"][0]["uv_layers"]
    assert report["meshes"][0]["deform_weights"]["unweighted"] == 0
    rig = report["armatures"][0]
    assert any(b["name"] == "Pivot" for b in rig["bones"])
    key = candidate["id"]
    assert tripo.digest(root / candidate["source"]) == tripo.digest(asset)
    with (
        Image.open(root / candidate["frames"][0]) as front,
        Image.open(root / candidate["frames"][2]) as side,
    ):
        assert front.size == (320, 320) and front.tobytes() != side.tobytes()
    review_ui.decide(root, "2", "approve", key, "", ws.read(root)["revision"])
    with pytest.raises(ValueError, match="pose"):
        review_ui.decide(root, "3", "approve", key, "", ws.read(root)["revision"])
    trial = tripo.trial(
        root, key, pose={"rig": rig["name"], "bone": "Pivot", "axis": "X", "degrees": 20}
    )
    assert (root / trial["pose.png"]).is_file()
    review_ui.decide(
        root, "3", "approve", key, "Synthetic pose reviewed", ws.read(root)["revision"]
    )
    assert ws.read(root)["decisions"]["3"]["target"] == key


def test_native_edit_checkpoint(tmp_path, asset):
    try:
        blender.executable()
    except ValueError:
        pytest.skip("Install Blender for the native edit test")
    original = tripo.digest(asset)
    out = tmp_path / "trial"
    out.mkdir()
    report = blender.run(
        {
            "source": str(asset),
            "output": str(out),
            "render": False,
            "edit": {
                "floor": True,
                "scale": 2,
                "assignments": [
                    {"object": "Shard", "source": "Copper", "faces": [0], "role": "skin"}
                ],
                "bake_color": {"object": "Shard", "size": 32},
            },
        }
    )
    assert report["floor_z"] == pytest.approx(0, abs=1e-5)
    assert report["bounds"][1][2] == pytest.approx(3.4, abs=1e-5)
    assert report["meshes"][0]["slot_faces"]["2"] == 1
    assert any(m["role"] == "skin" for m in report["materials"])
    assert (out / "edited.blend").stat().st_size > 0
    with Image.open(out / "diffuse.png") as im:
        assert im.size == (32, 32) and len(im.convert("RGB").getcolors(1024)) > 1
    assert tripo.digest(asset) == original
