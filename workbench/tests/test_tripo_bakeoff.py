"""Raw GLB provenance and genuinely independent clay vs PBR witnesses."""

import concurrent.futures
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from workbench import blender, workspace
from workbench.tripo_workflow import bakeoff, ingest, packs


def wedge(file, color=(1, 0.01, 0.02), uri=None):
    # An irregular pointed wedge, with a real 0.1mm unjoined seam in the front.
    a = (-0.07, -0.08, -0.04)
    b = (0.06, -0.08, -0.04)
    c = (0.014, 0.11, -0.04)
    d = (0.035, 0.005, 0.08)
    q = (a[0] + 0.0001, a[1], a[2])
    points = [a, c, b, q, b, d, b, c, d, c, q, d]
    xyz = np.array(points, dtype="<f4")
    data = xyz.tobytes()
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
        "materials": [
            {
                "doubleSided": True,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [*color, 1],
                    "metallicFactor": 0,
                    "roughnessFactor": 0.88,
                },
            }
        ],
        "buffers": [{"byteLength": len(data)}],
        "bufferViews": [{"buffer": 0, "byteLength": len(data)}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "type": "VEC3",
                "count": len(points),
                "min": xyz.min(0).tolist(),
                "max": xyz.max(0).tolist(),
            }
        ],
    }
    if uri:
        doc["images"] = [{"uri": uri}]
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    file.write_bytes(
        struct.pack(
            "<4sIIII", b"glTF", 2, 28 + len(js) + len(data), len(js), 0x4E4F534A
        )
        + js
        + struct.pack("<II", len(data), 0x004E4942)
        + data
    )


def entry(file, tag="tripo-h3.5-4view"):
    return {
        "file": file.name,
        "generator": tag,
        "slot": "head-clean",
        "model": "H3.5 Preview" if tag.startswith("tripo") else "Hy3D 3.6",
        "settings": {"views": 4},
    }


def manifest(directory, entries):
    path = directory / "batch.json"
    path.write_text(
        json.dumps({"format": "tripo-inbox/1", "candidates": entries}), encoding="utf8"
    )
    return path


def case(tmp_path):
    root = tmp_path / "project"
    workspace.init(root)
    inbox = tmp_path / "incoming"
    inbox.mkdir()
    raw = inbox / "red.glb"
    wedge(raw)
    return root, inbox, raw


def test_transaction_rejects_external_resource_and_bad_settings(tmp_path, monkeypatch):
    root, inbox, raw = case(tmp_path)
    bad = inbox / "foreign.glb"
    wedge(bad, uri="http://example.test/external.png")
    monkeypatch.setattr(
        blender, "run", lambda *a, **kw: {"objects": [{"triangles": 4}]}
    )
    before = workspace.read(root)
    with pytest.raises(ValueError, match="External resource"):
        ingest.ingest_batch(root, manifest(inbox, [entry(raw), entry(bad)]))
    assert workspace.read(root) == before
    assert not list((root / ingest.AREA / "assets").glob("*.glb"))
    with pytest.raises(ValueError, match="view count"):
        ingest.ingest_batch(root, manifest(inbox, [entry(raw, "tripo-h3.5-3view")]))
    with pytest.raises(ValueError, match="SHA-256"):
        ingest.ingest_batch(root, manifest(inbox, [dict(entry(raw), sha256="0" * 64)]))


def test_ingest_concurrent_idempotent(tmp_path, monkeypatch):
    root, inbox, raw = case(tmp_path)
    call_count = []

    def witness(*a, **kw):
        call_count.append(1)
        return {"objects": [{"triangles": 4}]}

    monkeypatch.setattr(blender, "run", witness)
    path = manifest(inbox, [entry(raw), entry(raw)])
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(lambda _: ingest.ingest_batch(root, path), range(2)))
    assert receipts[0] == receipts[1] and len(call_count) == 1
    state = workspace.read(root)
    assert len(state["tripo_bakeoff"]["candidates"]) == 1
    assert (
        ingest.ingest_batch(root, path) == receipts[0] and workspace.read(root) == state
    )


def test_native_seam_and_matched_overcast_clay(tmp_path):
    try:
        blender.executable()
    except ValueError:
        pytest.skip("Native Blender unavailable")
    root, inbox, raw = case(tmp_path)
    blue = inbox / "blue.glb"
    wedge(blue, (0.01, 0.03, 1))
    ident = "0" * 32
    art = root / "turnaround" / ident
    art.mkdir(parents=True, exist_ok=True)
    for name in ("face", "left", "right", "back", "front-left"):
        im = Image.new("RGB", (256, 256), "#cccccc")
        ImageDraw.Draw(im).ellipse((73, 26, 183, 184), fill="#785647")
        im.save(art / (name + ".png"))
    packs.initialize(root, "head-clean", ident)
    digest = packs.sha(raw)
    receipt = ingest.ingest_batch(
        root, manifest(inbox, [entry(raw), entry(blue, "hy3d-3.6")]), seam_mm=0.4
    )
    state = workspace.read(root)["tripo_bakeoff"]["candidates"]
    record = state[receipt["files"][0]["id"]]
    seam = record["seam_checks"]["0.4"]["objects"][0]
    assert (
        record["native"]["objects"][0]["triangles"] == 4
        and seam["coincident_vertices_merged"] > 0
    )
    assert packs.sha(raw) == digest == packs.sha(root / record["source"])
    settings = {
        "candidates": {
            key: {"crown": [0, 0, 0.11], "chin": [0, 0, -0.08]} for key in state
        }
    }
    evidence = bakeoff.bakeoff(
        root, "head-clean", calibration=settings, resolution=112, samples=3
    )
    gallery = packs.read(evidence["receipt"])
    assert "(no image maps)" in Path(evidence["review"]).read_text(encoding="utf8")
    photos = [root / r["photography"] for r in gallery["candidates"]]
    a, b = [packs.read(p) for p in photos]
    assert a["views"] == b["views"] and len(a["images"]) == 10
    assert gallery["unavailable_generators"] == ["tripo-h3.5-3view", "v1-baseline"]
    assert (
        Path(evidence["review"]).is_file() and Path(evidence["contact_sheet"]).is_file()
    )

    def rgba(i, view, kind):
        with Image.open(photos[i].parent / f"{view}-{kind}.png") as image:
            return np.array(image.convert("RGBA"), dtype=float)

    clay = rgba(0, "front", "clay")
    reg = clay[:, :, 3] > 250
    assert reg.sum() > 500 and reg.sum() < 10000
    assert np.abs(clay[reg, :3] - rgba(1, "front", "clay")[reg, :3]).mean() < 1
    assert (
        np.abs(
            rgba(0, "front", "overcast")[reg, :3]
            - rgba(1, "front", "overcast")[reg, :3]
        ).mean()
        > 30
    )
    assert np.abs(rgba(0, "left-profile", "clay")[:, :, 3] - clay[:, :, 3]).mean() > 5
    assert (
        bakeoff.bakeoff(
            root, "head-clean", calibration=settings, resolution=112, samples=3
        )
        == evidence
    )

    assert len(gallery["comparison_plates"]) == 7
    for mapping in gallery["comparison_plates"].values():
        for path in mapping.values():
            with Image.open(Path(evidence["receipt"]).parent / path) as im:
                assert im.size == (112, 112)
    Path(evidence["contact_sheet"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from its receipt"):
        bakeoff.bakeoff(
            root, "head-clean", calibration=settings, resolution=112, samples=3
        )


def test_one_command_discovers_drops_and_rejects_ambiguous_extra(tmp_path, monkeypatch):
    import argparse

    from workbench.tripo_workflow import commands

    root, _, raw = case(tmp_path)
    inbox = root / "candidates/tripo-v2-inbox"
    inbox.mkdir(parents=True)
    dest = inbox / "head-clean__tripo-h3.5-4view.glb"
    dest.write_bytes(raw.read_bytes())
    other = inbox / "model.glb"
    other.write_bytes(raw.read_bytes())
    monkeypatch.setattr(
        blender, "run", lambda *a, **kw: {"objects": [{"triangles": 4}], "images": []}
    )
    before = workspace.read(root)
    with pytest.raises(ValueError, match="Ambiguous inbox file"):
        bakeoff.run_bakeoff(root)
    assert workspace.read(root) == before
    manifest(inbox, [dict(entry(other, "hy3d-3.6"), job_id="receipt-001")]).rename(
        inbox / "manifest.json"
    )
    monkeypatch.setattr(
        bakeoff,
        "bakeoff",
        lambda root, slot, **opts: {"slot": slot, "resolution": opts["resolution"]},
    )
    parser = argparse.ArgumentParser()
    commands.add_cli(parser.add_subparsers(dest="cmd"))
    reply = commands.execute(parser.parse_args(["tripo-bakeoff", str(root)]))
    assert reply["reviews"] == {"head-clean": {"slot": "head-clean", "resolution": 512}}
    registry = workspace.read(root)
    candidates = list(registry["tripo_bakeoff"]["candidates"].values())
    assert {r["generator"] for r in candidates} == {"tripo-h3.5-4view", "hy3d-3.6"}
    assert next(r["job_id"] for r in candidates if "job_id" in r) == "receipt-001"
    assert commands.execute(parser.parse_args(["tripo-bakeoff", str(root)])) == reply
    assert workspace.read(root) == registry


def test_terminal_failure_is_distinct_from_an_awaited_export(tmp_path, monkeypatch):
    root, _, _ = case(tmp_path)
    failure = {
        "slot": "head-haired",
        "generator": "hy3d-3.6",
        "http_status": 500,
        "error_type": "downstream_service_error",
        "request_id": "failed-123",
    }
    packs.write(root / "provider-error.json", failure)
    with pytest.raises(ValueError, match="for this slot"):
        bakeoff.bakeoff(root, "head-clean", provider_error="provider-error.json")
    monkeypatch.setattr(bakeoff, "photos", lambda *_: {})
    review = bakeoff.run_bakeoff(
        root, "head-haired", provider_error="provider-error.json"
    )
    assert packs.read(review["receipt"])["provider_error"] == failure
    assert review["candidates"] == 0
    page = Path(review["review"]).read_text(encoding="utf8")
    assert "HTTP 500 downstream_service_error" in page and "failed-123" in page
    assert "hy3d-3.6" not in page.split("Awaiting provider exports:")[1]
    canvas = {
        "slot": "head-haired",
        "generator": "tripo-h3.5-4view",
        "terminal_state": "timeout",
        "attempt_count": 2,
        "canvas_project_id": "test-project",
    }
    both = bakeoff.run_bakeoff(root, "head-haired", provider_error=[failure, canvas])
    assert packs.read(both["receipt"])["provider_errors"] == [failure, canvas]
    page = Path(both["review"]).read_text(encoding="utf8")
    assert "Canvas generation timed out (2 attempts)" in page
    assert "tripo-h3.5-4view" not in page.split("Awaiting provider exports:")[1]
    texture = dict(canvas, failed_node="Texture Generation", attempt_count=1)
    stage = bakeoff.terminal_receipts(root, "head-haired", texture)[0]
    assert bakeoff.failure_label(stage) == (
        "tripo-h3.5-4view | Texture Generation timed out | No output from this node"
    )


def test_cardinal_registration_resolves_quarter_turn():
    refs = []
    for k in range(4):
        m = np.zeros((70, 70), bool)
        m[6:64, 18 + 3 * k : 53] = True
        m[18 + 5 * k : 25 + 5 * k, 9:25] = True
        rgb = np.full((*m.shape, 3), 204, np.uint8)
        rgb[m] = 70
        rgb[23 + 2 * k : 30 + 2 * k, 26:42] = 140
        refs.append(bakeoff.signature(rgb, m))
    camera_order = refs[1:] + refs[:1]
    scores = bakeoff.cardinal_scores(refs, camera_order)
    assert np.argmin(scores) == 3 and scores[3] == 0
