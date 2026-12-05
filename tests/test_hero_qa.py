# SPDX-License-Identifier: MIT
"""Synthetic CPU unit and CLI tests for the pre-export hero mesh QA gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from workbench import cli, export_bureau
from workbench.hero_model import write_glb
from workbench.hero_qa import (
    SCHEMA,
    MeshQAGateError,
    audit_hero_model,
    audit_hero_parts,
    classify_part_role,
    resolve_thresholds,
)
from workbench.mesh_untangle import MeshData


def _box(center=(0.0, 0.0, 0.0), half_extent=(0.2, 0.2, 0.2)):
    """Outward-oriented closed axis-aligned box (8 verts, 12 tris)."""
    cx, cy, cz = center
    if np.isscalar(half_extent):
        hx = hy = hz = float(half_extent)
    else:
        hx, hy, hz = (float(v) for v in half_extent)
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _grid(nx=4, ny=4, width=0.4, height=0.4, center=(0.0, 0.0, 0.0)):
    """Outward (+Z) open triangulated grid."""
    cx, cy, cz = center
    xs = np.linspace(cx - width / 2, cx + width / 2, nx + 1)
    ys = np.linspace(cy - height / 2, cy + height / 2, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts = np.column_stack((gx.ravel(), gy.ravel(), np.full(gx.size, cz)))
    faces = []
    stride = ny + 1
    for i in range(nx):
        for j in range(ny):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + (j + 1)
            d = i * stride + (j + 1)
            faces.append([a, b, c])
            faces.append([a, c, d])
    return verts.astype(np.float64), np.asarray(faces, dtype=np.int64)


def _write_multi_part_glb(path: Path, parts: list[MeshData]) -> Path:
    """Write a minimal valid multi-part GLB from named `MeshData` parts."""
    blob = bytearray()
    views: list[dict] = []
    accessors: list[dict] = []

    def add_arr(arr: np.ndarray, kind: str, comp: int, bounds: bool = False) -> int:
        blob.extend(b"\0" * (-len(blob) % 4))
        off = len(blob)
        raw = np.ascontiguousarray(arr).tobytes()
        blob.extend(raw)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        acc: dict = {
            "bufferView": len(views) - 1,
            "componentType": comp,
            "count": len(arr),
            "type": kind,
        }
        if bounds:
            acc["min"] = arr.min(axis=0).tolist()
            acc["max"] = arr.max(axis=0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    nodes = []
    meshes = []
    for idx, part in enumerate(parts):
        p_acc = add_arr(part.vertices.astype("<f4"), "VEC3", 5126, bounds=True)
        i_acc = add_arr(part.faces.ravel().astype("<u4"), "SCALAR", 5125)
        nodes.append({"name": part.name, "mesh": idx})
        meshes.append(
            {
                "name": part.name,
                "primitives": [{"attributes": {"POSITION": p_acc}, "indices": i_acc}],
            }
        )
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"name": "Sample", "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    write_glb(path, doc, blob)
    return path


def _clean_hero_parts() -> list[MeshData]:
    """Synthetic clean multi-part hero: Body, Head, Eye.L, Cornea.L, Garment.Shell."""
    body_v, body_f = _box(center=(0.0, 0.6, 0.0), half_extent=(0.18, 0.6, 0.12))
    head_v, head_f = _box(center=(0.0, 1.45, 0.0), half_extent=(0.10, 0.12, 0.10))
    eye_v, eye_f = _box(center=(0.035, 1.47, 0.14), half_extent=0.012)
    cornea_v, cornea_f = _box(center=(0.035, 1.47, 0.175), half_extent=0.010)
    shell_v, shell_f = _grid(nx=4, ny=4, width=0.5, height=0.5, center=(0.0, 0.7, 0.16))
    return [
        MeshData("Body", body_v, body_f),
        MeshData("Head", head_v, head_f),
        MeshData("Eye.L", eye_v, eye_f),
        MeshData("Cornea.L", cornea_v, cornea_f),
        MeshData("Garment.Shell", shell_v, shell_f),
    ]


# ---------------------------------------------------------------------------
# 1. Clean Meshes, Topology Summary, and Threshold Validation
# ---------------------------------------------------------------------------


def test_clean_hero_passes_report_only_and_strict_qa(tmp_path):
    glb = _write_multi_part_glb(tmp_path / "clean-hero.glb", _clean_hero_parts())
    sidecar = tmp_path / "mesh_qa.json"

    report = audit_hero_model(glb, strict_qa=True, report_path=sidecar)
    assert report["schema"] == SCHEMA
    assert report["passed"] is True
    assert report["gate"]["status"] == "passed"
    assert report["gate"]["strict"] is True
    assert report["gate"]["violations"] == []

    summary = report["summary"]
    assert summary["part_count"] == 5
    assert summary["self_intersections"] == 0
    assert summary["cross_penetrations"] == 0
    assert summary["flipped_winding_closed_shells"] == 0
    assert summary["inverted_triangles"] == 0
    assert summary["degenerate_triangles"] == 0
    assert summary["non_manifold_edges"] == 0
    # 4 closed shells (Body, Head, Eye.L, Cornea.L) + 1 open grid (Garment.Shell).
    assert summary["closed_components"] == 4
    assert summary["open_boundary_edges"] == 16
    assert report["parts"]["Body"]["role"] == "body"
    assert report["parts"]["Cornea.L"]["role"] == "cornea"
    assert report["parts"]["Garment.Shell"]["role"] == "garment"
    assert report["parts"]["Garment.Shell"]["open_boundary_edges"] == 16
    assert report["parts"]["Body"]["open_boundary_edges"] == 0

    assert sidecar.is_file()
    persisted = json.loads(sidecar.read_text(encoding="utf-8"))
    assert persisted == report


def test_role_classification_and_threshold_validation():
    assert classify_part_role("Body") == "body"
    assert classify_part_role("Head") == "head"
    assert classify_part_role("Mouth") == "mouth"
    assert classify_part_role("Eye.L") == "eye"
    assert classify_part_role("Cornea.R") == "cornea"
    assert classify_part_role("Garment.Coat") == "garment"
    assert classify_part_role("Hair") == "hair"
    assert classify_part_role("model:Garment.Shell") == "garment"
    assert classify_part_role("Prop") == "other"

    with pytest.raises(ValueError, match="Unknown mesh QA threshold"):
        resolve_thresholds({"not_a_real_threshold": 0})
    with pytest.raises(ValueError, match="non-negative integer"):
        resolve_thresholds({"max_self_intersections": -1})
    with pytest.raises(ValueError, match="non-negative integer"):
        resolve_thresholds({"max_cross_penetrations": True})
    with pytest.raises(ValueError, match="boolean"):
        resolve_thresholds({"allow_hair_card_self_intersections": 1})


# ---------------------------------------------------------------------------
# 2. Self-Intersecting Meshes & Hair-Card Policy
# ---------------------------------------------------------------------------


def test_self_intersecting_garment_fails_strict_qa_and_warns_by_default():
    v1, f1 = _grid(nx=4, ny=4, width=0.6, height=0.6, center=(0.0, 0.5, 0.0))
    v2, f2 = _grid(nx=2, ny=2, width=0.2, height=0.2, center=(0.0, 0.5, 0.005))
    verts = np.vstack((v1, v2))
    faces = np.vstack((f1, f2 + len(v1)))
    # Poke interior vertex of upper panel through lower panel.
    verts[len(v1) + 4, 2] = -0.005

    parts = [MeshData("Garment.Shell", verts, faces)]
    warn_report = audit_hero_parts(parts, strict_qa=False)
    assert warn_report["passed"] is False
    assert warn_report["gate"]["status"] == "warn"
    assert warn_report["summary"]["self_intersections"] > 0
    assert any(
        v["metric"] == "self_intersections" and "Garment.Shell" in v["detail"]
        for v in warn_report["gate"]["violations"]
    )

    with pytest.raises(MeshQAGateError) as exc_info:
        audit_hero_parts(parts, strict_qa=True)
    assert exc_info.value.report["gate"]["status"] == "failed"
    assert "self_intersections=" in str(exc_info.value)


def test_hair_card_self_overlap_policy_still_gates_hair_cross_penetrations():
    body_v, body_f = _box(center=(0.0, 0.5, 0.0), half_extent=0.15)
    # Two transversely crossed hair cards high above Body (offset so they slice mid-face).
    c1_v, c1_f = _grid(nx=2, ny=2, width=0.2, height=0.2, center=(0.0, 1.0, 0.0))
    c2_v, c2_f = _grid(nx=2, ny=2, width=0.2, height=0.2, center=(0.015, 1.0, 0.0))
    c2_v = np.column_stack((c2_v[:, 0], c2_v[:, 2] + 1.02, c2_v[:, 1] - 1.0))
    hair_v = np.vstack((c1_v, c2_v))
    hair_f = np.vstack((c1_f, c2_f + len(c1_v)))

    parts = [MeshData("Body", body_v, body_f), MeshData("Hair", hair_v, hair_f)]
    # Default policy records hair card self-intersections transparently without failing strict QA.
    rep_default = audit_hero_parts(parts, strict_qa=True)
    assert rep_default["passed"] is True
    assert rep_default["summary"]["raw_self_intersections"] > 0
    assert rep_default["summary"]["hair_card_self_intersections"] > 0
    assert rep_default["summary"]["self_intersections"] == 0

    # Strict hair-self check rejects the overlapping hair cards.
    with pytest.raises(MeshQAGateError, match="self_intersections="):
        audit_hero_parts(
            parts,
            strict_qa=True,
            thresholds={"allow_hair_card_self_intersections": False},
        )

    # Lowering hair so it slices through Body's top face (y=0.65) MUST fail strict QA.
    piercing_hair_v = hair_v.copy()
    piercing_hair_v[:, 1] -= 0.35
    with pytest.raises(MeshQAGateError, match="cross_penetrations="):
        audit_hero_parts(
            [MeshData("Body", body_v, body_f), MeshData("Hair", piercing_hair_v, hair_f)],
            strict_qa=True,
        )


# ---------------------------------------------------------------------------
# 3. Cross-Penetrating Body + Garment Pairs
# ---------------------------------------------------------------------------


def test_cross_penetrating_body_and_garment_pair_fails_strict_qa():
    body_v, body_f = _box(center=(0.0, 0.6, 0.0), half_extent=0.2)
    garment_v, garment_f = _grid(nx=3, ny=3, width=0.5, height=0.5, center=(0.0, 0.6, 0.0))
    parts = [
        MeshData("Body", body_v, body_f),
        MeshData("Garment.Shell", garment_v, garment_f),
    ]

    rep = audit_hero_parts(parts, strict_qa=False)
    assert rep["passed"] is False
    assert rep["summary"]["self_intersections"] == 0
    assert rep["summary"]["cross_penetrations"] > 0
    assert len(rep["critical_cross_pairs"]) == 1
    pair = rep["critical_cross_pairs"][0]
    assert pair["a"] == "Body"
    assert pair["b"] == "Garment.Shell"
    assert pair["a_role"] == "body"
    assert pair["b_role"] == "garment"

    with pytest.raises(MeshQAGateError, match="Body <-> Garment.Shell"):
        audit_hero_parts(parts, strict_qa=True)

    # Explicit threshold relaxation allows passing when configured.
    relaxed = audit_hero_parts(
        parts,
        strict_qa=True,
        thresholds={"max_cross_penetrations": rep["summary"]["cross_penetrations"]},
    )
    assert relaxed["passed"] is True


# ---------------------------------------------------------------------------
# 4. Flipped-Winding Closed Shells (e.g. Inverted Corneas) & Non-Manifold Edges
# ---------------------------------------------------------------------------


def test_flipped_winding_closed_cornea_shell_detected_and_gated():
    parts = _clean_hero_parts()
    # Flip winding of every triangle on Cornea.L (inside-out closed shell).
    cornea_idx = next(i for i, p in enumerate(parts) if p.name == "Cornea.L")
    cornea = parts[cornea_idx]
    parts[cornea_idx] = MeshData(
        cornea.name, cornea.vertices, cornea.faces[:, [0, 2, 1]]
    )

    rep = audit_hero_parts(parts, strict_qa=False)
    assert rep["passed"] is False
    assert rep["summary"]["flipped_winding_closed_shells"] == 1
    assert rep["summary"]["inverted_triangles"] == len(cornea.faces)
    assert rep["parts"]["Cornea.L"]["negative_volume_closed_components"] == 1
    assert rep["parts"]["Cornea.L"]["inverted_triangles"] == len(cornea.faces)

    with pytest.raises(MeshQAGateError) as exc_info:
        audit_hero_parts(parts, strict_qa=True)
    metrics = {v["metric"] for v in exc_info.value.violations}
    assert "flipped_winding_closed_shells" in metrics
    assert "inverted_triangles" in metrics

    # Mostly inside-out closed shell (10 inverted faces, 2 outward faces) must also
    # identify the majority as inverted rather than blaming the 2 outward faces.
    mostly_inv = cornea.faces.copy()
    mostly_inv[:10] = mostly_inv[:10, [0, 2, 1]]
    rep_mostly = audit_hero_parts([MeshData("Cornea.R", cornea.vertices, mostly_inv)])
    assert rep_mostly["summary"]["flipped_winding_closed_shells"] == 1
    assert rep_mostly["summary"]["inverted_triangles"] == 10


def test_non_manifold_edge_and_optional_open_boundary_threshold():
    # Three triangles sharing edge (0, 1) -> 1 non-manifold edge.
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, -1.0, 0.0],
            [0.5, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 3, 1], [0, 1, 4]], dtype=np.int64)
    rep = audit_hero_parts([MeshData("Body", verts, faces)], strict_qa=False)
    assert rep["summary"]["non_manifold_edges"] == 1
    assert rep["summary"]["open_boundary_edges"] == 6
    assert rep["passed"] is False
    with pytest.raises(MeshQAGateError, match="non_manifold_edges=1"):
        audit_hero_parts([MeshData("Body", verts, faces)], strict_qa=True)

    # Open garment grid passes default open-boundary policy, fails if limit is 0.
    gv, gf = _grid(nx=2, ny=2, width=0.3, height=0.3)
    assert audit_hero_parts([MeshData("Garment.Shell", gv, gf)], strict_qa=True)["passed"]
    with pytest.raises(MeshQAGateError, match="open_boundary_edges="):
        audit_hero_parts(
            [MeshData("Garment.Shell", gv, gf)],
            strict_qa=True,
            thresholds={"max_open_boundary_edges": 0},
        )


# ---------------------------------------------------------------------------
# 5. CLI (`workbench hero-qa`) & `sandbox.pack/1` Directory Resolution
# ---------------------------------------------------------------------------


def test_cli_hero_qa_pack_resolution_json_sidecar_and_strict_exit(tmp_path, monkeypatch, capsys):
    # Stage a synthetic sandbox.pack/1 directory with an inverted cornea.
    pack = tmp_path / "sample-pack"
    (pack / "models").mkdir(parents=True)
    (pack / "characters").mkdir(parents=True)
    parts = _clean_hero_parts()
    cornea = parts[3]
    parts[3] = MeshData(cornea.name, cornea.vertices, cornea.faces[:, [0, 2, 1]])
    _write_multi_part_glb(pack / "models/sample.glb", parts)
    (pack / "pack.json").write_text(
        json.dumps(
            {
                "format": "sandbox.pack/1",
                "id": "hero-sample",
                "name": "Sample",
                "characters": ["characters/sample.character.json"],
            }
        ),
        encoding="utf-8",
    )
    (pack / "characters/sample.character.json").write_text(
        json.dumps(
            {
                "format": "sandbox.character/1",
                "name": "Sample",
                "model": "../models/sample.glb#scene/Sample",
            }
        ),
        encoding="utf-8",
    )

    # Non-strict report-only CLI exits 0 and writes JSON sidecar.
    warn_json = tmp_path / "warn-qa.json"
    monkeypatch.setattr(
        sys, "argv", ["workbench", "hero-qa", str(pack), "--report", str(warn_json)]
    )
    cli.main()
    stdout_warn = json.loads(capsys.readouterr().out)
    assert stdout_warn["model"] == "models/sample.glb"
    assert stdout_warn["passed"] is False
    assert stdout_warn["gate"]["status"] == "warn"
    assert warn_json.is_file()

    # Strict CLI exits 2 AND still writes the JSON sidecar for triage.
    strict_json = tmp_path / "strict-qa.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["workbench", "hero-qa", str(pack), "--strict-qa", "--report", str(strict_json)],
    )
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    stdout_fail = json.loads(capsys.readouterr().out)
    assert stdout_fail["gate"]["status"] == "failed"
    assert strict_json.is_file()
    assert json.loads(strict_json.read_text(encoding="utf-8")) == stdout_fail

    # Replace model with clean hero -> strict CLI exits 0.
    _write_multi_part_glb(pack / "models/sample.glb", _clean_hero_parts())
    clean_json = tmp_path / "clean-qa.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["workbench", "hero-qa", str(pack), "--strict-qa", "--report", str(clean_json)],
    )
    cli.main()
    stdout_ok = json.loads(capsys.readouterr().out)
    assert stdout_ok["passed"] is True
    assert stdout_ok["gate"]["status"] == "passed"


# ---------------------------------------------------------------------------
# 6. Pre-Export Pipeline Integration (`export_hero` / `export_arkit_hero`)
# ---------------------------------------------------------------------------


def _setup_arkit_export_fixture(tmp_path: Path, parts: list[MeshData], *, extra_case=None):
    """Create a minimal synthetic private ARKit export case outside any Git repo."""
    private = tmp_path / "private-sample"
    private.mkdir(parents=True)
    src_glb = _write_multi_part_glb(private / "source.glb", parts)
    lic = private / "ICT-LICENSE.txt"
    lic.write_text("MIT License\n", encoding="utf-8")
    consumer = tmp_path / "consumer"
    consumer.mkdir(parents=True, exist_ok=True)
    case = {
        "format": "workbench.hero-arkit-export/1",
        "slug": "sample",
        "name": "Sample",
        "mass_kg": 70.0,
        "radius_m": 0.25,
        "project": str(private),
        "source_glb": str(src_glb),
        "ict_license": str(lic),
        "consumer": str(consumer),
        "output": str(private / "exports/sample-pack"),
        "cache": str(tmp_path / "cache"),
    }
    if extra_case:
        case.update(extra_case)
    case_path = private / "case.json"
    case_path.write_text(json.dumps(case), encoding="utf-8")
    return case_path, private / "exports/sample-pack", src_glb


def test_export_hero_pipeline_emits_mesh_qa_sidecar_and_enforces_strict_qa(
    tmp_path, monkeypatch
):
    from workbench import hero_arkit, hero_inspection

    # Defective hero: Body penetrated by Garment.Shell + inverted Cornea.L.
    bad_parts = _clean_hero_parts()
    bad_parts[3] = MeshData(
        bad_parts[3].name, bad_parts[3].vertices, bad_parts[3].faces[:, [0, 2, 1]]
    )
    bad_shell_v, bad_shell_f = _grid(nx=3, ny=3, width=0.5, height=0.5, center=(0.0, 0.6, 0.0))
    bad_parts[4] = MeshData("Garment.Shell", bad_shell_v, bad_shell_f)

    case_path, output_dir, _ = _setup_arkit_export_fixture(tmp_path, bad_parts)

    inspect_calls = {"count": 0}

    def fake_package(source, out, **_kwargs):
        Path(out).write_bytes(Path(source).read_bytes())
        return {
            "parts": {p.name: len(p.faces) for p in bad_parts},
            "hair_triangles": 0,
            "body_triangles": len(bad_parts[0].faces),
            "total_triangles": sum(len(p.faces) for p in bad_parts),
            "body_joints": 5,
            "height": 1.65,
            "eye_height": 1.47,
            "uniform_scale": 1.0,
            "globe_diameters_mm": {"Eye.L": 24.0, "Eye.R": 24.0},
            "floor_y_m": 0.0,
            "materials": ["skin", "cloth"],
            "source_sha256": "a" * 64,
            "model_sha256": "b" * 64,
        }

    def fake_inspect(_checkout, _cache, pack, model, **_kwargs):
        inspect_calls["count"] += 1
        return {
            "raw_example": f"{model} meets the hero contract",
            "raw_exit": 0,
            "pack_open": f"{pack}: 0 refusal reasons;",
            "pack_exit": 0,
            "consumer_commit": "0" * 40,
            "source_sha256": {},
            "executable_sha256": "c" * 64,
            "executable": "fake_hero_inspect",
        }

    monkeypatch.setattr(hero_arkit, "package", fake_package)
    monkeypatch.setattr(hero_inspection, "inspect", fake_inspect)

    # 1. Strict mode fails BEFORE consumer inspection and BEFORE publishing pack.
    with pytest.raises(MeshQAGateError) as exc_info:
        export_bureau.export_hero(case_path, threads=1, strict_qa=True)
    assert inspect_calls["count"] == 0
    assert not output_dir.exists()
    metrics = {v["metric"] for v in exc_info.value.violations}
    assert "cross_penetrations" in metrics
    assert "flipped_winding_closed_shells" in metrics

    # 2. CLI `--strict-qa` on `export-hero` also rejects defective export cleanly.
    args = cli.parser().parse_args(["export-hero", str(case_path), "--strict-qa"])
    assert args.strict_qa is True
    with pytest.raises(MeshQAGateError):
        cli.execute(args)
    assert not output_dir.exists()

    # 3. Default report-only mode (`strict_qa=False`) succeeds and writes reports/mesh-qa.json.
    result = export_bureau.export_hero(case_path, threads=1)
    assert inspect_calls["count"] == 1
    assert result["mesh_qa_passed"] is False
    assert result["mesh_qa_summary"]["cross_penetrations"] > 0
    assert result["mesh_qa_summary"]["flipped_winding_closed_shells"] == 1
    qa_file = output_dir / "reports/mesh-qa.json"
    assert qa_file.is_file()
    qa_doc = json.loads(qa_file.read_text(encoding="utf-8"))
    assert qa_doc["schema"] == SCHEMA
    assert qa_doc["model"] == "models/sample.glb"
    assert qa_doc["gate"]["status"] == "warn"
    export_doc = json.loads((output_dir / "reports/export.json").read_text(encoding="utf-8"))
    assert export_doc["mesh_qa"]["report"] == "reports/mesh-qa.json"
    assert export_doc["mesh_qa"]["passed"] is False
    hashes = json.loads((output_dir / "reports/file-hashes.json").read_text(encoding="utf-8"))
    assert "reports/mesh-qa.json" in hashes
    assert hashes == export_bureau.inventory(output_dir)

    # 4. Clean mesh passes strict mode and publishes atomically over previous owned pack.
    clean_parts = _clean_hero_parts()
    _write_multi_part_glb(case_path.parent / "source.glb", clean_parts)
    strict_res = export_bureau.export_hero(case_path, threads=1, strict_qa=True)
    assert strict_res["mesh_qa_passed"] is True
    assert strict_res["mesh_qa_summary"]["cross_penetrations"] == 0
    assert strict_res["mesh_qa_summary"]["flipped_winding_closed_shells"] == 0
    clean_qa_doc = json.loads((output_dir / "reports/mesh-qa.json").read_text(encoding="utf-8"))
    assert clean_qa_doc["gate"]["strict"] is True
    assert clean_qa_doc["gate"]["status"] == "passed"
    assert clean_qa_doc["passed"] is True


def test_export_case_rejects_invalid_qa_fields(tmp_path):
    case_path, _, _ = _setup_arkit_export_fixture(
        tmp_path,
        _clean_hero_parts(),
        extra_case={"strict_qa": "yes"},
    )
    with pytest.raises(ValueError, match="strict_qa must be a boolean"):
        export_bureau._arkit_case(case_path)

    case_path2, _, _ = _setup_arkit_export_fixture(
        tmp_path / "second",
        _clean_hero_parts(),
        extra_case={"qa_thresholds": {"bogus_key": 0}},
    )
    with pytest.raises(ValueError, match="Unknown mesh QA threshold"):
        export_bureau._arkit_case(case_path2)


def test_dna_export_hero_runs_pre_export_mesh_qa_before_admission(tmp_path, monkeypatch):
    """Verify DNA `export_hero` runs mesh QA on the assembled/dressed GLB before admission."""
    from workbench import (
        hero_inspection,
        hero_model,
        hero_payload,
        hero_registration,
    )

    private = tmp_path / "private-dna"
    private.mkdir()
    locked = private / "locked"
    (locked / "deployment").mkdir(parents=True)
    scene_blend = locked / "artist-editable.blend"
    scene_blend.write_bytes(b"blend")
    cards_glb = locked / "deployment/hair-cards.glb"
    cards_glb.write_bytes(b"cards")
    head_dna = private / "head.dna"
    head_dna.write_bytes(b"head-dna")
    body_dna = private / "body.dna"
    body_dna.write_bytes(b"body-dna")
    head_sha = export_bureau.fingerprint(head_dna)
    body_sha = export_bureau.fingerprint(body_dna)
    (locked / "canonical.json").write_text(
        json.dumps(
            {
                "scene": export_bureau.fingerprint(scene_blend),
                "dna_sha256": head_sha,
                "package_files": {"hair-cards.glb": export_bureau.fingerprint(cards_glb)},
            }
        ),
        encoding="utf-8",
    )
    (locked / "case.json").write_text(
        json.dumps({"dna_sha256": head_sha, "rest": "rest.npz", "topology": "topo.json"}),
        encoding="utf-8",
    )
    for folder in ("bindings", "dcc/Maps", "dcc/Masks", "lookdev", "consumer", "matgraph"):
        (private / folder).mkdir(parents=True)
    (private / "dcc/ExportManifest.json").write_text(
        json.dumps(
            {
                "exportEngineVersion": "5.8.0",
                "exportPluginVersion": "1.0.0",
                "exportedAt": "2026.12.05-00.00.00",
            }
        ),
        encoding="utf-8",
    )
    output_dir = private / "exports/sample-dna-pack"
    case = {
        "format": "workbench.hero-export/1",
        "slug": "sample",
        "name": "Sample",
        "mass_kg": 72.0,
        "radius_m": 0.26,
        "head_sha256": head_sha,
        "body_sha256": body_sha,
        "creator_version": "1.0.0",
        "project": str(private),
        "locked": str(locked),
        "material_graph": str(private / "matgraph"),
        "body_dna": str(body_dna),
        "head_dna": str(head_dna),
        "bindings": str(private / "bindings"),
        "dcc": str(private / "dcc"),
        "lookdev": str(private / "lookdev"),
        "consumer": str(private / "consumer"),
        "output": str(output_dir),
        "cache": str(tmp_path / "cache"),
    }
    case_path = private / "dna-case.json"
    case_path.write_text(json.dumps(case), encoding="utf-8")

    # Assemble a defective Body + Garment.Shell GLB (penetrating garment).
    body_v, body_f = _box(center=(0.0, 0.6, 0.0), half_extent=0.2)
    shell_v, shell_f = _grid(nx=3, ny=3, width=0.5, height=0.5, center=(0.0, 0.6, 0.0))
    state = {"parts": [MeshData("Body", body_v, body_f), MeshData("Garment.Shell", shell_v, shell_f)]}
    calls = {"inspect": 0}

    monkeypatch.setattr(export_bureau, "run_native", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        hero_registration,
        "register",
        lambda *_a, **_kw: {
            "controls": ["ctrl"],
            "border_vertices": 16,
            "portrait_max_mm": 0.1,
            "joint_rotation_max_deg": 0.1,
            "morph_entries_per_role": {},
            "common_joints": {"neck_01": 0.1, "head": 0.1},
        },
    )
    monkeypatch.setattr(
        hero_inspection,
        "control_map",
        lambda *_a, **_kw: ({"map": {"a": {"ctrl": 1.0}}}, "synthetic"),
    )

    def fake_assemble(_cards, _capture, _reg, _maps, out, **_kw):
        _write_multi_part_glb(Path(out), state["parts"])
        return {
            "hair_triangles": 0,
            "body_triangles": len(body_f),
            "total_triangles": sum(len(p.faces) for p in state["parts"]),
            "native_neck_border_max_mm": 0.01,
            "body_joints": 10,
            "height": 1.72,
            "eye_height": 1.58,
            "native_eye_extents_mm": [[24.0, 24.0, 24.0]],
        }

    monkeypatch.setattr(hero_model, "assemble", fake_assemble)
    monkeypatch.setattr(
        hero_model,
        "inspect_model",
        lambda _m: {"parts": {p.name: len(p.faces) for p in state["parts"]}},
    )
    monkeypatch.setattr(hero_payload, "face_files", lambda *_a, **_kw: ([], {}))
    monkeypatch.setattr(hero_payload, "groom_files", lambda *_a, **_kw: {})

    def fake_inspect(_c, _cache, pack, model, **_kw):
        calls["inspect"] += 1
        return {
            "raw_example": f"{model} ok",
            "raw_exit": 0,
            "pack_open": f"{pack}: 0 refusal reasons;",
            "pack_exit": 0,
            "consumer_commit": "0" * 40,
            "source_sha256": {},
            "executable_sha256": "d" * 64,
            "executable": "fake_hero_inspect",
        }

    monkeypatch.setattr(hero_inspection, "inspect", fake_inspect)

    # Strict QA fails before inspect/publish when garment penetrates body.
    with pytest.raises(MeshQAGateError, match="Body <-> Garment.Shell"):
        export_bureau.export_hero(case_path, threads=1, strict_qa=True)
    assert calls["inspect"] == 0
    assert not output_dir.exists()

    # Non-strict mode publishes pack with reports/mesh-qa.json and hashes it.
    res = export_bureau.export_hero(case_path, threads=1)
    assert calls["inspect"] == 1
    assert res["mesh_qa_passed"] is False
    assert (output_dir / "reports/mesh-qa.json").is_file()
    qa_doc = json.loads((output_dir / "reports/mesh-qa.json").read_text(encoding="utf-8"))
    assert qa_doc["model"] == "models/sample-body.glb"
    assert qa_doc["summary"]["cross_penetrations"] > 0
    hashes = json.loads((output_dir / "reports/file-hashes.json").read_text(encoding="utf-8"))
    assert "reports/mesh-qa.json" in hashes

    # Case-level `"strict_qa": true` with clean geometry passes and publishes.
    clean_shell_v, clean_shell_f = _grid(
        nx=3, ny=3, width=0.5, height=0.5, center=(0.0, 0.6, 0.30)
    )
    state["parts"] = [
        MeshData("Body", body_v, body_f),
        MeshData("Garment.Shell", clean_shell_v, clean_shell_f),
    ]
    case_path.write_text(json.dumps({**case, "strict_qa": True}), encoding="utf-8")
    res_clean = export_bureau.export_hero(case_path, threads=1)
    assert res_clean["mesh_qa_passed"] is True
    clean_qa = json.loads((output_dir / "reports/mesh-qa.json").read_text(encoding="utf-8"))
    assert clean_qa["gate"]["strict"] is True
    assert clean_qa["gate"]["status"] == "passed"

