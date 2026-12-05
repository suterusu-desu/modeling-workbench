# SPDX-License-Identifier: MIT
"""Deterministic CPU oracle tests for exact triangle intersection and Untangling26 adapter."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from workbench import cli
from workbench.hero_model import write_glb
from workbench.mesh_untangle import (
    UNTANGLING26_PROVENANCE,
    MeshData,
    audit_mesh,
    audit_mesh_files,
    audit_scene_parts,
    detect_untangling26,
    find_cross_penetrations,
    find_self_intersections,
    load_mesh_file,
    measure_silhouette_and_displacement,
    tri_tri_intersect_batch,
    untangle_mesh,
    write_obj,
)


def _unit_box(center=(0.0, 0.0, 0.0), half_extent=0.5):
    """Outward-oriented closed axis-aligned box (8 verts, 12 tris)."""
    cx, cy, cz = center
    h = float(half_extent)
    verts = np.array(
        [
            [cx - h, cy - h, cz - h],  # 0
            [cx + h, cy - h, cz - h],  # 1
            [cx + h, cy + h, cz - h],  # 2
            [cx - h, cy + h, cz - h],  # 3
            [cx - h, cy - h, cz + h],  # 4
            [cx + h, cy - h, cz + h],  # 5
            [cx + h, cy + h, cz + h],  # 6
            [cx - h, cy + h, cz + h],  # 7
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # -Z
            [4, 5, 6],
            [4, 6, 7],  # +Z
            [0, 1, 5],
            [0, 5, 4],  # -Y
            [2, 3, 7],
            [2, 7, 6],  # +Y
            [0, 4, 7],
            [0, 7, 3],  # -X
            [1, 2, 6],
            [1, 6, 5],  # +X
        ],
        dtype=np.int64,
    )
    return verts, faces


def _flat_grid(nx=4, ny=4, width=0.4, height=0.4, z=0.0):
    """Outward (+Z) oriented triangulated grid."""
    xs = np.linspace(-width / 2, width / 2, nx + 1)
    ys = np.linspace(-height / 2, height / 2, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts = np.column_stack((gx.ravel(), gy.ravel(), np.full(gx.size, z)))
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


def _folded_cloth_sheet():
    """Return `(folded_verts, clean_verts, faces)` for a local non-adjacent self-crossing.

    Outer boundary stays identical (`silhouette_iou_proxy >= 0.98`); an interior
    flap dips through a second non-adjacent interior panel by ~2 mm.
    """
    v1, f1 = _flat_grid(nx=4, ny=4, width=0.6, height=0.6, z=0.0)
    v2, f2 = _flat_grid(nx=2, ny=2, width=0.2, height=0.2, z=0.004)
    clean = np.vstack((v1, v2))
    all_f = np.vstack((f1, f2 + len(v1)))

    folded = clean.copy()
    # Poke the center vertex of patch 2 (index len(v1) + 4) down through sheet 1 by 6 mm.
    folded[len(v1) + 4, 2] = -0.002
    return folded, clean, all_f


# ---------------------------------------------------------------------------
# 1. Exact Moller Triangle-Triangle Intersection Tests
# ---------------------------------------------------------------------------


def test_moller_exact_primitives_and_boundary_cases():
    # Case 0: Transverse piercing cross (perpendicular triangles piercing interiors).
    v0_a = np.array([[0.0, 0.0, 0.0]])
    v1_a = np.array([[1.0, 0.0, 0.0]])
    v2_a = np.array([[0.5, 1.0, 0.0]])
    u0_a = np.array([[0.5, 0.2, -0.5]])
    u1_a = np.array([[0.5, 0.8, -0.5]])
    u2_a = np.array([[0.5, 0.5, 0.5]])

    # Case 1: Separated triangles whose AABBs overlap (tilted planes, no crossing).
    v0_b = np.array([[0.0, 0.0, 0.0]])
    v1_b = np.array([[1.0, 0.0, 0.0]])
    v2_b = np.array([[0.0, 1.0, 0.0]])
    u0_b = np.array([[0.6, 0.6, -0.2]])
    u1_b = np.array([[1.0, 0.6, 0.2]])
    u2_b = np.array([[0.6, 1.0, 0.2]])

    # Case 2: Coplanar overlapping triangles.
    v0_c = np.array([[0.0, 0.0, 0.0]])
    v1_c = np.array([[1.0, 0.0, 0.0]])
    v2_c = np.array([[0.0, 1.0, 0.0]])
    u0_c = np.array([[0.2, 0.2, 0.0]])
    u1_c = np.array([[1.2, 0.2, 0.0]])
    u2_c = np.array([[0.2, 1.2, 0.0]])

    # Case 3: Coplanar edge-touching only (0 overlap area).
    v0_d = np.array([[0.0, 0.0, 0.0]])
    v1_d = np.array([[1.0, 0.0, 0.0]])
    v2_d = np.array([[0.5, 1.0, 0.0]])
    u0_d = np.array([[0.0, 0.0, 0.0]])
    u1_d = np.array([[1.0, 0.0, 0.0]])
    u2_d = np.array([[0.5, -1.0, 0.0]])

    # Case 4: Non-coplanar boundary hinge (like a clean Head/Body neck seam).
    v0_e = np.array([[0.0, 0.0, 0.0]])
    v1_e = np.array([[1.0, 0.0, 0.0]])
    v2_e = np.array([[0.5, 1.0, 0.0]])
    u0_e = np.array([[0.0, 0.0, 0.0]])
    u1_e = np.array([[1.0, 0.0, 0.0]])
    u2_e = np.array([[0.5, 0.0, 1.0]])

    # Case 5: Single edge piercing interior of another triangle (third vertex far away).
    v0_f = np.array([[0.0, 0.0, 0.0]])
    v1_f = np.array([[1.0, 0.0, 0.0]])
    v2_f = np.array([[0.0, 1.0, 0.0]])
    u0_f = np.array([[0.25, 0.25, 0.5]])
    u1_f = np.array([[0.25, 0.25, -0.5]])
    u2_f = np.array([[2.0, 2.0, -0.5]])

    # Case 6: Parallel separated planes (z = 0 vs z = 0.01).
    v0_g = np.array([[0.0, 0.0, 0.0]])
    v1_g = np.array([[1.0, 0.0, 0.0]])
    v2_g = np.array([[0.0, 1.0, 0.0]])
    u0_g = np.array([[0.0, 0.0, 0.01]])
    u1_g = np.array([[1.0, 0.0, 0.01]])
    u2_g = np.array([[0.0, 1.0, 0.01]])

    v0 = np.vstack((v0_a, v0_b, v0_c, v0_d, v0_e, v0_f, v0_g))
    v1 = np.vstack((v1_a, v1_b, v1_c, v1_d, v1_e, v1_f, v1_g))
    v2 = np.vstack((v2_a, v2_b, v2_c, v2_d, v2_e, v2_f, v2_g))
    u0 = np.vstack((u0_a, u0_b, u0_c, u0_d, u0_e, u0_f, u0_g))
    u1 = np.vstack((u1_a, u1_b, u1_c, u1_d, u1_e, u1_f, u1_g))
    u2 = np.vstack((u2_a, u2_b, u2_c, u2_d, u2_e, u2_f, u2_g))

    hits = tri_tri_intersect_batch(v0, v1, v2, u0, u1, u2, strict=True)
    assert hits.tolist() == [True, False, True, False, False, True, False]


# ---------------------------------------------------------------------------
# 2. BVH vs Brute-Force Oracle Parity + UV Seam Welding
# ---------------------------------------------------------------------------


def test_clean_box_and_uv_seam_split_vertices_have_zero_self_intersections():
    verts, faces = _unit_box()
    report = audit_mesh(verts, faces, name="box")
    assert report["passed"] is True
    assert report["self_intersections"] == 0
    assert report["degenerate_or_inverted"] == 0

    # Unweld every triangle (simulating hard normal / UV seam splits on every edge).
    split_verts = verts[faces].reshape(-1, 3)
    split_faces = np.arange(len(split_verts), dtype=np.int64).reshape(-1, 3)
    split_report = audit_mesh(split_verts, split_faces, name="uv_split_box")
    assert split_report["vertices"] == 36
    assert split_report["welded_vertices"] == 8
    assert split_report["self_intersections"] == 0
    assert split_report["degenerate_or_inverted"] == 0
    assert split_report["passed"] is True


def test_bvh_matches_exhaustive_bruteforce_oracle_on_random_soup():
    rng = np.random.default_rng(2026)
    n_tris = 75
    centers = rng.uniform(-0.15, 0.15, size=(n_tris, 1, 3))
    offsets = rng.uniform(-0.08, 0.08, size=(n_tris, 3, 3))
    tris_v = centers + offsets
    verts = tris_v.reshape(-1, 3)
    faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)

    bvh_res = find_self_intersections(verts, faces, witness_limit=10_000)

    # Brute-force O(N^2) exact reference.
    pairs_i, pairs_j = np.triu_indices(n_tris, k=1)
    brute_hits = tri_tri_intersect_batch(
        tris_v[pairs_i, 0],
        tris_v[pairs_i, 1],
        tris_v[pairs_i, 2],
        tris_v[pairs_j, 0],
        tris_v[pairs_j, 1],
        tris_v[pairs_j, 2],
    )
    expected_pairs = {
        (int(i), int(j))
        for i, j in zip(pairs_i[brute_hits], pairs_j[brute_hits], strict=True)
    }
    observed_pairs = {tuple(p) for p in bvh_res["witness_pairs"]}
    assert bvh_res["count"] == len(expected_pairs)
    assert observed_pairs == expected_pairs
    assert bvh_res["count"] > 0


# ---------------------------------------------------------------------------
# 3. Cross-Mesh Penetrations (Including Edge-Chord Piercing Missed by Vert Tests)
# ---------------------------------------------------------------------------


def test_edge_chord_penetration_caught_even_when_all_vertices_are_outside():
    """All garment vertices lie strictly outside the body, yet a triangle chords through."""
    body_v, body_f = _unit_box(center=(0.0, 0.0, 0.0), half_extent=0.2)
    # Large garment triangle whose 3 vertices are all > 0.15 m outside the box,
    # yet the triangle face slices cleanly through the corner (0.2, 0.2, 0.2).
    garment_v = np.array(
        [
            [0.5, -0.1, 0.05],
            [-0.1, 0.5, 0.05],
            [0.05, 0.05, 0.5],
        ],
        dtype=np.float64,
    )
    garment_f = np.array([[0, 1, 2]], dtype=np.int64)
    # Verify every garment vertex really is outside the body AABB.
    assert np.all(np.max(np.abs(garment_v), axis=1) > 0.2)

    report = audit_mesh(
        garment_v,
        garment_f,
        obstacle_vertices=body_v,
        obstacle_faces=body_f,
        name="garment",
        obstacle_name="body",
    )
    assert report["self_intersections"] == 0
    assert report["cross_penetrations"] > 0
    assert report["passed"] is False


def test_cross_bvh_matches_bruteforce_and_ignores_clean_neck_seam():
    # Two adjacent grids sharing an exact edge along y = 0 (like Head and Body at neck).
    lower_v, lower_f = _flat_grid(nx=3, ny=2, width=0.3, height=0.2, z=0.0)
    lower_v[:, 1] -= 0.1  # y in [-0.2, 0.0]
    upper_v, upper_f = _flat_grid(nx=3, ny=2, width=0.3, height=0.2, z=0.0)
    upper_v[:, 1] += 0.1  # y in [0.0, 0.2]
    # Bend upper grid slightly forward in Z so they meet at a clean crease along y=0.
    upper_v[:, 2] += 0.2 * upper_v[:, 1]

    seam_res = find_cross_penetrations(lower_v, lower_f, upper_v, upper_f)
    assert seam_res["count"] == 0

    # Push upper grid past the seam so its tilted sheet crosses z=0 inside y in [-0.2, 0].
    penetrating_v = upper_v.copy()
    penetrating_v[:, 1] -= 0.05
    penetrating_v[:, 2] -= 0.005
    hit_res = find_cross_penetrations(
        lower_v, lower_f, penetrating_v, upper_f, witness_limit=10_000
    )

    # Verify exact match with brute-force cross test.
    la, lb = np.meshgrid(
        np.arange(len(lower_f)), np.arange(len(upper_f)), indexing="ij"
    )
    la, lb = la.ravel(), lb.ravel()
    tva = lower_v[lower_f]
    tvb = penetrating_v[upper_f]
    bf = tri_tri_intersect_batch(
        tva[la, 0], tva[la, 1], tva[la, 2], tvb[lb, 0], tvb[lb, 1], tvb[lb, 2]
    )
    assert hit_res["count"] == int(bf.sum())
    assert hit_res["count"] > 0


# ---------------------------------------------------------------------------
# 4. Degenerate and Inverted Triangle Detection
# ---------------------------------------------------------------------------


def test_degenerate_and_inverted_triangles_detected():
    # Single flipped winding face in a clean grid.
    verts, faces = _flat_grid(nx=3, ny=3)
    flipped = faces.copy()
    flipped[4] = flipped[4, [0, 2, 1]]
    rep_flip = audit_mesh(verts, flipped)
    assert rep_flip["degenerate_triangles"] == 0
    assert rep_flip["inverted_triangles"] == 1
    assert rep_flip["degenerate_or_inverted"] == 1
    assert rep_flip["passed"] is False

    # Degenerate collinear triangle appended to a clean box.
    bv, bf = _unit_box()
    extra_v = np.vstack((bv, [[2.0, 0.0, 0.0], [2.5, 0.0, 0.0], [3.0, 0.0, 0.0]]))
    extra_f = np.vstack((bf, [[8, 9, 10]]))
    rep_deg = audit_mesh(extra_v, extra_f)
    assert rep_deg["degenerate_triangles"] == 1
    assert rep_deg["degenerate_or_inverted"] == 1
    assert rep_deg["passed"] is False

    # Inside-out closed box (negative signed volume).
    inv_f = bf[:, [0, 2, 1]]
    rep_inv = audit_mesh(bv, inv_f)
    assert rep_inv["negative_volume_closed_components"] == 1
    assert rep_inv["inverted_triangles"] == len(bf)
    assert rep_inv["degenerate_or_inverted"] == len(bf)
    assert rep_inv["passed"] is False


# ---------------------------------------------------------------------------
# 5. Silhouette IoU Proxy & No-Shrinking Verification (D90)
# ---------------------------------------------------------------------------


def test_silhouette_iou_catches_laplacian_shrinking_and_accepts_local_untangle():
    verts, faces = _unit_box(half_extent=0.5)
    # 5% uniform inward shrink (classic Laplacian smoothing shrinkage).
    shrunk = verts * 0.95
    stats = measure_silhouette_and_displacement(verts, shrunk, faces)
    assert stats["silhouette_iou_proxy"] < 0.94
    assert stats["bbox_volume_retention"] == pytest.approx(0.95**3, rel=1e-4)
    assert stats["mean_signed_normal_disp_mm"] < -20.0
    assert stats["max_disp_mm"] > 40.0

    # Local fold repair without moving the outer silhouette.
    folded, clean, all_f = _folded_cloth_sheet()
    local_stats = measure_silhouette_and_displacement(folded, clean, all_f)
    assert local_stats["silhouette_iou_proxy"] >= 0.98
    assert local_stats["max_disp_mm"] == pytest.approx(6.0, abs=1e-6)
    assert local_stats["bbox_volume_retention"] <= 1.0


# ---------------------------------------------------------------------------
# 6. Untangling26 (c8a3cd61551d, Apache-2.0) Adapter Tests
# ---------------------------------------------------------------------------


def test_unavailable_backend_refuses_silent_smoothing_fallback(monkeypatch):
    monkeypatch.delenv("UNTANGLING26_BIN", raising=False)
    monkeypatch.delenv("UNTANGLING26_ROOT", raising=False)
    monkeypatch.setattr("workbench.mesh_untangle.shutil.which", lambda _: None)
    monkeypatch.setattr("workbench.mesh_untangle.importlib.util.find_spec", lambda _: None)

    det = detect_untangling26()
    assert det["available"] is False
    assert det["provenance"] == UNTANGLING26_PROVENANCE
    assert "source_build_pinned" in det["install_instructions"]

    folded, _, faces = _folded_cloth_sheet()
    res = untangle_mesh(folded, faces)
    assert res["status"] == "unavailable"
    assert res["passed"] is False
    assert res["repaired_vertices"] is None
    assert res["before"]["self_intersections"] > 0
    assert res["provenance"]["commit"] == "c8a3cd61551d"
    assert res["provenance"]["license"] == "Apache-2.0"


def test_already_clean_mesh_short_circuits_without_backend():
    verts, faces = _unit_box()
    res = untangle_mesh(verts, faces)
    assert res["status"] == "already_clean"
    assert res["passed"] is True
    assert np.array_equal(res["repaired_vertices"], verts)


def _write_fake_untangling26_cli(tmp_path: Path, behavior: str, target_verts: np.ndarray):
    """Create a cross-platform fake `untangling26` executable matching upstream CLI."""
    script = tmp_path / f"fake_u26_{behavior}.py"
    target_json = json.dumps(target_verts.tolist())
    script.write_text(
        f"""import json, sys
from pathlib import Path
import numpy as np
from workbench.mesh_untangle import MeshData, load_obj_parts, write_obj

args = sys.argv[1:]
positionals = []
i = 0
while i < len(args):
    a = args[i]
    if a in ("--material", "--backend", "--physics", "--max-iters", "--response-depth",
             "--direction-iters", "--pcg-iters", "--max-contours"):
        i += 2
    elif a.startswith("--"):
        i += 1
    else:
        positionals.append(a)
        i += 1

inputs = [Path(p) for p in positionals[:-1]]
out_dir = Path(positionals[-1])
out_dir.mkdir(parents=True, exist_ok=True)
bodies = [load_obj_parts(p)[0] for p in inputs]
behavior = {behavior!r}
target = np.asarray({target_json}, dtype=np.float64)

if behavior == "honest_fix":
    repaired = [MeshData(bodies[0].name, target, bodies[0].faces)]
    converged = True
    rc = 0
elif behavior == "dishonest_no_fix":
    repaired = bodies
    converged = True  # Lies that it converged while leaving intersections!
    rc = 0
elif behavior == "shrink_cheater":
    # Removes intersections by shrinking whole mesh by 15% around centroid.
    c = target.mean(axis=0)
    repaired = [MeshData(bodies[0].name, c + 0.85 * (target - c), bodies[0].faces)]
    converged = True
    rc = 0
else:
    sys.exit(2)

resolved = out_dir / "resolved.obj"
write_obj(resolved, repaired)
outputs = [str(resolved)]
summary = {{
    "inputs": [str(p) for p in inputs],
    "outputs": outputs,
    "converged": converged,
    "stop_reason": "zero_intersections" if converged else "iteration_budget",
    "initial_ef_pairs": 8,
    "final_ef_pairs": 0 if converged else 8,
    "iterations": 3,
    "solver_calls": 4,
    "elapsed_seconds": 0.01,
    "history": [{{"iteration": 0, "ef_pairs": 8, "contours": 1}},
                {{"iteration": 3, "ef_pairs": 0, "contours": 0}}],
}}
(out_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
sys.exit(rc)
""",
        encoding="utf-8",
    )
    if os.name == "nt":
        wrapper = tmp_path / f"untangling26_{behavior}.cmd"
        wrapper.write_text(
            f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n',
            encoding="utf-8",
        )
        return wrapper
    wrapper = tmp_path / f"untangling26_{behavior}.sh"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    return wrapper


def test_cli_adapter_verifies_honest_repair_and_rejects_liar_or_shrinker(tmp_path):
    folded, clean, faces = _folded_cloth_sheet()

    honest_bin = _write_fake_untangling26_cli(tmp_path, "honest_fix", clean)
    ok = untangle_mesh(
        folded,
        faces,
        binary=honest_bin,
        max_disp_mm=10.0,
        min_silhouette_iou=0.98,
        min_bbox_volume_retention=0.5,
    )
    assert ok["status"] == "verified"
    assert ok["passed"] is True
    assert ok["before"]["self_intersections"] > 0
    assert ok["after"]["self_intersections"] == 0
    assert ok["after"]["silhouette_iou_proxy"] >= 0.98
    assert ok["repaired_vertices"] is not None

    # Dishonest solver claims converged=True while leaving intersections -> REJECT!
    liar_bin = _write_fake_untangling26_cli(tmp_path, "dishonest_no_fix", clean)
    rej_liar = untangle_mesh(folded, faces, binary=liar_bin)
    assert rej_liar["status"] == "rejected"
    assert rej_liar["passed"] is False
    assert rej_liar["repaired_vertices"] is None
    assert any("Residual self-intersections" in r for r in rej_liar["rejection_reasons"])

    # Shrinker removes intersections by shrinking silhouette 15% -> REJECT!
    shrink_bin = _write_fake_untangling26_cli(tmp_path, "shrink_cheater", clean)
    rej_shrink = untangle_mesh(
        folded,
        faces,
        binary=shrink_bin,
        max_disp_mm=10.0,
        min_silhouette_iou=0.98,
    )
    assert rej_shrink["status"] == "rejected"
    assert rej_shrink["passed"] is False
    assert any("Silhouette IoU" in r for r in rej_shrink["rejection_reasons"])
    assert any("Max displacement" in r for r in rej_shrink["rejection_reasons"])


def test_python_lcs_py_adapter_pins_obstacle_and_verifies_cross_penetration():
    body_v, body_f = _unit_box(center=(0.0, 0.0, 0.0), half_extent=0.2)
    # Clean outer cloth panel in front of the +Z face of the box.
    clean_g_v, g_f = _flat_grid(nx=4, ny=4, width=0.5, height=0.5, z=0.205)
    bad_g_v = clean_g_v.copy()
    bad_g_v[12, 2] = 0.195  # Center vertex pokes 5 mm inside the +Z=0.200 body face!

    recorded = {"fixed_calls": [], "auto_scaling": [], "cleaned_up": False}

    class FakeWorldData:
        def __init__(self, name, v, f):
            self.name = name
            self.v = np.array(v, dtype=np.float64, copy=True)
            self.f = np.array(f, dtype=np.int32, copy=True)

        def set_auto_scaling(self, enabled):
            recorded["auto_scaling"].append((self.name, enabled))

        def set_physics_material_cloth(self):
            pass

        def set_physics_material_rigid(self, thickness=1e-3, stiffness=1e4):
            pass

        def add_fixed_point_by_indices(self, indices):
            recorded["fixed_calls"].append((self.name, len(indices)))

    class FakeSolver:
        def __init__(self):
            self.worlds = []
            self.step_count = 0
            self.cfg = SimpleNamespace(gravity=SimpleNamespace(x=0.0, y=-9.8, z=0.0))

        def init_device(self, backend_name=None):
            recorded["backend"] = backend_name

        def create_world_data_from_array(self, name, v, f):
            return FakeWorldData(name, v, f)

        def register_world_data(self, w):
            self.worlds.append(w)
            return len(self.worlds) - 1

        def init_solver(self):
            pass

        def get_config(self):
            return self.cfg

        def get_sim_result(self):
            return [w.v for w in self.worlds], [w.f for w in self.worlds]

        def physics_step_cpu(self):
            self.step_count += 1
            if self.step_count == 1:
                # Move the garment's normalized center vertex back out to clean_g_v.
                # Infer normalization from body_v range.
                lower = np.min([bad_g_v.min(0), body_v.min(0)], axis=0)
                upper = np.max([bad_g_v.max(0), body_v.max(0)], axis=0)
                center = 0.5 * (lower + upper)
                scale = float(np.max(upper - lower))
                self.worlds[0].v = (clean_g_v - center) / scale

        def physics_step_gpu(self):
            self.physics_step_cpu()

        def get_intersection_contour_data(self):
            if self.step_count == 1:
                return {"num_pairs": np.array([4]), "num_contours": np.array([1])}
            return {"num_pairs": np.array([0]), "num_contours": np.array([0])}

        def cleanup_device(self):
            recorded["cleaned_up"] = True

    fake_lcs = SimpleNamespace(NewtonSolver=FakeSolver)
    res = untangle_mesh(
        bad_g_v,
        g_f,
        obstacle_vertices=body_v,
        obstacle_faces=body_f,
        name="Garment.Poncho",
        obstacle_name="Body",
        lcs_module=fake_lcs,
        backend="vk",
        max_disp_mm=15.0,
        min_silhouette_iou=0.98,
        min_bbox_volume_retention=0.0,
    )
    assert res["status"] == "verified"
    assert res["passed"] is True
    assert res["before"]["cross_penetrations"] > 0
    assert res["after"]["cross_penetrations"] == 0
    assert res["after"]["self_intersections"] == 0
    assert recorded["cleaned_up"] is True
    assert recorded["backend"] == "vk"
    assert recorded["fixed_calls"] == [("Body", len(body_v))]
    assert recorded["auto_scaling"] == [("Garment.Poncho", False), ("Body", False)]


# ---------------------------------------------------------------------------
# 7. GLB / OBJ Loading & CLI Subcommand Integration
# ---------------------------------------------------------------------------


def test_glb_obj_audit_and_cli_integration(tmp_path, asset):
    # Audit synthetic GLB from conftest fixture.
    parts = load_mesh_file(asset)
    assert len(parts) == 1
    rep = audit_mesh_files([asset])
    assert rep["summary"]["part_count"] == 1
    assert rep["summary"]["total_triangles"] == 4

    # Build a two-part GLB (Body + Garment.Poncho) with an intentional crossing.
    body_v, body_f = _unit_box(center=(0.0, 0.5, 0.0), half_extent=0.2)
    garment_v, garment_f = _flat_grid(nx=2, ny=2, width=0.5, height=0.5, z=0.0)
    garment_v[:, 1] += 0.5  # Slices right through the body box!

    blob = bytearray()
    views = []
    accessors = []

    def add_arr(arr, kind, comp):
        blob.extend(b"\0" * (-len(blob) % 4))
        off = len(blob)
        raw = np.ascontiguousarray(arr).tobytes()
        blob.extend(raw)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        accessors.append(
            {
                "bufferView": len(views) - 1,
                "componentType": comp,
                "count": len(arr),
                "type": kind,
            }
        )
        return len(accessors) - 1

    b_pos = add_arr(body_v.astype("<f4"), "VEC3", 5126)
    b_idx = add_arr(body_f.ravel().astype("<u4"), "SCALAR", 5125)
    g_pos = add_arr(garment_v.astype("<f4"), "VEC3", 5126)
    g_idx = add_arr(garment_f.ravel().astype("<u4"), "SCALAR", 5125)
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "Body", "mesh": 0},
            {"name": "Garment.Poncho", "mesh": 1},
        ],
        "meshes": [
            {"name": "Body", "primitives": [{"attributes": {"POSITION": b_pos}, "indices": b_idx}]},
            {"name": "Garment.Poncho", "primitives": [{"attributes": {"POSITION": g_pos}, "indices": g_idx}]},
        ],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    scene_glb = tmp_path / "dressed.glb"
    write_glb(scene_glb, doc, blob)

    # CLI audit subcommand.
    report_json = tmp_path / "audit.json"
    args = cli.parser().parse_args(
        ["mesh-untangle", "audit", str(scene_glb), "--report", str(report_json)]
    )
    out = cli.execute(args)
    assert out["passed"] is False
    assert out["summary"]["cross_penetrations"] > 0
    assert report_json.is_file()

    # OBJ round-trip + audit_scene_parts.
    obj_path = tmp_path / "box.obj"
    write_obj(obj_path, [MeshData("Box", body_v, body_f)])
    loaded = load_mesh_file(obj_path)
    assert len(loaded) == 1
    np.testing.assert_allclose(loaded[0].vertices, body_v)
    np.testing.assert_array_equal(loaded[0].faces, body_f)
    clean_scene = audit_scene_parts(loaded)
    assert clean_scene["passed"] is True

    # CLI doctor subcommand.
    doc_args = cli.parser().parse_args(["mesh-untangle", "doctor"])
    doc_out = cli.execute(doc_args)
    assert doc_out["provenance"]["commit"] == "c8a3cd61551d"


def test_normal_reversal_and_moved_obstacle_cheat_are_rejected(tmp_path):
    """Post-verification rejects normal inversions and obstacle-moving cheats."""
    body_v, body_f = _unit_box(center=(0.0, 0.0, 0.0), half_extent=0.2)
    clean_g_v, g_f = _flat_grid(nx=4, ny=4, width=0.5, height=0.5, z=0.205)
    bad_g_v = clean_g_v.copy()
    bad_g_v[12, 2] = 0.195

    # Case A: Solver moves the obstacle away instead of moving the garment clear.
    class CheatingObstacleSolver:
        def __init__(self):
            self.worlds = []
            self.step = 0
            self.cfg = SimpleNamespace(gravity=SimpleNamespace(x=0.0, y=0.0, z=0.0))

        def init_device(self, backend_name=None):
            pass

        def create_world_data_from_array(self, name, v, f):
            return SimpleNamespace(
                name=name,
                v=np.array(v, dtype=np.float64, copy=True),
                f=np.array(f, dtype=np.int32, copy=True),
                set_auto_scaling=lambda _: None,
                set_physics_material_cloth=lambda: None,
                add_fixed_point_by_indices=lambda _: None,
            )

        def register_world_data(self, w):
            self.worlds.append(w)
            return len(self.worlds) - 1

        def init_solver(self):
            pass

        def get_config(self):
            return self.cfg

        def get_sim_result(self):
            return [w.v for w in self.worlds], [w.f for w in self.worlds]

        def physics_step_cpu(self):
            self.step += 1
            # Cheat: push obstacle backward in -Z while leaving garment untouched!
            self.worlds[1].v[:, 2] -= 0.2

        def get_intersection_contour_data(self):
            return {"num_pairs": np.array([0]), "num_contours": np.array([0])}

        def cleanup_device(self):
            pass

    res_cheat = untangle_mesh(
        bad_g_v,
        g_f,
        obstacle_vertices=body_v,
        obstacle_faces=body_f,
        lcs_module=SimpleNamespace(NewtonSolver=CheatingObstacleSolver),
        backend="vk",
    )
    assert res_cheat["status"] == "rejected"
    assert res_cheat["passed"] is False
    assert any("cross-mesh penetrations" in r for r in res_cheat["rejection_reasons"])

    # Case B: Reference-to-deformed normal reversal catches inverted triangle.
    verts, faces = _flat_grid(nx=2, ny=2, width=0.4, height=0.4, z=0.0)
    inverted_v = verts.copy()
    # Swap X coordinates of every vertex -> mirrors the sheet, reversing all face normals!
    inverted_v[:, 0] = -inverted_v[:, 0]
    rep = audit_mesh(inverted_v, faces, reference_vertices=verts)
    assert rep["normal_reversed_triangles"] == len(faces)
    assert rep["degenerate_or_inverted"] == len(faces)
    assert rep["passed"] is False


def test_multibody_cli_directory_output_and_pil_silhouette_fallback(tmp_path, monkeypatch):
    """Multi-body CLI output parses resolved.obj + per-body OBJs; PIL fallback matches cv2."""
    body_v, body_f = _unit_box(center=(0.0, 0.0, 0.0), half_extent=0.2)
    clean_g_v, g_f = _flat_grid(nx=4, ny=4, width=0.5, height=0.5, z=0.205)
    bad_g_v = clean_g_v.copy()
    bad_g_v[12, 2] = 0.195

    script = tmp_path / "fake_u26_multi.py"
    target_json = json.dumps(clean_g_v.tolist())
    script.write_text(
        f"""import json, sys
from pathlib import Path
import numpy as np
from workbench.mesh_untangle import MeshData, load_obj_parts, write_obj

args = sys.argv[1:]
positionals = []
i = 0
while i < len(args):
    a = args[i]
    if a in ("--material", "--backend", "--physics", "--max-iters", "--response-depth",
             "--direction-iters", "--pcg-iters", "--max-contours"):
        i += 2
    elif a.startswith("--"):
        i += 1
    else:
        positionals.append(a)
        i += 1

inputs = [Path(p) for p in positionals[:-1]]
out_dir = Path(positionals[-1])
out_dir.mkdir(parents=True, exist_ok=True)
bodies = [load_obj_parts(p)[0] for p in inputs]
target = np.asarray({target_json}, dtype=np.float64)
repaired = [
    MeshData("000_garment", target, bodies[0].faces),
    MeshData("001_body", bodies[1].vertices, bodies[1].faces),
]
resolved = out_dir / "resolved.obj"
b0 = out_dir / "000_garment.obj"
b1 = out_dir / "001_body.obj"
write_obj(resolved, repaired)
write_obj(b0, [repaired[0]])
write_obj(b1, [repaired[1]])
summary = {{
    "inputs": [str(p) for p in inputs],
    "outputs": [str(resolved), str(b0), str(b1)],
    "converged": True,
    "stop_reason": "zero_intersections",
    "initial_ef_pairs": 4,
    "final_ef_pairs": 0,
    "iterations": 2,
    "solver_calls": 3,
    "elapsed_seconds": 0.01,
    "history": [],
}}
(out_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
sys.exit(0)
""",
        encoding="utf-8",
    )
    if os.name == "nt":
        wrapper = tmp_path / "untangling26_multi.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    else:
        wrapper = tmp_path / "untangling26_multi.sh"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)

    res = untangle_mesh(
        bad_g_v,
        g_f,
        obstacle_vertices=body_v,
        obstacle_faces=body_f,
        name="Garment.Poncho",
        obstacle_name="Body",
        binary=wrapper,
        max_disp_mm=15.0,
        min_silhouette_iou=0.98,
        min_bbox_volume_retention=0.0,
    )
    assert res["status"] == "verified"
    assert res["passed"] is True
    assert res["obstacle_max_disp_mm"] == pytest.approx(0.0, abs=1e-6)

    # Verify Pillow fallback when cv2 is unavailable matches cv2 silhouette IoU.
    cv2_stats = measure_silhouette_and_displacement(body_v, body_v * 0.95, body_f)
    monkeypatch.setitem(sys.modules, "cv2", None)
    pil_stats = measure_silhouette_and_displacement(body_v, body_v * 0.95, body_f)
    assert pil_stats["silhouette_iou_proxy"] == pytest.approx(
        cv2_stats["silhouette_iou_proxy"], abs=0.02
    )
    assert pil_stats["silhouette_iou_proxy"] < 0.94
