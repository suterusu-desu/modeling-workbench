# SPDX-License-Identifier: MIT
"""Exact CPU triangle-triangle intersection audit and Untangling26 repair adapter.

This module provides two cleanly separated capabilities:

1. **Exact Geometric Auditor (pure CPU, zero GPU):**
   - Spatial AABB BVH broad-phase + vectorized double-precision Moller (1997)
     triangle-triangle intersection narrow-phase (including exact 2D
     Sutherland-Hodgman coplanar overlap clipping).
   - Welds coincident vertex positions (e.g. UV/normal seams in glTF/GLB) when
     determining topological adjacency so seam neighbors are never miscounted
     as self-intersections, while true non-adjacent crossings and cross-mesh
     penetrations are counted exactly.
   - Detects degenerate (zero-area / duplicate-index / non-finite) and
     inverted-winding triangles (manifold half-edge orientation minority,
     negative signed-volume closed shells, and optional rest-to-deformed normal
     reversals).
   - Computes multi-view orthographic silhouette IoU (`silhouette_iou_proxy`),
     surface displacement stats (`max_disp_mm`, `mean_disp_mm`, `p95_disp_mm`,
     `mean_signed_normal_disp_mm`), bounding-volume retention, and surface-area
     retention to catch silhouette-shrinking smoothing regressions.

2. **Untangling26 Backend Adapter (`ChengzhuUwU/Untangling26`, `Apache-2.0`):**
   - Pinned upstream reference: `ChengzhuUwU/Untangling26` commit `c8a3cd61551d`
     (*Type-Free Global Intersection Analysis with Linear Displacement Fields*,
     ACM SIGGRAPH Asia 2026).
   - Auto-detects an installed `untangling26` CLI executable (`UNTANGLING26_BIN`,
     `PATH`, or `UNTANGLING26_ROOT`) or in-process `lcs_py` Python bindings.
   - When absent, returns an explicit structured `unavailable` result with exact
     build/install commands rather than silently falling back to Laplacian
     smoothing or shrink-clamping.
   - When invoked, runs independent exact CPU post-verification on the returned
     mesh and refuses the result if any self-intersection, cross-penetration,
     degenerate/inverted triangle, displacement budget violation, or silhouette
     shrinkage remains.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import subprocess
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .shape_rig import read_glb

UNTANGLING26_PROVENANCE: dict[str, str] = {
    "name": "Untangling26",
    "repository": "https://github.com/ChengzhuUwU/Untangling26",
    "commit": "c8a3cd61551d",
    "license": "Apache-2.0",
    "paper": (
        "Type-Free Global Intersection Analysis with Linear Displacement Fields "
        "(ACM SIGGRAPH Asia 2026)"
    ),
}

UNTANGLING26_INSTALL_INSTRUCTIONS: dict[str, Any] = {
    "pypi_wheel_cp313": [
        "uv tool install --python 3.13 untangling26",
        "untangling26 --version",
    ],
    "source_build_pinned": [
        "git clone https://github.com/ChengzhuUwU/Untangling26.git",
        "cd Untangling26",
        "git checkout c8a3cd61551d",
        "git submodule update --init --recursive",
        "uv venv --python 3.13",
        "uv pip install scikit-build-core pybind11 ninja numpy trimesh",
        (
            "cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "
            "-DLCS_BUILD_PYBINDINGS=ON -DLCS_BUILD_MAIN_APPLICATION=OFF "
            "-DLUISA_COMPUTE_ENABLE_CUDA=OFF -DLUISA_COMPUTE_ENABLE_METAL=OFF "
            "-DLUISA_COMPUTE_ENABLE_VULKAN=ON"
        ),
        "cmake --build build -j 4",
        "uv pip install -e . --no-build-isolation -C build-dir=build",
    ],
    "env_override": (
        "Set UNTANGLING26_BIN to the untangling26 executable (or UNTANGLING26_ROOT "
        "to a built checkout)."
    ),
    "hardware_note": (
        "Untangling26 uses LuisaCompute for GPU collision detection even with "
        "--physics cpu; run repair passes only when the GPU is free."
    ),
}

DEFAULT_EPS = 1e-9
DEFAULT_AREA_EPS = 1e-12
DEFAULT_WELD_TOL = 1e-7
DEFAULT_MAX_DISP_MM = 15.0
DEFAULT_MIN_SILHOUETTE_IOU = 0.98
DEFAULT_MIN_BBOX_VOLUME_RETENTION = 0.95
DEFAULT_WITNESS_LIMIT = 32

_GLTF_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_GLTF_TYPE_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass(frozen=True)
class MeshData:
    """Named triangle mesh in world coordinates."""

    name: str
    vertices: np.ndarray
    faces: np.ndarray


def _validate_mesh_arrays(
    vertices: Any,
    faces: Any,
    name: str = "mesh",
) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0:
        raise ValueError(f"{name}: expected nonempty (N, 3) vertices array")
    if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) == 0:
        raise ValueError(f"{name}: expected nonempty (M, 3) triangle faces array")
    if tris.dtype.kind not in "iu":
        raise ValueError(f"{name}: triangle indices must be integers")
    tris = np.ascontiguousarray(tris, dtype=np.int64)
    if tris.min() < 0 or tris.max() >= len(verts):
        raise ValueError(f"{name}: triangle vertex index out of bounds")
    return np.ascontiguousarray(verts, dtype=np.float64), tris


def weld_vertex_positions(
    vertices: np.ndarray,
    tol: float = DEFAULT_WELD_TOL,
) -> np.ndarray:
    """Map coincident vertex positions (e.g. UV/normal seams) to shared IDs."""
    verts = np.asarray(vertices, dtype=np.float64)
    if len(verts) == 0:
        return np.empty(0, dtype=np.int64)
    finite = np.isfinite(verts).all(axis=1)
    if tol <= 0.0:
        keys = verts.copy()
        if not finite.all():
            keys[~finite] = 0.0
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.astype(np.int64, copy=True)
    else:
        safe = np.where(finite[:, None], verts, 0.0)
        quant = np.rint(safe / tol).astype(np.int64)
        _, inv = np.unique(quant, axis=0, return_inverse=True)
        inv = inv.astype(np.int64, copy=True)
    if not finite.all():
        bad = np.flatnonzero(~finite)
        next_id = int(inv.max()) + 1 if len(inv) else 0
        inv[bad] = np.arange(next_id, next_id + len(bad), dtype=np.int64)
    return inv


def classify_triangles(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    reference_vertices: np.ndarray | None = None,
    area_eps: float = DEFAULT_AREA_EPS,
    eps: float = DEFAULT_EPS,
    weld_tol: float = DEFAULT_WELD_TOL,
) -> dict[str, Any]:
    """Detect degenerate, duplicate, and inverted-winding triangles."""
    verts, tris = _validate_mesh_arrays(vertices, faces)
    n_tris = len(tris)
    welded_vid = weld_vertex_positions(verts, tol=weld_tol)
    wfaces = welded_vid[tris]

    tv = verts[tris]
    finite_tri = np.isfinite(tv).all(axis=(1, 2))
    dup_index = (
        (tris[:, 0] == tris[:, 1])
        | (tris[:, 1] == tris[:, 2])
        | (tris[:, 2] == tris[:, 0])
        | (wfaces[:, 0] == wfaces[:, 1])
        | (wfaces[:, 1] == wfaces[:, 2])
        | (wfaces[:, 2] == wfaces[:, 0])
    )

    safe_tv = np.where(finite_tri[:, None, None], tv, 0.0)
    e0 = safe_tv[:, 1] - safe_tv[:, 0]
    e1 = safe_tv[:, 2] - safe_tv[:, 0]
    e2 = safe_tv[:, 2] - safe_tv[:, 1]
    cross = np.cross(e0, e1)
    double_area = np.linalg.norm(cross, axis=1)
    max_edge = np.maximum(
        np.maximum(np.linalg.norm(e0, axis=1), np.linalg.norm(e1, axis=1)),
        np.linalg.norm(e2, axis=1),
    )
    altitude = np.divide(
        double_area,
        np.maximum(max_edge, 1e-300),
    )
    zero_area = (double_area <= 2.0 * area_eps) | (altitude <= eps)
    degenerate_mask = (~finite_tri) | dup_index | zero_area
    valid_mask = ~degenerate_mask

    # Duplicate-face detection (same 3 welded vertices, any winding).
    valid_ids = np.flatnonzero(valid_mask)
    duplicate_face_pairs = 0
    if len(valid_ids) > 1:
        sorted_w = np.sort(wfaces[valid_ids], axis=1)
        _, counts = np.unique(sorted_w, axis=0, return_counts=True)
        duplicate_face_pairs = int(np.sum(counts[counts > 1] - 1))

    # Orientation / winding consistency over manifold edges in welded vertex space.
    inverted_mask = np.zeros(n_tris, dtype=bool)
    non_orientable_components = 0
    closed_components = 0
    negative_volume_closed_components = 0
    inconsistent_manifold_edges = 0
    open_boundary_edges = 0
    manifold_edges = 0
    non_manifold_edges = 0

    if len(valid_ids) > 0:
        wf = wfaces[valid_ids]
        # Directed edges (u, v) for all 3 edges of each valid triangle.
        u = np.concatenate((wf[:, 0], wf[:, 1], wf[:, 2]))
        v = np.concatenate((wf[:, 1], wf[:, 2], wf[:, 0]))
        tri_local = np.tile(np.arange(len(valid_ids), dtype=np.int64), 3)
        same_order = u < v
        lo = np.where(same_order, u, v)
        hi = np.where(same_order, v, u)
        direction = np.where(same_order, 1, -1).astype(np.int8)

        # Sort undirected edges using lexsort on (hi, lo).
        order = np.lexsort((hi, lo))
        lo_s = lo[order]
        hi_s = hi[order]
        tri_s = tri_local[order]
        dir_s = direction[order]

        # Run-length encode identical undirected edges.
        if len(lo_s) > 0:
            change = np.empty(len(lo_s), dtype=bool)
            change[0] = True
            change[1:] = (lo_s[1:] != lo_s[:-1]) | (hi_s[1:] != hi_s[:-1])
            starts = np.flatnonzero(change)
            ends = np.r_[starts[1:], len(lo_s)]
            run_lengths = ends - starts

            open_boundary_edges = int(np.count_nonzero(run_lengths == 1))

            # Manifold interior edges have degree == 2 between two distinct triangles.
            deg2 = starts[run_lengths == 2]
            t_a = tri_s[deg2]
            t_b = tri_s[deg2 + 1]
            distinct = t_a != t_b
            manifold_edges = int(np.count_nonzero(distinct))
            non_manifold_edges = int(np.count_nonzero(run_lengths > 2)) + int(
                np.count_nonzero(~distinct)
            )
            t_a = t_a[distinct]
            t_b = t_b[distinct]
            # Consistent orientation across shared edge => opposite directed edges.
            consistent = (dir_s[deg2[distinct]] * dir_s[deg2[distinct] + 1]) < 0
            inconsistent_manifold_edges = int(np.count_nonzero(~consistent))

            # Track boundary/non-manifold incident triangles so we know closed shells.
            non_manifold_or_boundary = np.zeros(len(valid_ids), dtype=bool)
            for idx_start, idx_end in zip(
                starts[run_lengths != 2], ends[run_lengths != 2], strict=True
            ):
                non_manifold_or_boundary[tri_s[idx_start:idx_end]] = True

            # Build adjacency list over manifold interior edges.
            adj: list[list[tuple[int, int]]] = [[] for _ in range(len(valid_ids))]
            for a_i, b_i, ok in zip(
                t_a.tolist(), t_b.tolist(), consistent.tolist(), strict=True
            ):
                rel = 1 if ok else -1
                adj[a_i].append((b_i, rel))
                adj[b_i].append((a_i, rel))

            signs = np.zeros(len(valid_ids), dtype=np.int8)
            for root in range(len(valid_ids)):
                if signs[root] != 0:
                    continue
                signs[root] = 1
                queue: deque[int] = deque([root])
                comp: list[int] = [root]
                conflict_nodes: set[int] = set()
                while queue:
                    cur = queue.popleft()
                    cur_sign = int(signs[cur])
                    for nxt, rel in adj[cur]:
                        expected = cur_sign * rel
                        if signs[nxt] == 0:
                            signs[nxt] = expected
                            queue.append(nxt)
                            comp.append(nxt)
                        elif int(signs[nxt]) != expected:
                            conflict_nodes.add(cur)
                            conflict_nodes.add(nxt)

                comp_arr = np.asarray(comp, dtype=np.int64)
                is_closed = bool(
                    len(comp_arr) >= 4
                    and not non_manifold_or_boundary[comp_arr].any()
                )
                if is_closed:
                    closed_components += 1
                if conflict_nodes:
                    non_orientable_components += 1
                    inverted_mask[valid_ids[list(conflict_nodes)]] = True
                else:
                    comp_signs = signs[comp_arr]
                    pos_mask = comp_signs > 0
                    neg_mask = comp_signs < 0
                    n_pos = int(np.count_nonzero(pos_mask))
                    n_neg = int(np.count_nonzero(neg_mask))
                    if is_closed:
                        c_verts = safe_tv[valid_ids[comp_arr]]
                        origin = c_verts[:, 0].mean(axis=0)
                        rel_v = c_verts - origin
                        tri_vol6 = np.einsum(
                            "ij,ij->i",
                            rel_v[:, 0],
                            np.cross(rel_v[:, 1], rel_v[:, 2]),
                        )
                        if n_pos > 0 and n_neg > 0:
                            # Align all faces with pos_mask to determine which partition is outward.
                            vol_pos = (
                                float(np.sum(np.where(pos_mask, tri_vol6, -tri_vol6)))
                                / 6.0
                            )
                            if vol_pos > area_eps:
                                inward_mask = neg_mask
                            elif vol_pos < -area_eps:
                                inward_mask = pos_mask
                            else:
                                inward_mask = neg_mask if n_neg <= n_pos else pos_mask
                            inverted_mask[valid_ids[comp_arr[inward_mask]]] = True
                            if int(np.count_nonzero(inward_mask)) > len(comp_arr) // 2:
                                negative_volume_closed_components += 1
                        else:
                            signed_vol = float(tri_vol6.sum()) / 6.0
                            if signed_vol < -area_eps:
                                negative_volume_closed_components += 1
                                inverted_mask[valid_ids[comp_arr]] = True
                    elif n_pos > 0 and n_neg > 0:
                        minority = neg_mask if n_neg <= n_pos else pos_mask
                        inverted_mask[valid_ids[comp_arr[minority]]] = True

    # Reference deformation normal-reversal check (when auditing post-repair).
    normal_reversed = 0
    if reference_vertices is not None:
        ref_v = np.asarray(reference_vertices, dtype=np.float64)
        if ref_v.shape == verts.shape and np.isfinite(ref_v).all():
            ref_tv = ref_v[tris]
            ref_cross = np.cross(
                ref_tv[:, 1] - ref_tv[:, 0], ref_tv[:, 2] - ref_tv[:, 0]
            )
            ref_len = np.linalg.norm(ref_cross, axis=1)
            both_valid = valid_mask & (ref_len > 2.0 * area_eps)
            if both_valid.any():
                n_cur = cross[both_valid] / double_area[both_valid, None]
                n_ref = ref_cross[both_valid] / ref_len[both_valid, None]
                flipped = np.einsum("ij,ij->i", n_cur, n_ref) < 0.0
                normal_reversed = int(np.count_nonzero(flipped))
                inverted_mask[np.flatnonzero(both_valid)[flipped]] = True

    combined_mask = degenerate_mask | inverted_mask
    return {
        "valid_mask": valid_mask,
        "welded_vid": welded_vid,
        "degenerate_triangles": int(np.count_nonzero(degenerate_mask)),
        "inverted_triangles": int(np.count_nonzero(inverted_mask)),
        "normal_reversed_triangles": normal_reversed,
        "degenerate_or_inverted": int(np.count_nonzero(combined_mask)),
        "duplicate_face_pairs": duplicate_face_pairs,
        "inconsistent_manifold_edges": inconsistent_manifold_edges,
        "non_orientable_components": non_orientable_components,
        "closed_components": closed_components,
        "negative_volume_closed_components": negative_volume_closed_components,
        "open_boundary_edges": open_boundary_edges,
        "manifold_edges": manifold_edges,
        "non_manifold_edges": non_manifold_edges,
    }


def _sutherland_hodgman_area_2d(tri_a: np.ndarray, tri_b: np.ndarray) -> float:
    """Exact 2D overlap area between two triangles via Sutherland-Hodgman clipping."""
    # Ensure clip polygon (tri_b) is counter-clockwise.
    cross_b = (tri_b[1, 0] - tri_b[0, 0]) * (tri_b[2, 1] - tri_b[0, 1]) - (
        tri_b[1, 1] - tri_b[0, 1]
    ) * (tri_b[2, 0] - tri_b[0, 0])
    clip = tri_b if cross_b >= 0.0 else tri_b[[0, 2, 1]]
    poly = [tri_a[0], tri_a[1], tri_a[2]]

    for i in range(3):
        if not poly:
            return 0.0
        a = clip[i]
        b = clip[(i + 1) % 3]
        ex = b[0] - a[0]
        ey = b[1] - a[1]
        out: list[np.ndarray] = []
        prev = poly[-1]
        d_prev = ex * (prev[1] - a[1]) - ey * (prev[0] - a[0])
        for cur in poly:
            d_cur = ex * (cur[1] - a[1]) - ey * (cur[0] - a[0])
            in_prev = d_prev >= 0.0
            in_cur = d_cur >= 0.0
            if in_prev != in_cur:
                denom = d_prev - d_cur
                if denom != 0.0:
                    t = d_prev / denom
                    out.append(prev + t * (cur - prev))
            if in_cur:
                out.append(cur)
            prev, d_prev = cur, d_cur
        poly = out

    if len(poly) < 3:
        return 0.0
    pts = np.asarray(poly, dtype=np.float64)
    nxt = np.roll(pts, -1, axis=0)
    return 0.5 * abs(float(np.sum(pts[:, 0] * nxt[:, 1] - pts[:, 1] * nxt[:, 0])))


def _plane_slice_interval(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    da: np.ndarray,
    db: np.ndarray,
    dc: np.ndarray,
    origin: np.ndarray,
    axis: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 1D interval [tmin, tmax] of triangle (a, b, c) ∩ plane along axis."""
    pa = np.einsum("ij,ij->i", a - origin, axis)
    pb = np.einsum("ij,ij->i", b - origin, axis)
    pc = np.einsum("ij,ij->i", c - origin, axis)
    n = len(pa)
    tmin = np.full(n, np.inf, dtype=np.float64)
    tmax = np.full(n, -np.inf, dtype=np.float64)

    for p, d in ((pa, da), (pb, db), (pc, dc)):
        on_plane = np.abs(d) <= eps
        if on_plane.any():
            tmin = np.where(on_plane, np.minimum(tmin, p), tmin)
            tmax = np.where(on_plane, np.maximum(tmax, p), tmax)

    for p0, p1, d0, d1 in (
        (pa, pb, da, db),
        (pb, pc, db, dc),
        (pc, pa, dc, da),
    ):
        crosses = ((d0 > eps) & (d1 < -eps)) | ((d0 < -eps) & (d1 > eps))
        if crosses.any():
            denom = np.where(crosses, d0 - d1, 1.0)
            s = np.where(crosses, d0 / denom, 0.0)
            t = p0 + s * (p1 - p0)
            tmin = np.where(crosses, np.minimum(tmin, t), tmin)
            tmax = np.where(crosses, np.maximum(tmax, t), tmax)

    return tmin, tmax


def tri_tri_intersect_batch(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    *,
    eps: float = DEFAULT_EPS,
    area_eps: float = DEFAULT_AREA_EPS,
    strict: bool = True,
) -> np.ndarray:
    """Vectorized exact Moller (1997) triangle-triangle intersection test (float64).

    Parameters
    ----------
    v0, v1, v2, u0, u1, u2:
        Arrays of shape `(K, 3)` representing `K` candidate triangle pairs.
    eps:
        Plane / interval distance tolerance in mesh units (default `1e-9`).
    area_eps:
        Minimum triangle / coplanar overlap area in squared mesh units.
    strict:
        When True (default), requires genuine piercing / interior penetration
        or positive-area coplanar overlap so clean boundary-only seam touches
        (such as a head/body neck loop) do not register as penetrations.
    """
    n_pairs = len(v0)
    result = np.zeros(n_pairs, dtype=bool)
    if n_pairs == 0:
        return result

    idx = np.arange(n_pairs, dtype=np.int64)

    # 1. Plane of triangle U and signed distances of V.
    n2 = np.cross(u1 - u0, u2 - u0)
    len2 = np.linalg.norm(n2, axis=1)
    keep = len2 > 2.0 * area_eps
    if not keep.any():
        return result
    idx = idx[keep]
    v0, v1, v2 = v0[keep], v1[keep], v2[keep]
    u0, u1, u2 = u0[keep], u1[keep], u2[keep]
    n2_u = n2[keep] / len2[keep, None]

    dv0 = np.einsum("ij,ij->i", v0 - u0, n2_u)
    dv1 = np.einsum("ij,ij->i", v1 - u0, n2_u)
    dv2 = np.einsum("ij,ij->i", v2 - u0, n2_u)

    sep_pos = (dv0 > eps) & (dv1 > eps) & (dv2 > eps)
    sep_neg = (dv0 < -eps) & (dv1 < -eps) & (dv2 < -eps)
    keep = ~(sep_pos | sep_neg)
    if not keep.any():
        return result
    idx = idx[keep]
    v0, v1, v2 = v0[keep], v1[keep], v2[keep]
    u0, u1, u2 = u0[keep], u1[keep], u2[keep]
    n2_u = n2_u[keep]
    dv0, dv1, dv2 = dv0[keep], dv1[keep], dv2[keep]

    # 2. Plane of triangle V and signed distances of U.
    n1 = np.cross(v1 - v0, v2 - v0)
    len1 = np.linalg.norm(n1, axis=1)
    keep = len1 > 2.0 * area_eps
    if not keep.any():
        return result
    idx = idx[keep]
    v0, v1, v2 = v0[keep], v1[keep], v2[keep]
    u0, u1, u2 = u0[keep], u1[keep], u2[keep]
    n1_u = n1[keep] / len1[keep, None]
    n2_u = n2_u[keep]
    dv0, dv1, dv2 = dv0[keep], dv1[keep], dv2[keep]

    du0 = np.einsum("ij,ij->i", u0 - v0, n1_u)
    du1 = np.einsum("ij,ij->i", u1 - v0, n1_u)
    du2 = np.einsum("ij,ij->i", u2 - v0, n1_u)

    sep_pos = (du0 > eps) & (du1 > eps) & (du2 > eps)
    sep_neg = (du0 < -eps) & (du1 < -eps) & (du2 < -eps)
    keep = ~(sep_pos | sep_neg)
    if not keep.any():
        return result
    idx = idx[keep]
    v0, v1, v2 = v0[keep], v1[keep], v2[keep]
    u0, u1, u2 = u0[keep], u1[keep], u2[keep]
    n1_u, n2_u = n1_u[keep], n2_u[keep]
    dv0, dv1, dv2 = dv0[keep], dv1[keep], dv2[keep]
    du0, du1, du2 = du0[keep], du1[keep], du2[keep]

    # 3. Split coplanar vs non-coplanar plane intersections.
    d_vec = np.cross(n1_u, n2_u)
    d_len = np.linalg.norm(d_vec, axis=1)

    coplanar = (
        (d_len <= 1e-7)
        & (np.abs(dv0) <= eps)
        & (np.abs(dv1) <= eps)
        & (np.abs(dv2) <= eps)
    )
    if coplanar.any():
        cop_ids = np.flatnonzero(coplanar)
        for k in cop_ids.tolist():
            drop = int(np.argmax(np.abs(n1_u[k])))
            axes = [a for a in (0, 1, 2) if a != drop]
            tri_a = np.array(
                [v0[k, axes], v1[k, axes], v2[k, axes]], dtype=np.float64
            )
            tri_b = np.array(
                [u0[k, axes], u1[k, axes], u2[k, axes]], dtype=np.float64
            )
            overlap_area = _sutherland_hodgman_area_2d(tri_a, tri_b)
            if overlap_area > area_eps:
                result[idx[k]] = True

    non_cop = d_len > 1e-7
    if not non_cop.any():
        return result

    nc_idx = idx[non_cop]
    v0, v1, v2 = v0[non_cop], v1[non_cop], v2[non_cop]
    u0, u1, u2 = u0[non_cop], u1[non_cop], u2[non_cop]
    dv0, dv1, dv2 = dv0[non_cop], dv1[non_cop], dv2[non_cop]
    du0, du1, du2 = du0[non_cop], du1[non_cop], du2[non_cop]
    d_u = d_vec[non_cop] / d_len[non_cop, None]

    if strict:
        dv_min = np.minimum(np.minimum(dv0, dv1), dv2)
        dv_max = np.maximum(np.maximum(dv0, dv1), dv2)
        du_min = np.minimum(np.minimum(du0, du1), du2)
        du_max = np.maximum(np.maximum(du0, du1), du2)
        straddles = ((dv_min < -eps) & (dv_max > eps)) | (
            (du_min < -eps) & (du_max > eps)
        )
        if not straddles.any():
            return result
        nc_idx = nc_idx[straddles]
        v0, v1, v2 = v0[straddles], v1[straddles], v2[straddles]
        u0, u1, u2 = u0[straddles], u1[straddles], u2[straddles]
        dv0, dv1, dv2 = dv0[straddles], dv1[straddles], dv2[straddles]
        du0, du1, du2 = du0[straddles], du1[straddles], du2[straddles]
        d_u = d_u[straddles]

    origin = v0
    t1_min, t1_max = _plane_slice_interval(
        v0, v1, v2, dv0, dv1, dv2, origin, d_u, eps
    )
    t2_min, t2_max = _plane_slice_interval(
        u0, u1, u2, du0, du1, du2, origin, d_u, eps
    )
    lo = np.maximum(t1_min, t2_min)
    hi = np.minimum(t1_max, t2_max)
    valid = np.isfinite(lo) & np.isfinite(hi)
    hit = valid & ((hi - lo > eps) if strict else (hi >= lo - eps))
    result[nc_idx[hit]] = True
    return result


class _AABBTree:
    """Flat-array binary AABB BVH with vectorized breadth-first dual traversal."""

    def __init__(
        self,
        tri_min: np.ndarray,
        tri_max: np.ndarray,
        tri_ids: np.ndarray,
        *,
        leaf_size: int = 16,
    ) -> None:
        self.tri_min = tri_min
        self.tri_max = tri_max
        self.leaf_size = max(1, int(leaf_size))
        n = len(tri_ids)
        if n == 0:
            self.order = np.empty(0, dtype=np.int64)
            self.bmin = np.empty((0, 3), dtype=np.float64)
            self.bmax = np.empty((0, 3), dtype=np.float64)
            self.left = np.empty(0, dtype=np.int32)
            self.right = np.empty(0, dtype=np.int32)
            self.start = np.empty(0, dtype=np.int32)
            self.end = np.empty(0, dtype=np.int32)
            self.is_leaf = np.empty(0, dtype=bool)
            return

        order = np.ascontiguousarray(tri_ids, dtype=np.int64).copy()
        centroids = 0.5 * (tri_min + tri_max)

        max_nodes = max(2 * n, 4)
        bmin = np.empty((max_nodes, 3), dtype=np.float64)
        bmax = np.empty((max_nodes, 3), dtype=np.float64)
        left = np.full(max_nodes, -1, dtype=np.int32)
        right = np.full(max_nodes, -1, dtype=np.int32)
        start_arr = np.empty(max_nodes, dtype=np.int32)
        end_arr = np.empty(max_nodes, dtype=np.int32)
        is_leaf = np.zeros(max_nodes, dtype=bool)

        def alloc(s: int, e: int) -> int:
            nonlocal count
            idx = count
            count += 1
            sl = order[s:e]
            bmin[idx] = tri_min[sl].min(axis=0)
            bmax[idx] = tri_max[sl].max(axis=0)
            start_arr[idx] = s
            end_arr[idx] = e
            return idx

        count = 0
        root = alloc(0, n)
        stack = [root]
        while stack:
            node = stack.pop()
            s = int(start_arr[node])
            e = int(end_arr[node])
            size = e - s
            if size <= self.leaf_size:
                is_leaf[node] = True
                continue
            sl = order[s:e]
            c = centroids[sl]
            spread = c.max(axis=0) - c.min(axis=0)
            axis = int(np.argmax(spread))
            if spread[axis] <= 0.0:
                is_leaf[node] = True
                continue
            mid = size // 2
            part = np.argpartition(c[:, axis], mid)
            order[s:e] = sl[part]
            l_id = alloc(s, s + mid)
            r_id = alloc(s + mid, e)
            left[node] = l_id
            right[node] = r_id
            stack.append(r_id)
            stack.append(l_id)

        self.order = order
        self.bmin = bmin[:count]
        self.bmax = bmax[:count]
        self.left = left[:count]
        self.right = right[:count]
        self.start = start_arr[:count]
        self.end = end_arr[:count]
        self.is_leaf = is_leaf[:count]

    def self_leaf_pairs(self, eps: float) -> tuple[np.ndarray, np.ndarray]:
        """Return overlapping leaf-index pairs `(la, lb)` with no duplicates."""
        if len(self.bmin) == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

        leaf_a: list[np.ndarray] = []
        leaf_b: list[np.ndarray] = []
        u = np.array([0], dtype=np.int32)
        v = np.array([0], dtype=np.int32)
        bmin, bmax = self.bmin, self.bmax
        left, right = self.left, self.right
        is_leaf = self.is_leaf
        sizes = self.end - self.start

        while len(u) > 0:
            lu = is_leaf[u]
            lv = is_leaf[v]
            both_leaf = lu & lv
            if both_leaf.any():
                leaf_a.append(u[both_leaf])
                leaf_b.append(v[both_leaf])

            rem = ~both_leaf
            if not rem.any():
                break
            u = u[rem]
            v = v[rem]
            lu = lu[rem]
            lv = lv[rem]

            next_u: list[np.ndarray] = []
            next_v: list[np.ndarray] = []

            same = u == v
            if same.any():
                s_nodes = u[same]
                sl = left[s_nodes]
                sr = right[s_nodes]
                next_u.extend([sl, sl, sr])
                next_v.extend([sl, sr, sr])

            diff = ~same
            if diff.any():
                du = u[diff]
                dv = v[diff]
                dlu = lu[diff]
                dlv = lv[diff]
                expand_u = (~dlu) & (dlv | (sizes[du] >= sizes[dv]))
                if expand_u.any():
                    eu = du[expand_u]
                    ev = dv[expand_u]
                    next_u.extend([left[eu], right[eu]])
                    next_v.extend([ev, ev])
                expand_v = ~expand_u
                if expand_v.any():
                    eu = du[expand_v]
                    ev = dv[expand_v]
                    next_u.extend([eu, eu])
                    next_v.extend([left[ev], right[ev]])

            if not next_u:
                break
            cand_u = np.concatenate(next_u)
            cand_v = np.concatenate(next_v)
            ov = np.all(
                (bmin[cand_u] <= bmax[cand_v] + eps)
                & (bmin[cand_v] <= bmax[cand_u] + eps),
                axis=1,
            )
            u = cand_u[ov]
            v = cand_v[ov]

        if not leaf_a:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        return np.concatenate(leaf_a), np.concatenate(leaf_b)


def _cross_leaf_pairs(
    tree_a: _AABBTree,
    tree_b: _AABBTree,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return overlapping leaf-index pairs `(la, lb)` between two AABB trees."""
    if len(tree_a.bmin) == 0 or len(tree_b.bmin) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    if not np.all(
        (tree_a.bmin[0] <= tree_b.bmax[0] + eps)
        & (tree_b.bmin[0] <= tree_a.bmax[0] + eps)
    ):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    leaf_a: list[np.ndarray] = []
    leaf_b: list[np.ndarray] = []
    u = np.array([0], dtype=np.int32)
    v = np.array([0], dtype=np.int32)
    sizes_a = tree_a.end - tree_a.start
    sizes_b = tree_b.end - tree_b.start

    while len(u) > 0:
        lu = tree_a.is_leaf[u]
        lv = tree_b.is_leaf[v]
        both_leaf = lu & lv
        if both_leaf.any():
            leaf_a.append(u[both_leaf])
            leaf_b.append(v[both_leaf])

        rem = ~both_leaf
        if not rem.any():
            break
        u = u[rem]
        v = v[rem]
        lu = lu[rem]
        lv = lv[rem]

        next_u: list[np.ndarray] = []
        next_v: list[np.ndarray] = []
        expand_u = (~lu) & (lv | (sizes_a[u] >= sizes_b[v]))
        if expand_u.any():
            eu = u[expand_u]
            ev = v[expand_u]
            next_u.extend([tree_a.left[eu], tree_a.right[eu]])
            next_v.extend([ev, ev])
        expand_v = ~expand_u
        if expand_v.any():
            eu = u[expand_v]
            ev = v[expand_v]
            next_u.extend([eu, eu])
            next_v.extend([tree_b.left[ev], tree_b.right[ev]])

        if not next_u:
            break
        cand_u = np.concatenate(next_u)
        cand_v = np.concatenate(next_v)
        ov = np.all(
            (tree_a.bmin[cand_u] <= tree_b.bmax[cand_v] + eps)
            & (tree_b.bmin[cand_v] <= tree_a.bmax[cand_u] + eps),
            axis=1,
        )
        u = cand_u[ov]
        v = cand_v[ov]

    if not leaf_a:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return np.concatenate(leaf_a), np.concatenate(leaf_b)


def _expand_self_candidates(
    tree: _AABBTree,
    la: np.ndarray,
    lb: np.ndarray,
    chunk_limit: int = 250_000,
):
    """Yield `(tri_i, tri_j)` index chunks from overlapping self-BVH leaves."""
    order = tree.order
    starts = tree.start
    ends = tree.end
    buf_i: list[np.ndarray] = []
    buf_j: list[np.ndarray] = []
    buffered = 0

    for a_node, b_node in zip(la.tolist(), lb.tolist(), strict=True):
        ia = order[starts[a_node] : ends[a_node]]
        if a_node == b_node:
            k = len(ia)
            if k < 2:
                continue
            r, c = np.triu_indices(k, k=1)
            pi = ia[r]
            pj = ia[c]
        else:
            ib = order[starts[b_node] : ends[b_node]]
            pi = np.repeat(ia, len(ib))
            pj = np.tile(ib, len(ia))
        buf_i.append(pi)
        buf_j.append(pj)
        buffered += len(pi)
        if buffered >= chunk_limit:
            yield np.concatenate(buf_i), np.concatenate(buf_j)
            buf_i.clear()
            buf_j.clear()
            buffered = 0

    if buffered > 0:
        yield np.concatenate(buf_i), np.concatenate(buf_j)


def _expand_cross_candidates(
    tree_a: _AABBTree,
    tree_b: _AABBTree,
    la: np.ndarray,
    lb: np.ndarray,
    chunk_limit: int = 250_000,
):
    """Yield `(tri_a, tri_b)` index chunks from overlapping cross-BVH leaves."""
    order_a, starts_a, ends_a = tree_a.order, tree_a.start, tree_a.end
    order_b, starts_b, ends_b = tree_b.order, tree_b.start, tree_b.end
    buf_a: list[np.ndarray] = []
    buf_b: list[np.ndarray] = []
    buffered = 0

    for a_node, b_node in zip(la.tolist(), lb.tolist(), strict=True):
        ia = order_a[starts_a[a_node] : ends_a[a_node]]
        ib = order_b[starts_b[b_node] : ends_b[b_node]]
        pa = np.repeat(ia, len(ib))
        pb = np.tile(ib, len(ia))
        buf_a.append(pa)
        buf_b.append(pb)
        buffered += len(pa)
        if buffered >= chunk_limit:
            yield np.concatenate(buf_a), np.concatenate(buf_b)
            buf_a.clear()
            buf_b.clear()
            buffered = 0

    if buffered > 0:
        yield np.concatenate(buf_a), np.concatenate(buf_b)


def find_self_intersections(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    eps: float = DEFAULT_EPS,
    area_eps: float = DEFAULT_AREA_EPS,
    weld_tol: float = DEFAULT_WELD_TOL,
    strict: bool = True,
    valid_mask: np.ndarray | None = None,
    welded_vid: np.ndarray | None = None,
    witness_limit: int = DEFAULT_WITNESS_LIMIT,
) -> dict[str, Any]:
    """Find exact non-adjacent triangle-triangle self-intersections in one mesh."""
    verts, tris = _validate_mesh_arrays(vertices, faces)
    if welded_vid is None:
        welded_vid = weld_vertex_positions(verts, tol=weld_tol)
    wfaces = welded_vid[tris]

    tv = verts[tris]
    if valid_mask is None:
        valid_mask = classify_triangles(
            verts, tris, area_eps=area_eps, eps=eps, weld_tol=weld_tol
        )["valid_mask"]

    valid_ids = np.flatnonzero(valid_mask)
    if len(valid_ids) < 2:
        return {
            "count": 0,
            "affected_triangles": 0,
            "candidate_pairs": 0,
            "witness_pairs": [],
        }

    safe_tv = np.where(valid_mask[:, None, None], tv, 0.0)
    tri_min = safe_tv.min(axis=1)
    tri_max = safe_tv.max(axis=1)
    tree = _AABBTree(tri_min, tri_max, valid_ids)
    la, lb = tree.self_leaf_pairs(eps)

    total_hits = 0
    total_candidates = 0
    affected = np.zeros(len(tris), dtype=bool)
    witnesses: list[list[int]] = []

    for pi, pj in _expand_self_candidates(tree, la, lb):
        ov = np.all(
            (tri_min[pi] <= tri_max[pj] + eps) & (tri_min[pj] <= tri_max[pi] + eps),
            axis=1,
        )
        if not ov.any():
            continue
        pi = pi[ov]
        pj = pj[ov]

        wa = wfaces[pi]
        wb = wfaces[pj]
        shared = (wa[:, :, None] == wb[:, None, :]).any(axis=(1, 2))
        non_adj = ~shared
        if not non_adj.any():
            continue
        pi = pi[non_adj]
        pj = pj[non_adj]
        total_candidates += len(pi)

        hits = tri_tri_intersect_batch(
            tv[pi, 0],
            tv[pi, 1],
            tv[pi, 2],
            tv[pj, 0],
            tv[pj, 1],
            tv[pj, 2],
            eps=eps,
            area_eps=area_eps,
            strict=strict,
        )
        if hits.any():
            hi = pi[hits]
            hj = pj[hits]
            total_hits += len(hi)
            affected[hi] = True
            affected[hj] = True
            if len(witnesses) < witness_limit:
                need = witness_limit - len(witnesses)
                lo_idx = np.minimum(hi[:need], hj[:need])
                hi_idx = np.maximum(hi[:need], hj[:need])
                witnesses.extend(
                    [int(a), int(b)]
                    for a, b in zip(lo_idx.tolist(), hi_idx.tolist(), strict=True)
                )

    return {
        "count": int(total_hits),
        "affected_triangles": int(np.count_nonzero(affected)),
        "candidate_pairs": int(total_candidates),
        "witness_pairs": witnesses,
    }


def find_cross_penetrations(
    vertices_a: np.ndarray,
    faces_a: np.ndarray,
    vertices_b: np.ndarray,
    faces_b: np.ndarray,
    *,
    eps: float = DEFAULT_EPS,
    area_eps: float = DEFAULT_AREA_EPS,
    strict: bool = True,
    valid_mask_a: np.ndarray | None = None,
    valid_mask_b: np.ndarray | None = None,
    witness_limit: int = DEFAULT_WITNESS_LIMIT,
) -> dict[str, Any]:
    """Find exact triangle-triangle cross-mesh penetrations between mesh A and B."""
    va, fa = _validate_mesh_arrays(vertices_a, faces_a, "mesh_a")
    vb, fb = _validate_mesh_arrays(vertices_b, faces_b, "mesh_b")
    tva = va[fa]
    tvb = vb[fb]

    if valid_mask_a is None:
        valid_mask_a = classify_triangles(va, fa, area_eps=area_eps, eps=eps)[
            "valid_mask"
        ]
    if valid_mask_b is None:
        valid_mask_b = classify_triangles(vb, fb, area_eps=area_eps, eps=eps)[
            "valid_mask"
        ]

    ids_a = np.flatnonzero(valid_mask_a)
    ids_b = np.flatnonzero(valid_mask_b)
    if len(ids_a) == 0 or len(ids_b) == 0:
        return {
            "count": 0,
            "affected_a_triangles": 0,
            "affected_b_triangles": 0,
            "candidate_pairs": 0,
            "witness_pairs": [],
        }

    safe_a = np.where(valid_mask_a[:, None, None], tva, 0.0)
    safe_b = np.where(valid_mask_b[:, None, None], tvb, 0.0)
    min_a, max_a = safe_a.min(axis=1), safe_a.max(axis=1)
    min_b, max_b = safe_b.min(axis=1), safe_b.max(axis=1)

    tree_a = _AABBTree(min_a, max_a, ids_a)
    tree_b = _AABBTree(min_b, max_b, ids_b)
    la, lb = _cross_leaf_pairs(tree_a, tree_b, eps)

    total_hits = 0
    total_candidates = 0
    affected_a = np.zeros(len(fa), dtype=bool)
    affected_b = np.zeros(len(fb), dtype=bool)
    witnesses: list[list[int]] = []

    for pa, pb in _expand_cross_candidates(tree_a, tree_b, la, lb):
        ov = np.all(
            (min_a[pa] <= max_b[pb] + eps) & (min_b[pb] <= max_a[pa] + eps),
            axis=1,
        )
        if not ov.any():
            continue
        pa = pa[ov]
        pb = pb[ov]
        total_candidates += len(pa)

        hits = tri_tri_intersect_batch(
            tva[pa, 0],
            tva[pa, 1],
            tva[pa, 2],
            tvb[pb, 0],
            tvb[pb, 1],
            tvb[pb, 2],
            eps=eps,
            area_eps=area_eps,
            strict=strict,
        )
        if hits.any():
            ha = pa[hits]
            hb = pb[hits]
            total_hits += len(ha)
            affected_a[ha] = True
            affected_b[hb] = True
            if len(witnesses) < witness_limit:
                need = witness_limit - len(witnesses)
                witnesses.extend(
                    [int(a), int(b)]
                    for a, b in zip(
                        ha[:need].tolist(), hb[:need].tolist(), strict=True
                    )
                )

    return {
        "count": int(total_hits),
        "affected_a_triangles": int(np.count_nonzero(affected_a)),
        "affected_b_triangles": int(np.count_nonzero(affected_b)),
        "candidate_pairs": int(total_candidates),
        "witness_pairs": witnesses,
    }


def _rasterize_silhouette_2d(
    pts_2d: np.ndarray,
    faces: np.ndarray,
    low: np.ndarray,
    span: float,
    res: int,
) -> np.ndarray:
    """Rasterize projected 2D triangles into a boolean `(res, res)` silhouette mask."""
    margin = 0.04 * span
    scale = (res - 1) / max(span + 2.0 * margin, 1e-12)
    px = (pts_2d[:, 0] - (low[0] - margin)) * scale
    py = (pts_2d[:, 1] - (low[1] - margin)) * scale
    coords = np.column_stack((px, py))

    try:
        import cv2

        mask = np.zeros((res, res), dtype=np.uint8)
        tris = np.rint(coords[faces]).astype(np.int32)
        for tri in tris:
            cv2.fillConvexPoly(mask, tri, 1)
        return mask > 0
    except ImportError:
        from PIL import Image, ImageDraw

        img = Image.new("1", (res, res), 0)
        draw = ImageDraw.Draw(img)
        tris = coords[faces]
        for tri in tris:
            draw.polygon(
                [
                    (float(tri[0, 0]), float(tri[0, 1])),
                    (float(tri[1, 0]), float(tri[1, 1])),
                    (float(tri[2, 0]), float(tri[2, 1])),
                ],
                fill=1,
            )
        return np.asarray(img, dtype=bool)


def measure_silhouette_and_displacement(
    before_vertices: np.ndarray,
    after_vertices: np.ndarray,
    faces: np.ndarray,
    *,
    units_to_mm: float = 1000.0,
    raster_res: int = 256,
) -> dict[str, Any]:
    """Measure multi-view silhouette IoU, displacement stats, and volume retention."""
    vb, tris = _validate_mesh_arrays(before_vertices, faces, "before")
    va, _ = _validate_mesh_arrays(after_vertices, tris, "after")
    if vb.shape != va.shape:
        raise ValueError("Silhouette comparison requires matching vertex counts")
    if not (np.isfinite(vb).all() and np.isfinite(va).all()):
        raise ValueError("Silhouette comparison requires finite vertex coordinates")

    disp = va - vb
    disp_mm = np.linalg.norm(disp, axis=1) * float(units_to_mm)

    # Compute area-weighted vertex normals on the reference mesh for signed shift.
    tvb = vb[tris]
    face_cross_b = np.cross(tvb[:, 1] - tvb[:, 0], tvb[:, 2] - tvb[:, 0])
    v_normals = np.zeros_like(vb)
    for col in range(3):
        np.add.at(v_normals, tris[:, col], face_cross_b)
    n_len = np.linalg.norm(v_normals, axis=1, keepdims=True)
    valid_n = n_len[:, 0] > 1e-12
    v_normals[valid_n] /= n_len[valid_n]
    signed_normal_mm = (
        np.einsum("ij,ij->i", disp[valid_n], v_normals[valid_n]) * float(units_to_mm)
        if valid_n.any()
        else np.zeros(1, dtype=np.float64)
    )

    # Surface area retention.
    tva = va[tris]
    area_before = float(0.5 * np.linalg.norm(face_cross_b, axis=1).sum())
    area_after = float(
        0.5
        * np.linalg.norm(
            np.cross(tva[:, 1] - tva[:, 0], tva[:, 2] - tva[:, 0]), axis=1
        ).sum()
    )
    surface_area_retention = (
        area_after / area_before if area_before > 1e-15 else 1.0
    )

    # Bounding-box volume retention (with positive fallback for planar sheets).
    ext_b = np.maximum(vb.max(axis=0) - vb.min(axis=0), 0.0)
    ext_a = np.maximum(va.max(axis=0) - va.min(axis=0), 0.0)
    nonzero_axes = ext_b > 1e-9
    if nonzero_axes.any():
        ratios = ext_a[nonzero_axes] / ext_b[nonzero_axes]
        bbox_volume_retention = float(np.prod(ratios))
    else:
        bbox_volume_retention = 1.0
    extent_ratios = [
        float(ext_a[i] / ext_b[i]) if ext_b[i] > 1e-9 else 1.0 for i in range(3)
    ]

    # Multi-view orthographic silhouette IoU across 5 canonical views:
    # Front/Back (XY), Left/Right (ZY), Top/Bottom (XZ), and +/-45 deg yaw.
    c45 = math.sqrt(0.5)
    views = {
        "front_xy": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "side_zy": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
        "top_xz": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        "diag_pos45": np.array([[c45, 0.0, c45], [0.0, 1.0, 0.0]]),
        "diag_neg45": np.array([[c45, 0.0, -c45], [0.0, 1.0, 0.0]]),
    }
    view_ious: dict[str, float] = {}
    view_coverages: dict[str, float] = {}
    canvas_pixels = float(raster_res * raster_res)
    for view_name, proj in views.items():
        pb = vb @ proj.T
        pa = va @ proj.T
        both = np.vstack((pb, pa))
        low = both.min(axis=0)
        high = both.max(axis=0)
        span = float(np.max(high - low))
        if span <= 1e-12:
            view_ious[view_name] = 1.0
            view_coverages[view_name] = 0.0
            continue
        mb = _rasterize_silhouette_2d(pb, tris, low, span, raster_res)
        ma = _rasterize_silhouette_2d(pa, tris, low, span, raster_res)
        union = int(np.count_nonzero(mb | ma))
        view_coverages[view_name] = union / canvas_pixels
        if union == 0:
            view_ious[view_name] = 1.0
        else:
            inter = int(np.count_nonzero(mb & ma))
            view_ious[view_name] = float(inter / union)

    max_cov = max(view_coverages.values(), default=0.0)
    if max_cov >= 0.10:
        active_views = [v for v, cov in view_coverages.items() if cov >= 0.025]
    else:
        active_views = list(view_ious)
    if not active_views:
        active_views = list(view_ious)
    active_ious = [view_ious[v] for v in active_views]
    return {
        "max_disp_mm": float(disp_mm.max()),
        "mean_disp_mm": float(disp_mm.mean()),
        "p95_disp_mm": float(np.quantile(disp_mm, 0.95)),
        "rms_disp_mm": float(np.sqrt(np.mean(disp_mm**2))),
        "mean_signed_normal_disp_mm": float(signed_normal_mm.mean()),
        "moved_vertices": int(np.count_nonzero(disp_mm > 1e-4)),
        "bbox_volume_retention": bbox_volume_retention,
        "bbox_extent_ratios": extent_ratios,
        "surface_area_retention": surface_area_retention,
        "silhouette_iou_proxy": float(min(active_ious)),
        "silhouette_iou_mean": float(np.mean(active_ious)),
        "silhouette_iou_views": view_ious,
        "active_silhouette_views": active_views,
        "raster_resolution": int(raster_res),
    }


def audit_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    obstacle_vertices: np.ndarray | None = None,
    obstacle_faces: np.ndarray | None = None,
    reference_vertices: np.ndarray | None = None,
    name: str = "mesh",
    obstacle_name: str = "obstacle",
    eps: float = DEFAULT_EPS,
    area_eps: float = DEFAULT_AREA_EPS,
    weld_tol: float = DEFAULT_WELD_TOL,
    strict: bool = True,
    units_to_mm: float = 1000.0,
    raster_res: int = 256,
    witness_limit: int = DEFAULT_WITNESS_LIMIT,
) -> dict[str, Any]:
    """Run exact CPU geometric intersection, winding, and silhouette audit."""
    t0 = time.perf_counter()
    verts, tris = _validate_mesh_arrays(vertices, faces, name)
    topo = classify_triangles(
        verts,
        tris,
        reference_vertices=reference_vertices,
        area_eps=area_eps,
        eps=eps,
        weld_tol=weld_tol,
    )
    self_res = find_self_intersections(
        verts,
        tris,
        eps=eps,
        area_eps=area_eps,
        weld_tol=weld_tol,
        strict=strict,
        valid_mask=topo["valid_mask"],
        welded_vid=topo["welded_vid"],
        witness_limit=witness_limit,
    )

    cross_res = {
        "count": 0,
        "affected_a_triangles": 0,
        "affected_b_triangles": 0,
        "candidate_pairs": 0,
        "witness_pairs": [],
    }
    obstacle_summary = None
    if obstacle_vertices is not None or obstacle_faces is not None:
        if obstacle_vertices is None or obstacle_faces is None:
            raise ValueError("Provide both obstacle_vertices and obstacle_faces")
        ov, of = _validate_mesh_arrays(
            obstacle_vertices, obstacle_faces, obstacle_name
        )
        obs_topo = classify_triangles(
            ov, of, area_eps=area_eps, eps=eps, weld_tol=weld_tol
        )
        cross_res = find_cross_penetrations(
            verts,
            tris,
            ov,
            of,
            eps=eps,
            area_eps=area_eps,
            strict=strict,
            valid_mask_a=topo["valid_mask"],
            valid_mask_b=obs_topo["valid_mask"],
            witness_limit=witness_limit,
        )
        obstacle_summary = {
            "name": obstacle_name,
            "vertices": len(ov),
            "triangles": len(of),
            "degenerate_or_inverted": obs_topo["degenerate_or_inverted"],
        }

    displacement = None
    if reference_vertices is not None:
        displacement = measure_silhouette_and_displacement(
            reference_vertices,
            verts,
            tris,
            units_to_mm=units_to_mm,
            raster_res=raster_res,
        )

    passed = (
        self_res["count"] == 0
        and cross_res["count"] == 0
        and topo["degenerate_or_inverted"] == 0
    )
    report: dict[str, Any] = {
        "name": name,
        "vertices": len(verts),
        "welded_vertices": len(np.unique(topo["welded_vid"])),
        "triangles": len(tris),
        "self_intersections": self_res["count"],
        "self_affected_triangles": self_res["affected_triangles"],
        "self_candidate_pairs": self_res["candidate_pairs"],
        "self_witness_pairs": self_res["witness_pairs"],
        "cross_penetrations": cross_res["count"],
        "cross_affected_mesh_triangles": cross_res["affected_a_triangles"],
        "cross_affected_obstacle_triangles": cross_res["affected_b_triangles"],
        "cross_candidate_pairs": cross_res["candidate_pairs"],
        "cross_witness_pairs": cross_res["witness_pairs"],
        "degenerate_triangles": topo["degenerate_triangles"],
        "inverted_triangles": topo["inverted_triangles"],
        "normal_reversed_triangles": topo["normal_reversed_triangles"],
        "degenerate_or_inverted": topo["degenerate_or_inverted"],
        "duplicate_face_pairs": topo["duplicate_face_pairs"],
        "inconsistent_manifold_edges": topo["inconsistent_manifold_edges"],
        "non_orientable_components": topo["non_orientable_components"],
        "closed_components": topo["closed_components"],
        "negative_volume_closed_components": topo[
            "negative_volume_closed_components"
        ],
        "open_boundary_edges": topo["open_boundary_edges"],
        "manifold_edges": topo["manifold_edges"],
        "non_manifold_edges": topo["non_manifold_edges"],
        "obstacle": obstacle_summary,
        "displacement": displacement,
        "silhouette_iou_proxy": (
            displacement["silhouette_iou_proxy"] if displacement is not None else 1.0
        ),
        "max_disp_mm": (
            displacement["max_disp_mm"] if displacement is not None else 0.0
        ),
        "mean_disp_mm": (
            displacement["mean_disp_mm"] if displacement is not None else 0.0
        ),
        "bbox_volume_retention": (
            displacement["bbox_volume_retention"] if displacement is not None else 1.0
        ),
        "passed": passed,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    return report


# ---------------------------------------------------------------------------
# Pure CPU GLB & OBJ I/O (zero trimesh or Blender requirement)
# ---------------------------------------------------------------------------


def _read_gltf_accessor(doc: dict[str, Any], blob: memoryview, acc_idx: int) -> np.ndarray:
    acc = doc["accessors"][acc_idx]
    dtype = np.dtype(_GLTF_COMP_DTYPE[acc["componentType"]]).newbyteorder("<")
    width = _GLTF_TYPE_WIDTH[acc["type"]]
    count = int(acc["count"])
    shape = (count,) if width == 1 else (count, width)
    if "bufferView" in acc:
        view = doc["bufferViews"][acc["bufferView"]]
        offset = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        row_bytes = width * dtype.itemsize
        stride = int(view.get("byteStride", row_bytes))
        strides = (stride,) if width == 1 else (stride, dtype.itemsize)
        base = np.array(
            np.ndarray(shape, dtype=dtype, buffer=blob, offset=offset, strides=strides),
            copy=True,
        )
    else:
        base = np.zeros(shape, dtype=dtype)
    sparse = acc.get("sparse")
    if sparse:
        scount = int(sparse["count"])
        idx_info = sparse["indices"]
        idx_view = doc["bufferViews"][idx_info["bufferView"]]
        idx_dtype = np.dtype(_GLTF_COMP_DTYPE[idx_info["componentType"]]).newbyteorder(
            "<"
        )
        idx_off = int(idx_view.get("byteOffset", 0)) + int(
            idx_info.get("byteOffset", 0)
        )
        idx_stride = int(idx_view.get("byteStride", idx_dtype.itemsize))
        indices = np.ndarray(
            (scount,),
            dtype=idx_dtype,
            buffer=blob,
            offset=idx_off,
            strides=(idx_stride,),
        )
        val_info = sparse["values"]
        val_view = doc["bufferViews"][val_info["bufferView"]]
        val_off = int(val_view.get("byteOffset", 0)) + int(
            val_info.get("byteOffset", 0)
        )
        row_bytes = width * dtype.itemsize
        val_stride = int(val_view.get("byteStride", row_bytes))
        val_shape = (scount,) if width == 1 else (scount, width)
        val_strides = (val_stride,) if width == 1 else (val_stride, dtype.itemsize)
        values = np.ndarray(
            val_shape,
            dtype=dtype,
            buffer=blob,
            offset=val_off,
            strides=val_strides,
        )
        base[indices] = values
    return base


def _gltf_node_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    mat = np.eye(4, dtype=np.float64)
    rot = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    scale = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    mat[:3, :3] = Rotation.from_quat(rot).as_matrix() * scale[None, :]
    mat[:3, 3] = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    return mat


def load_glb_parts(path: str | Path) -> list[MeshData]:
    """Load all triangle mesh nodes from a GLB in shared world coordinates."""
    doc, blob = read_glb(path)
    nodes = doc.get("nodes", [])
    meshes = doc.get("meshes", [])
    scenes = doc.get("scenes", [])

    # Compute world transforms by traversing the active scene graph.
    world_mats: dict[int, np.ndarray] = {}
    if scenes:
        roots = scenes[doc.get("scene", 0)].get("nodes", [])
        stack = [(int(r), np.eye(4, dtype=np.float64)) for r in roots]
        while stack:
            n_idx, parent_m = stack.pop()
            local = _gltf_node_matrix(nodes[n_idx])
            world = parent_m @ local
            world_mats[n_idx] = world
            for child in nodes[n_idx].get("children", []):
                stack.append((int(child), world))

    parts: list[MeshData] = []
    seen_names: dict[str, int] = {}
    for n_idx, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        mesh = meshes[int(node["mesh"])]
        base_name = str(node.get("name") or mesh.get("name") or f"mesh_{n_idx}")
        count = seen_names.get(base_name, 0)
        seen_names[base_name] = count + 1
        name = base_name if count == 0 else f"{base_name}_{count}"

        # Skinned meshes in glTF bind space ignore node transforms per spec 3.7.3.2.
        use_world = "skin" not in node
        world = world_mats.get(n_idx, np.eye(4, dtype=np.float64))
        flip_winding = bool(use_world and np.linalg.det(world[:3, :3]) < 0.0)

        v_chunks: list[np.ndarray] = []
        f_chunks: list[np.ndarray] = []
        v_offset = 0
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) != 4:
                continue
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos = _read_gltf_accessor(doc, blob, int(attrs["POSITION"])).astype(
                np.float64, copy=True
            )
            if use_world:
                pos = pos @ world[:3, :3].T + world[:3, 3]
            if "indices" in prim:
                idx = _read_gltf_accessor(doc, blob, int(prim["indices"])).astype(
                    np.int64
                )
            else:
                idx = np.arange(len(pos), dtype=np.int64)
            if len(idx) < 3 or len(idx) % 3 != 0:
                continue
            tris = idx.reshape(-1, 3)
            if flip_winding:
                tris = tris[:, [0, 2, 1]]
            v_chunks.append(pos)
            f_chunks.append(tris + v_offset)
            v_offset += len(pos)

        if v_chunks and f_chunks:
            parts.append(
                MeshData(
                    name=name,
                    vertices=np.ascontiguousarray(np.vstack(v_chunks), dtype=np.float64),
                    faces=np.ascontiguousarray(np.vstack(f_chunks), dtype=np.int64),
                )
            )
    if not parts:
        raise ValueError(f"{path}: no triangle meshes found in GLB")
    return parts


def load_obj_parts(path: str | Path) -> list[MeshData]:
    """Load triangle mesh object(s) from a Wavefront OBJ file."""
    path = Path(path)
    all_verts: list[list[float]] = []
    groups: list[tuple[str, list[list[int]]]] = []
    cur_name = path.stem
    cur_faces: list[list[int]] = []

    def flush() -> None:
        if cur_faces:
            groups.append((cur_name, list(cur_faces)))
            cur_faces.clear()

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(("o ", "g ")):
                flush()
                label = line[2:].strip()
                cur_name = label or path.stem
            elif line.startswith("v "):
                toks = line.split()
                if len(toks) >= 4:
                    all_verts.append([float(toks[1]), float(toks[2]), float(toks[3])])
            elif line.startswith("f "):
                toks = line.split()[1:]
                if len(toks) < 3:
                    continue
                n_v = len(all_verts)
                ring: list[int] = []
                for tok in toks:
                    v_str = tok.split("/")[0]
                    vi = int(v_str)
                    ring.append(vi - 1 if vi > 0 else n_v + vi)
                for k in range(1, len(ring) - 1):
                    cur_faces.append([ring[0], ring[k], ring[k + 1]])
    flush()

    if not all_verts or not groups:
        raise ValueError(f"{path}: no triangle geometry found in OBJ")
    verts_arr = np.asarray(all_verts, dtype=np.float64)
    parts: list[MeshData] = []
    for name, flist in groups:
        f_arr = np.asarray(flist, dtype=np.int64)
        used, inv = np.unique(f_arr, return_inverse=True)
        parts.append(
            MeshData(
                name=name,
                vertices=np.ascontiguousarray(verts_arr[used], dtype=np.float64),
                faces=np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int64),
            )
        )
    return parts


def write_obj(path: str | Path, parts: list[MeshData]) -> None:
    """Write one or more triangle meshes in full float64 precision (`%.17g`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# Exported by modeling-workbench mesh_untangle\n")
        offset = 1
        for part in parts:
            verts, tris = _validate_mesh_arrays(part.vertices, part.faces, part.name)
            handle.write(f"o {part.name}\n")
            np.savetxt(handle, verts, fmt="v %.17g %.17g %.17g")
            np.savetxt(handle, tris + offset, fmt="f %d %d %d")
            offset += len(verts)


def load_mesh_file(path: str | Path) -> list[MeshData]:
    """Load named triangle mesh parts from `.glb` or `.obj`."""
    p = Path(path).resolve(strict=True)
    suffix = p.suffix.lower()
    if suffix == ".glb":
        return load_glb_parts(p)
    if suffix == ".obj":
        return load_obj_parts(p)
    raise ValueError(f"Unsupported mesh format {suffix!r}; expected .glb or .obj")


def audit_scene_parts(
    parts: list[MeshData],
    *,
    pairs: list[tuple[str, str]] | None = None,
    eps: float = DEFAULT_EPS,
    area_eps: float = DEFAULT_AREA_EPS,
    weld_tol: float = DEFAULT_WELD_TOL,
    strict: bool = True,
    witness_limit: int = DEFAULT_WITNESS_LIMIT,
) -> dict[str, Any]:
    """Audit all parts for self-intersections/winding and all relevant pairs for crossings."""
    t0 = time.perf_counter()
    if not parts:
        raise ValueError("Expected at least one mesh part to audit")

    part_reports: dict[str, dict[str, Any]] = {}
    cached: dict[str, tuple[MeshData, np.ndarray, np.ndarray, np.ndarray]] = {}

    for part in parts:
        verts, tris = _validate_mesh_arrays(part.vertices, part.faces, part.name)
        topo = classify_triangles(
            verts, tris, area_eps=area_eps, eps=eps, weld_tol=weld_tol
        )
        self_res = find_self_intersections(
            verts,
            tris,
            eps=eps,
            area_eps=area_eps,
            weld_tol=weld_tol,
            strict=strict,
            valid_mask=topo["valid_mask"],
            welded_vid=topo["welded_vid"],
            witness_limit=witness_limit,
        )
        valid_v = verts[np.isfinite(verts).all(axis=1)]
        bmin = valid_v.min(axis=0) if len(valid_v) else np.zeros(3)
        bmax = valid_v.max(axis=0) if len(valid_v) else np.zeros(3)
        cached[part.name] = (
            MeshData(part.name, verts, tris),
            topo["valid_mask"],
            bmin,
            bmax,
        )
        part_reports[part.name] = {
            "vertices": len(verts),
            "welded_vertices": len(np.unique(topo["welded_vid"])),
            "triangles": len(tris),
            "self_intersections": self_res["count"],
            "self_affected_triangles": self_res["affected_triangles"],
            "self_candidate_pairs": self_res["candidate_pairs"],
            "self_witness_pairs": self_res["witness_pairs"],
            "degenerate_triangles": topo["degenerate_triangles"],
            "inverted_triangles": topo["inverted_triangles"],
            "degenerate_or_inverted": topo["degenerate_or_inverted"],
            "duplicate_face_pairs": topo["duplicate_face_pairs"],
            "inconsistent_manifold_edges": topo["inconsistent_manifold_edges"],
            "non_orientable_components": topo["non_orientable_components"],
            "closed_components": topo["closed_components"],
            "negative_volume_closed_components": topo[
                "negative_volume_closed_components"
            ],
            "open_boundary_edges": topo["open_boundary_edges"],
            "manifold_edges": topo["manifold_edges"],
            "non_manifold_edges": topo["non_manifold_edges"],
            "bounds_min": bmin.tolist(),
            "bounds_max": bmax.tolist(),
        }

    names = [p.name for p in parts]
    if pairs is None:
        check_pairs = [
            (names[i], names[j])
            for i in range(len(names))
            for j in range(i + 1, len(names))
        ]
    else:
        missing = [n for pair in pairs for n in pair if n not in cached]
        if missing:
            raise ValueError(f"Unknown part(s) in cross-pair list: {sorted(set(missing))}")
        check_pairs = list(pairs)

    cross_reports: dict[str, dict[str, Any]] = {}
    total_cross = 0
    for name_a, name_b in check_pairs:
        mesh_a, mask_a, min_a, max_a = cached[name_a]
        mesh_b, mask_b, min_b, max_b = cached[name_b]
        key = f"{name_a} <-> {name_b}"
        if not np.all((min_a <= max_b + eps) & (min_b <= max_a + eps)):
            cross_reports[key] = {
                "a": name_a,
                "b": name_b,
                "cross_penetrations": 0,
                "affected_a_triangles": 0,
                "affected_b_triangles": 0,
                "candidate_pairs": 0,
                "witness_pairs": [],
                "aabb_disjoint": True,
            }
            continue
        res = find_cross_penetrations(
            mesh_a.vertices,
            mesh_a.faces,
            mesh_b.vertices,
            mesh_b.faces,
            eps=eps,
            area_eps=area_eps,
            strict=strict,
            valid_mask_a=mask_a,
            valid_mask_b=mask_b,
            witness_limit=witness_limit,
        )
        total_cross += res["count"]
        cross_reports[key] = {
            "a": name_a,
            "b": name_b,
            "cross_penetrations": res["count"],
            "affected_a_triangles": res["affected_a_triangles"],
            "affected_b_triangles": res["affected_b_triangles"],
            "candidate_pairs": res["candidate_pairs"],
            "witness_pairs": res["witness_pairs"],
            "aabb_disjoint": False,
        }

    total_self = sum(r["self_intersections"] for r in part_reports.values())
    total_degen = sum(r["degenerate_triangles"] for r in part_reports.values())
    total_inv = sum(r["inverted_triangles"] for r in part_reports.values())
    total_degen_inv = sum(r["degenerate_or_inverted"] for r in part_reports.values())
    total_neg_closed = sum(
        r["negative_volume_closed_components"] for r in part_reports.values()
    )
    total_closed = sum(r["closed_components"] for r in part_reports.values())
    total_open_edges = sum(r["open_boundary_edges"] for r in part_reports.values())
    total_manifold_edges = sum(r["manifold_edges"] for r in part_reports.values())
    total_non_manifold_edges = sum(
        r["non_manifold_edges"] for r in part_reports.values()
    )
    total_dup_faces = sum(r["duplicate_face_pairs"] for r in part_reports.values())
    total_inconsistent_edges = sum(
        r["inconsistent_manifold_edges"] for r in part_reports.values()
    )
    total_non_orientable = sum(
        r["non_orientable_components"] for r in part_reports.values()
    )
    total_tris = sum(r["triangles"] for r in part_reports.values())
    return {
        "parts": part_reports,
        "cross_pairs": cross_reports,
        "summary": {
            "part_count": len(parts),
            "total_triangles": total_tris,
            "self_intersections": total_self,
            "cross_penetrations": total_cross,
            "degenerate_triangles": total_degen,
            "inverted_triangles": total_inv,
            "degenerate_or_inverted": total_degen_inv,
            "closed_components": total_closed,
            "negative_volume_closed_components": total_neg_closed,
            "open_boundary_edges": total_open_edges,
            "manifold_edges": total_manifold_edges,
            "non_manifold_edges": total_non_manifold_edges,
            "duplicate_face_pairs": total_dup_faces,
            "inconsistent_manifold_edges": total_inconsistent_edges,
            "non_orientable_components": total_non_orientable,
        },
        "passed": total_self == 0 and total_cross == 0 and total_degen_inv == 0,
        "elapsed_seconds": time.perf_counter() - t0,
    }


def audit_mesh_files(
    paths: list[str | Path],
    *,
    pairs: list[tuple[str, str]] | None = None,
    eps: float = DEFAULT_EPS,
    area_eps: float = DEFAULT_AREA_EPS,
    weld_tol: float = DEFAULT_WELD_TOL,
    strict: bool = True,
    witness_limit: int = DEFAULT_WITNESS_LIMIT,
) -> dict[str, Any]:
    """Load one or more `.glb`/`.obj` files in shared world space and run exact audit."""
    all_parts: list[MeshData] = []
    seen: dict[str, int] = {}
    multi = len(paths) > 1
    for src in paths:
        p = Path(src).resolve(strict=True)
        loaded = load_mesh_file(p)
        for part in loaded:
            label = f"{p.stem}:{part.name}" if multi else part.name
            n = seen.get(label, 0)
            seen[label] = n + 1
            unique_name = label if n == 0 else f"{label}_{n}"
            all_parts.append(MeshData(unique_name, part.vertices, part.faces))
    report = audit_scene_parts(
        all_parts,
        pairs=pairs,
        eps=eps,
        area_eps=area_eps,
        weld_tol=weld_tol,
        strict=strict,
        witness_limit=witness_limit,
    )
    report["sources"] = [str(Path(p).resolve()) for p in paths]
    return report


# ---------------------------------------------------------------------------
# Untangling26 (c8a3cd61551d, Apache-2.0) Backend Detection & Adapter
# ---------------------------------------------------------------------------


def detect_untangling26(
    *,
    binary: str | Path | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Detect installed Untangling26 CLI binary or Python `lcs_py` binding."""
    candidates: list[tuple[str, Path]] = []
    if binary is not None:
        candidates.append(("explicit_binary", Path(binary)))
    if env_bin := os.environ.get("UNTANGLING26_BIN"):
        candidates.append(("env_UNTANGLING26_BIN", Path(env_bin)))
    if on_path := shutil.which("untangling26"):
        candidates.append(("PATH", Path(on_path)))

    checkout_roots: list[Path] = []
    if root is not None:
        checkout_roots.append(Path(root))
    if env_root := os.environ.get("UNTANGLING26_ROOT"):
        checkout_roots.append(Path(env_root))
    for base in checkout_roots:
        for rel in (
            ".venv/Scripts/untangling26.exe",
            ".venv/Scripts/untangling26",
            ".venv/bin/untangling26",
            "build/bin/untangling26.exe",
            "build/bin/untangling26",
        ):
            candidates.append(("checkout_root", base / rel))

    for source, path in candidates:
        if path.is_file():
            return {
                "available": True,
                "mode": "cli",
                "source": source,
                "binary": str(path.resolve()),
                "provenance": dict(UNTANGLING26_PROVENANCE),
            }

    if importlib.util.find_spec("lcs_py") is not None:
        return {
            "available": True,
            "mode": "python",
            "source": "import_lcs_py",
            "binary": None,
            "provenance": dict(UNTANGLING26_PROVENANCE),
        }

    return {
        "available": False,
        "mode": None,
        "source": None,
        "binary": None,
        "provenance": dict(UNTANGLING26_PROVENANCE),
        "install_instructions": dict(UNTANGLING26_INSTALL_INSTRUCTIONS),
    }


def _invoke_untangling26_cli(
    binary: str,
    bodies: list[MeshData],
    *,
    material: str = "cloth",
    backend: str = "auto",
    physics: str = "cpu",
    gpu_untangling: bool = False,
    split_components: bool | None = None,
    max_iters: int = 200,
    response_depth: float = 1.0,
    direction_iters: int = 0,
    pcg_iters: int = 200,
    max_contours: int = 256,
    ccd: bool = True,
    timeout: int = 300,
) -> dict[str, Any]:
    """Invoke the real `untangling26` CLI (ChengzhuUwU/Untangling26@c8a3cd61551d)."""
    if material not in ("cloth", "rigid"):
        raise ValueError("material must be 'cloth' or 'rigid'")
    if backend not in ("auto", "cuda", "vk", "dx", "metal"):
        raise ValueError("backend must be one of auto, cuda, vk, dx, metal")
    if physics not in ("cpu", "gpu"):
        raise ValueError("physics must be 'cpu' or 'gpu'")

    with TemporaryDirectory(prefix="workbench-untangling26-") as tmp:
        root = Path(tmp)
        input_paths: list[Path] = []
        for i, body in enumerate(bodies):
            in_path = root / f"in_{i:03d}.obj"
            write_obj(in_path, [body])
            input_paths.append(in_path)
        out_dir = root / "out"
        cmd = [
            str(binary),
            *[str(p) for p in input_paths],
            str(out_dir),
            "--material",
            material,
            "--backend",
            backend,
            "--physics",
            physics,
            "--max-iters",
            str(int(max_iters)),
            "--response-depth",
            str(float(response_depth)),
            "--direction-iters",
            str(int(direction_iters)),
            "--pcg-iters",
            str(int(pcg_iters)),
            "--max-contours",
            str(int(max_contours)),
            "--ccd" if ccd else "--no-ccd",
            "--overwrite",
        ]
        if gpu_untangling:
            cmd.append("--gpu-untangling")
        if split_components is True:
            cmd.append("--split-components")
        elif split_components is False:
            cmd.append("--no-split-components")

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        # Upstream exit codes: 0 = zero intersections, 1 = budget reached, 2 = error.
        if proc.returncode not in (0, 1):
            return {
                "ok": False,
                "returncode": proc.returncode,
                "command": cmd,
                "stdout": proc.stdout[-4000:],
                "stderr": proc.stderr[-4000:],
                "error": f"untangling26 CLI exited with code {proc.returncode}",
            }

        summary_path = out_dir / "summary.json"
        if not summary_path.is_file():
            return {
                "ok": False,
                "returncode": proc.returncode,
                "command": cmd,
                "stdout": proc.stdout[-4000:],
                "stderr": proc.stderr[-4000:],
                "error": "untangling26 CLI did not write expected summary.json",
            }
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        outputs = [Path(p) for p in summary.get("outputs", [])]
        if len(bodies) == 1:
            resolved_path = outputs[0] if outputs else out_dir / "resolved.obj"
            repaired_parts = load_obj_parts(resolved_path)
            if len(repaired_parts) != 1:
                return {
                    "ok": False,
                    "returncode": proc.returncode,
                    "command": cmd,
                    "summary": summary,
                    "error": (
                        f"Expected 1 repaired body, loaded {len(repaired_parts)}"
                    ),
                }
            repaired_bodies = [
                MeshData(
                    bodies[0].name,
                    repaired_parts[0].vertices,
                    repaired_parts[0].faces,
                )
            ]
        else:
            # Directory output writes resolved.obj followed by one OBJ per body.
            per_body_paths = outputs[1:]
            if len(per_body_paths) != len(bodies):
                return {
                    "ok": False,
                    "returncode": proc.returncode,
                    "command": cmd,
                    "summary": summary,
                    "error": (
                        f"Expected {len(bodies)} per-body outputs, "
                        f"got {len(per_body_paths)}"
                    ),
                }
            repaired_bodies = []
            for body, mesh_path in zip(bodies, per_body_paths, strict=True):
                loaded = load_obj_parts(mesh_path)
                if len(loaded) != 1:
                    return {
                        "ok": False,
                        "returncode": proc.returncode,
                        "command": cmd,
                        "summary": summary,
                        "error": f"Per-body output {mesh_path.name} split unexpectedly",
                    }
                repaired_bodies.append(
                    MeshData(body.name, loaded[0].vertices, loaded[0].faces)
                )

        return {
            "ok": True,
            "returncode": proc.returncode,
            "command": cmd,
            "summary": summary,
            "bodies": repaired_bodies,
        }


def _invoke_untangling26_python(
    bodies: list[MeshData],
    *,
    lcs_module: Any | None = None,
    fixed_indices_per_body: list[np.ndarray | None] | None = None,
    material: str = "cloth",
    backend: str = "auto",
    physics: str = "cpu",
    gpu_untangling: bool = False,
    max_iters: int = 200,
    response_depth: float = 1.0,
    direction_iters: int = 0,
    pcg_iters: int = 200,
    max_contours: int = 256,
    ccd: bool = True,
) -> dict[str, Any]:
    """Invoke Untangling26's native `lcs_py.NewtonSolver` matching upstream `cli.py`."""
    if lcs_module is None:
        import lcs_py as lcs_module  # type: ignore[import-not-found]

    lower = np.min([b.vertices.min(axis=0) for b in bodies], axis=0)
    upper = np.max([b.vertices.max(axis=0) for b in bodies], axis=0)
    center = 0.5 * (lower + upper)
    scale = float(np.max(upper - lower))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("Scene must have a finite nonzero extent")

    chosen_backend = backend
    if chosen_backend == "auto":
        try:
            from untangling26.cli import select_backend  # type: ignore[import-not-found]

            chosen_backend = select_backend(lcs_module, "auto")
        except ImportError:
            chosen_backend = "vk"

    solver = lcs_module.NewtonSolver()
    t0 = time.perf_counter()
    try:
        solver.init_device(backend_name=chosen_backend)
        for i, body in enumerate(bodies):
            norm_v = np.ascontiguousarray(
                (body.vertices - center) / scale, dtype=np.float64
            )
            norm_f = np.ascontiguousarray(body.faces, dtype=np.int32)
            world = solver.create_world_data_from_array(body.name, norm_v, norm_f)
            world.set_auto_scaling(False)
            if material == "rigid":
                world.set_physics_material_rigid(thickness=1e-3, stiffness=1e4)
            else:
                world.set_physics_material_cloth()
            if fixed_indices_per_body and fixed_indices_per_body[i] is not None:
                fixed = np.ascontiguousarray(
                    fixed_indices_per_body[i], dtype=np.int32
                )
                if len(fixed) > 0:
                    world.add_fixed_point_by_indices(fixed)
            solver.register_world_data(world)

        solver.init_solver()
        config = solver.get_config()
        config.use_untangling = True
        config.use_untangling_PRP = True
        config.use_untangling_ICM = False
        config.use_untangling_GIA = False
        config.use_self_collision = True
        config.use_floor = False
        config.gravity.x = config.gravity.y = config.gravity.z = 0.0
        config.use_quasi_static_mode = True
        config.use_static_mode = False
        config.fix_scene = False
        config.nonlinear_iter_count = 1
        config.ignore_near_zero_dist_pairs = False
        config.contact_energy_type = 0
        config.use_ccd_linesearch = bool(ccd)
        config.use_energy_linesearch = False
        config.use_gpu_untangling = bool(gpu_untangling)
        config.PRP_solid_interior_adjacency = True
        config.PRP_direction_optimization_iterations = int(direction_iters)
        config.untangling_response_depth = float(response_depth)
        config.untangling_process_contours_count = int(max_contours)
        config.pcg_iter_count = int(pcg_iters)
        config.print_collision_info = False
        config.print_pcg_info = False

        step = (
            solver.physics_step_cpu
            if physics == "cpu"
            else solver.physics_step_gpu
        )
        history: list[dict[str, int]] = []
        converged = False
        snapshot_v: list[np.ndarray] = []
        snapshot_f: list[np.ndarray] = []
        for iteration in range(int(max_iters) + 1):
            verts_list, faces_list = solver.get_sim_result()
            snapshot_v = [np.array(v, dtype=np.float64, copy=True) for v in verts_list]
            snapshot_f = [np.array(f, dtype=np.int64, copy=True) for f in faces_list]
            step()
            data = solver.get_intersection_contour_data()
            ef = int(np.asarray(data["num_pairs"]).reshape(-1)[0])
            contours = int(np.asarray(data["num_contours"]).reshape(-1)[0])
            if ef < 0 or contours < 0:
                raise RuntimeError("Solver returned invalid intersection counts")
            history.append({"iteration": iteration, "ef_pairs": ef, "contours": contours})
            if ef == 0 and contours == 0:
                converged = True
                break
    finally:
        solver.cleanup_device()

    if len(snapshot_v) != len(bodies) or len(snapshot_f) != len(bodies):
        raise RuntimeError("Solver output body count does not match registered inputs")

    repaired = [
        MeshData(body.name, v * scale + center, f)
        for body, v, f in zip(bodies, snapshot_v, snapshot_f, strict=True)
    ]
    summary = {
        "converged": converged,
        "stop_reason": "zero_intersections" if converged else "iteration_budget",
        "initial_ef_pairs": history[0]["ef_pairs"],
        "final_ef_pairs": history[-1]["ef_pairs"],
        "iterations": history[-1]["iteration"],
        "solver_calls": len(history),
        "elapsed_seconds": time.perf_counter() - t0,
        "configuration": {
            "backend": chosen_backend,
            "material": material,
            "physics": physics,
            "gpu_untangling": gpu_untangling,
            "ccd": ccd,
            "max_iters": max_iters,
            "response_depth": response_depth,
            "direction_iters": direction_iters,
            "pcg_iters": pcg_iters,
            "max_contours": max_contours,
        },
        "normalization": {
            "center": center.tolist(),
            "scale": scale,
            "largest_extent": 1.0,
        },
        "history": history,
    }
    return {"ok": True, "summary": summary, "bodies": repaired}


def untangle_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    obstacle_vertices: np.ndarray | None = None,
    obstacle_faces: np.ndarray | None = None,
    name: str = "garment",
    obstacle_name: str = "body",
    binary: str | Path | None = None,
    root: str | Path | None = None,
    lcs_module: Any | None = None,
    material: str = "cloth",
    backend: str = "auto",
    physics: str = "cpu",
    gpu_untangling: bool = False,
    max_iters: int = 200,
    response_depth: float = 0.01,
    direction_iters: int = 0,
    pcg_iters: int = 200,
    max_contours: int = 256,
    ccd: bool = True,
    max_disp_mm: float = DEFAULT_MAX_DISP_MM,
    min_silhouette_iou: float = DEFAULT_MIN_SILHOUETTE_IOU,
    min_bbox_volume_retention: float = DEFAULT_MIN_BBOX_VOLUME_RETENTION,
    units_to_mm: float = 1000.0,
    raster_res: int = 256,
    eps: float = DEFAULT_EPS,
    area_eps: float = DEFAULT_AREA_EPS,
    weld_tol: float = DEFAULT_WELD_TOL,
    timeout: int = 300,
) -> dict[str, Any]:
    """Run Untangling26 with strict pre-audit and exact CPU post-verification.

    Never substitutes ad-hoc Laplacian smoothing when Untangling26 is missing.
    Refuses any solver output that leaves self-intersections, cross-mesh
    penetrations, degenerate/inverted triangles, excessive vertex displacement,
    or silhouette shrinkage.
    """
    verts, tris = _validate_mesh_arrays(vertices, faces, name)
    has_obstacle = obstacle_vertices is not None or obstacle_faces is not None
    if has_obstacle:
        if obstacle_vertices is None or obstacle_faces is None:
            raise ValueError("Provide both obstacle_vertices and obstacle_faces")
        obs_v, obs_f = _validate_mesh_arrays(
            obstacle_vertices, obstacle_faces, obstacle_name
        )
    else:
        obs_v, obs_f = None, None

    before = audit_mesh(
        verts,
        tris,
        obstacle_vertices=obs_v,
        obstacle_faces=obs_f,
        name=name,
        obstacle_name=obstacle_name,
        eps=eps,
        area_eps=area_eps,
        weld_tol=weld_tol,
        units_to_mm=units_to_mm,
        raster_res=raster_res,
    )
    if before["passed"]:
        return {
            "status": "already_clean",
            "passed": True,
            "provenance": dict(UNTANGLING26_PROVENANCE),
            "before": before,
            "after": before,
            "repaired_vertices": verts.copy(),
            "repaired_faces": tris.copy(),
            "rejection_reasons": [],
        }

    if lcs_module is not None:
        detection = {
            "available": True,
            "mode": "python",
            "source": "injected_lcs_module",
            "binary": None,
            "provenance": dict(UNTANGLING26_PROVENANCE),
        }
    else:
        detection = detect_untangling26(binary=binary, root=root)

    if not detection["available"]:
        return {
            "status": "unavailable",
            "passed": False,
            "provenance": dict(UNTANGLING26_PROVENANCE),
            "backend": detection,
            "before": before,
            "after": None,
            "repaired_vertices": None,
            "repaired_faces": None,
            "rejection_reasons": [
                (
                    "Untangling26 (c8a3cd61551d, Apache-2.0) is not installed locally; "
                    "refusing silent ad-hoc smoothing fallback."
                )
            ],
            "install_instructions": dict(UNTANGLING26_INSTALL_INSTRUCTIONS),
        }

    bodies = [MeshData(name, verts, tris)]
    fixed_per_body: list[np.ndarray | None] = [None]
    if obs_v is not None and obs_f is not None:
        bodies.append(MeshData(obstacle_name, obs_v, obs_f))
        fixed_per_body.append(np.arange(len(obs_v), dtype=np.int32))

    if detection["mode"] == "cli":
        solver_res = _invoke_untangling26_cli(
            detection["binary"],
            bodies,
            material=material,
            backend=backend,
            physics=physics,
            gpu_untangling=gpu_untangling,
            split_components=False,
            max_iters=max_iters,
            response_depth=response_depth,
            direction_iters=direction_iters,
            pcg_iters=pcg_iters,
            max_contours=max_contours,
            ccd=ccd,
            timeout=timeout,
        )
    else:
        try:
            solver_res = _invoke_untangling26_python(
                bodies,
                lcs_module=lcs_module,
                fixed_indices_per_body=fixed_per_body,
                material=material,
                backend=backend,
                physics=physics,
                gpu_untangling=gpu_untangling,
                max_iters=max_iters,
                response_depth=response_depth,
                direction_iters=direction_iters,
                pcg_iters=pcg_iters,
                max_contours=max_contours,
                ccd=ccd,
            )
        except Exception as exc:  # noqa: BLE001
            solver_res = {"ok": False, "error": str(exc)}

    if not solver_res.get("ok"):
        return {
            "status": "error",
            "passed": False,
            "provenance": dict(UNTANGLING26_PROVENANCE),
            "backend": detection,
            "solver": {k: v for k, v in solver_res.items() if k != "bodies"},
            "before": before,
            "after": None,
            "repaired_vertices": None,
            "repaired_faces": None,
            "rejection_reasons": [solver_res.get("error", "Untangling26 solver failed")],
        }

    repaired_main = solver_res["bodies"][0]
    if repaired_main.vertices.shape != verts.shape or not np.array_equal(
        repaired_main.faces, tris
    ):
        return {
            "status": "rejected",
            "passed": False,
            "provenance": dict(UNTANGLING26_PROVENANCE),
            "backend": detection,
            "solver": solver_res.get("summary"),
            "before": before,
            "after": None,
            "repaired_vertices": None,
            "repaired_faces": None,
            "rejection_reasons": [
                "Solver changed mesh topology or vertex count; refusing mismatched output."
            ],
        }
    if not np.isfinite(repaired_main.vertices).all():
        return {
            "status": "rejected",
            "passed": False,
            "provenance": dict(UNTANGLING26_PROVENANCE),
            "backend": detection,
            "solver": solver_res.get("summary"),
            "before": before,
            "after": None,
            "repaired_vertices": None,
            "repaired_faces": None,
            "rejection_reasons": ["Solver output contains non-finite coordinates."],
        }

    # Verify against the original fixed obstacle (never trust a moved obstacle!).
    obstacle_max_disp_mm = None
    if obs_v is not None and len(solver_res.get("bodies", [])) > 1:
        rep_obs = solver_res["bodies"][1]
        if rep_obs.vertices.shape == obs_v.shape and np.isfinite(rep_obs.vertices).all():
            obstacle_max_disp_mm = float(
                np.linalg.norm(rep_obs.vertices - obs_v, axis=1).max() * units_to_mm
            )

    after = audit_mesh(
        repaired_main.vertices,
        repaired_main.faces,
        obstacle_vertices=obs_v,
        obstacle_faces=obs_f,
        reference_vertices=verts,
        name=name,
        obstacle_name=obstacle_name,
        eps=eps,
        area_eps=area_eps,
        weld_tol=weld_tol,
        units_to_mm=units_to_mm,
        raster_res=raster_res,
    )

    reasons: list[str] = []
    if after["self_intersections"] > 0:
        reasons.append(
            f"Residual self-intersections after untangling: {after['self_intersections']}"
        )
    if after["cross_penetrations"] > 0:
        reasons.append(
            f"Residual cross-mesh penetrations after untangling: {after['cross_penetrations']}"
        )
    if after["degenerate_or_inverted"] > 0:
        reasons.append(
            "Degenerate or inverted triangles after untangling: "
            f"{after['degenerate_or_inverted']}"
        )
    if after["max_disp_mm"] > max_disp_mm:
        reasons.append(
            f"Max displacement {after['max_disp_mm']:.3f} mm exceeds budget "
            f"{max_disp_mm:.3f} mm"
        )
    if after["silhouette_iou_proxy"] < min_silhouette_iou:
        reasons.append(
            f"Silhouette IoU {after['silhouette_iou_proxy']:.4f} fell below "
            f"D90 minimum {min_silhouette_iou:.4f} (silhouette shrinkage detected)"
        )
    if after["bbox_volume_retention"] < min_bbox_volume_retention:
        reasons.append(
            f"Bounding-volume retention {after['bbox_volume_retention']:.4f} fell "
            f"below minimum {min_bbox_volume_retention:.4f}"
        )

    passed = len(reasons) == 0
    return {
        "status": "verified" if passed else "rejected",
        "passed": passed,
        "provenance": dict(UNTANGLING26_PROVENANCE),
        "backend": detection,
        "solver": solver_res.get("summary"),
        "obstacle_max_disp_mm": obstacle_max_disp_mm,
        "before": before,
        "after": after,
        "repaired_vertices": repaired_main.vertices if passed else None,
        "repaired_faces": repaired_main.faces if passed else None,
        "rejection_reasons": reasons,
    }


# ---------------------------------------------------------------------------
# CLI Integration
# ---------------------------------------------------------------------------


def add_cli(commands: Any) -> None:
    """Register `workbench mesh-untangle` subcommands."""
    p = commands.add_parser(
        "mesh-untangle",
        help="Exact CPU triangle-intersection audit and Untangling26 repair adapter",
    )
    sub = p.add_subparsers(dest="untangle_op", required=True)

    doc = sub.add_parser(
        "doctor", help="Detect local Untangling26 (c8a3cd61551d) installation"
    )
    doc.add_argument("--binary", type=Path, help="Explicit untangling26 executable")
    doc.add_argument("--root", type=Path, help="Local Untangling26 checkout root")

    aud = sub.add_parser(
        "audit",
        help="Exact CPU self-intersection, cross-penetration, and winding audit",
    )
    aud.add_argument(
        "meshes", nargs="+", type=Path, help="One or more .glb/.obj files in world space"
    )
    aud.add_argument("--eps", type=float, default=DEFAULT_EPS)
    aud.add_argument("--weld-tol", type=float, default=DEFAULT_WELD_TOL)
    aud.add_argument(
        "--report", type=Path, help="Optional JSON path to write the full report"
    )

    rep = sub.add_parser(
        "repair",
        help="Invoke Untangling26 with strict exact CPU post-verification",
    )
    rep.add_argument("mesh", type=Path, help="Target garment/hair .obj or .glb")
    rep.add_argument("output", type=Path, help="Verified output .obj path")
    rep.add_argument(
        "--obstacle",
        type=Path,
        help="Optional fixed body/head obstacle .obj or .glb in shared world space",
    )
    rep.add_argument("--binary", type=Path, help="Explicit untangling26 executable")
    rep.add_argument("--root", type=Path, help="Local Untangling26 checkout root")
    rep.add_argument("--material", choices=("cloth", "rigid"), default="cloth")
    rep.add_argument(
        "--backend", choices=("auto", "cuda", "vk", "dx", "metal"), default="auto"
    )
    rep.add_argument("--physics", choices=("cpu", "gpu"), default="cpu")
    rep.add_argument("--gpu-untangling", action="store_true")
    rep.add_argument("--max-iters", type=int, default=200)
    rep.add_argument("--response-depth", type=float, default=0.01)
    rep.add_argument("--max-disp-mm", type=float, default=DEFAULT_MAX_DISP_MM)
    rep.add_argument(
        "--min-silhouette-iou", type=float, default=DEFAULT_MIN_SILHOUETTE_IOU
    )
    rep.add_argument("--report", type=Path, help="Optional JSON report path")


def run_cli(args: Any) -> dict[str, Any]:
    """Execute `workbench mesh-untangle` commands."""
    if args.untangle_op == "doctor":
        return detect_untangling26(binary=args.binary, root=args.root)
    if args.untangle_op == "audit":
        report = audit_mesh_files(
            args.meshes, eps=args.eps, weld_tol=args.weld_tol
        )
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        return report
    if args.untangle_op == "repair":
        parts = load_mesh_file(args.mesh)
        if len(parts) != 1:
            raise ValueError(
                f"{args.mesh}: repair expects a single mesh part, found {len(parts)}"
            )
        obs_v = obs_f = None
        obs_name = "obstacle"
        if args.obstacle is not None:
            obs_parts = load_mesh_file(args.obstacle)
            obs_name = obs_parts[0].name if len(obs_parts) == 1 else args.obstacle.stem
            v_chunks = [p.vertices for p in obs_parts]
            f_chunks = []
            off = 0
            for p in obs_parts:
                f_chunks.append(p.faces + off)
                off += len(p.vertices)
            obs_v = np.vstack(v_chunks)
            obs_f = np.vstack(f_chunks)
        res = untangle_mesh(
            parts[0].vertices,
            parts[0].faces,
            obstacle_vertices=obs_v,
            obstacle_faces=obs_f,
            name=parts[0].name,
            obstacle_name=obs_name,
            binary=args.binary,
            root=args.root,
            material=args.material,
            backend=args.backend,
            physics=args.physics,
            gpu_untangling=args.gpu_untangling,
            max_iters=args.max_iters,
            response_depth=args.response_depth,
            max_disp_mm=args.max_disp_mm,
            min_silhouette_iou=args.min_silhouette_iou,
        )
        if res["passed"] and res["repaired_vertices"] is not None:
            write_obj(
                args.output,
                [MeshData(parts[0].name, res["repaired_vertices"], res["repaired_faces"])],
            )
        serializable = {
            k: v
            for k, v in res.items()
            if k not in ("repaired_vertices", "repaired_faces")
        }
        if res["passed"]:
            serializable["output"] = str(Path(args.output).resolve())
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                json.dumps(serializable, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        return serializable
    raise ValueError(f"Unknown mesh-untangle operation: {args.untangle_op!r}")
