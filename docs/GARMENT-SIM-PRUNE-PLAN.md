# D90 / D94 Gate 6 Garment Simulation Integration & Legacy Prune Plan

This document specifies the clean replacement boundary, CPU/GPU handoff, anti-faking acceptance criteria, and Prune-on-Promote schedule for integrating **`NeDO`** (*Neural Deformable Optimizer*, `zhojyu/nedo`, Apache-2.0, adopted under **D94**) as the **sole** cloth and soft-deformable technology for `modeling-workbench` and Bureau Phase 5+, superseding and retiring **`BS-Cloth`** (`9ae0eddbea82`) and **`Untangling26`** (`c8a3cd61551d`), and deleting the legacy ad-hoc smoothing, backtracking, and shrink-clamp workarounds once qualification passes.

---

## 1. Pinned Commercial-Safe Upstream Component (D94)

| Component | Repository & Pinned SHA | License | Role in `modeling-workbench` & Bureau | Compute / Build Model |
| --- | --- | --- | --- | --- |
| **NeDO (Sole Cloth & Deformable Optimizer)** | `zhojyu/nedo` @ `ef77a7c9738d` (*Neural Deformable Optimizer*, `checkpoints/2026-12-05.pt` `462 KB`, `width=96`, `depth=1`) | `Apache-2.0` | Unified implicit-Euler physics energy optimizer + Newton **Divide and Truncate (DAT)** collision handling for arbitrary unstructured triangle cloth, stitched multi-layer garments, and volumetric deformables — offline pose-sweep draping in `modeling-workbench` and native SM 6.10 `dx::linalg::Matrix` GPU runtime in Bureau Phase 5+ | Offline reference: Linux + CUDA 12.6 + Warp 1.18 + Triton (or clean-room PyTorch/native port using `nedo/nn/network.py` + `nedo/energy/` + DAT); Bureau runtime: native HLSL SM 6.10 compute shaders (`~225 KB` FP16 weights, zero Python/CUDA) |
| **Exact CPU Oracle & QA Gate** | `workbench/mesh_untangle.py` + `workbench/hero_qa.py` (in-repo) | `MIT` | Independent double-precision CPU BVH + Moller + Sutherland-Hodgman intersection, winding, topology, and silhouette verification | **Pure CPU** (NumPy + SciPy + Pillow/OpenCV); runs automatically on every `workbench export-hero` (`reports/mesh-qa.json`) and standalone via `workbench hero-qa` |

### Retired Competing Solvers (Per D94 — Do Not Stack)
- **`Simulation-Intelligence/BS-Cloth` (`9ae0eddbea82`, Apache-2.0):** Retired. Required structured tensor-product B-spline control grids and CPU SuiteSparse/MKL rather than arbitrary artist triangle meshes.
- **`ChengzhuUwU/Untangling26` (`c8a3cd61551d`, Apache-2.0):** Retired as a solver. Required a separate LuisaCompute GPU backend; superseded by NeDO's built-in Newton DAT collision + energy-based recovery. The existing `Untangling26` adapter code in `workbench/mesh_untangle.py` stays frozen/deprecated and is queued for deletion in the Gate-6 promotion commit once the `NeDO` handoff qualifies (the pure-CPU exact geometric auditor in `workbench/mesh_untangle.py` and `workbench/hero_qa.py` is **retained permanently**).

### Audited `zhojyu/nedo` Interface (`ef77a7c9738d`)
Inspected files: `LICENSE`, `README.md`, `config.yaml`, `environment.yml`, `nedo/nn/network.py`, `nedo/nn/fused.py`, `nedo/solver/solver.py`.
- **Network (`LearnedOptimizer`, `width=96`, `depth=1`):** 9 normalized per-vertex inputs (`soft_clip` of current gradient, previous gradient, previous displacement) → `Linear(9→96)→SiLU→Linear(96→96)` → 1 `MeanGraphBlock` (CSR 1-hop neighbor mean + `96→384→96` GELU MLP) → per-vertex `direction_head (96→96→3, tanh)` + global mean-pooled `scale_head (96→96→3)` updating adaptive `log_scale`.
- **Unstructured Mesh Native:** Accepts arbitrary triangle meshes, stitched multi-panel garments (`nedo/energy/stitch.py`), and volumetric tet meshes (`nedo/energy/tet.py`) directly — zero B-spline re-parameterization required.
- **Collision Handling (`nedo/collision/dat.py`, `body.py`):** Adapted from NVIDIA Newton's Divide and Truncate (DAT) against pinned/animated body colliders; handles multi-layer garment contact and recovers from severely penetrated or flattened states.
- **Runtime Budget Note (Phase 5+):** Research default uses `30` iterations at `dt = 1/300 s`; Phase 5+ runtime port profiles and tunes substep/iteration budget (e.g., `1–2` substeps × `8–15` iterations on async compute) for 60/120 Hz hero-cloth frame budgets.

---

## 2. Clean Replacement Boundary & Mesh Contract

```text
+-----------------------------------------------------------------------------+
| Stage 1: Unified Cloth / Multi-Layer Draping & Contact Resolution           |
|   NeDO @ ef77a7c9738d (Apache-2.0, checkpoints/2026-12-05.pt + DAT)         |
|   In : Arbitrary artist garment mesh (float64 V, int64 F, pinned vertices)  |
|        + FIXED/animated body/head obstacle mesh                             |
|   Out: Topology-identical draped/collision-free vertex positions V'         |
|        Attributes (UV, tangent, joints, weights, materials) re-bound on V'  |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| Stage 2: Mandatory Independent CPU Verification & Pre-Export Gate           |
|   workbench/mesh_untangle.py (CPU auditor) + workbench/hero_qa.py (ZERO GPU)|
|   Wired into: workbench export-hero [--strict-qa] & workbench hero-qa       |
|   In : Final assembled/dressed Y-up metre GLB before sandbox.pack/1 publish |
|   Out: reports/mesh-qa.json (workbench.mesh-qa/1) + reports/export.json     |
|        Refuses publication in --strict-qa mode before consumer admission    |
+-----------------------------------------------------------------------------+
```

### Exact Input / Output Mesh Contract
1. **Coordinate Frame & Units:** Right-handed glTF Y-up, metres, identity scene root, floor at `y = 0.0` (matching `workbench/hero_model.py` and `workbench/hero_arkit.py`). Any non-Y-up coordinate transform must be orthogonal (`det(R) = +1`, preserving triangle winding) and reversed cleanly on readback.
2. **Topology Preservation:** `NeDO` output may never alter vertex counts, face counts, triangle winding order, UV seams, or `JOINTS_0`/`WEIGHTS_0` bindings. `workbench/mesh_untangle.py` rejects any output whose `(V.shape, F)` differs from the input.
3. **Immovable Obstacles:** Body, head, eye, and cornea obstacle meshes are strictly read-only during garment draping. Independent CPU post-verification always tests the output garment against the **original unmoved obstacle**, rejecting any run that clears penetrations by moving the obstacle.
4. **No Silent Fallback:** When the `NeDO` runner/backend is unavailable locally, the adapter must return a structured `status: "unavailable"` JSON report and refuse to substitute Laplacian smoothing, shrink-clamping, or Blender `CLOTH` defaults.

---

## 3. D90 Anti-Faking Acceptance Criteria

No garment drape or dressed hero export qualifies for promotion unless **all** criteria below pass under independent pure-CPU verification:

| Category | Metric | Required Gate Threshold | Verified By |
| --- | --- | --- | --- |
| **Zero Penetrations** | Solid/garment self-intersections (`self_intersections`) | `== 0` (exact float64 Moller + 2D Sutherland-Hodgman, welded UV seams) | `workbench/mesh_untangle.py`, `workbench/hero_qa.py` |
| **Zero Penetrations** | Cross-mesh penetrations (`cross_penetrations`: body/garment/head/eye/cornea/hair) | `== 0` against original unmoved obstacles (including edge-chord piercing with all vertices outside) | `workbench/mesh_untangle.py`, `workbench/hero_qa.py` |
| **Zero Flipped / Degenerate Faces** | Flipped-winding closed shells (`flipped_winding_closed_shells`) | `== 0` (centered signed-volume check on every closed manifold component) | `workbench/mesh_untangle.py`, `workbench/hero_qa.py` |
| **Zero Flipped / Degenerate Faces** | Inverted / normal-reversed / degenerate triangles | `inverted_triangles == 0`, `normal_reversed_triangles == 0`, `degenerate_triangles == 0`, `non_manifold_edges == 0` | `workbench/mesh_untangle.py`, `workbench/hero_qa.py` |
| **Rest-Length & Area Preservation** | Edge rest-length strain (`|L - L_rest| / L_rest`) | `p95 <= 0.02` (2%), `max <= 0.05` (5%) for woven/coated shells; zero collapsed edges | Garment drape qualification check |
| **Rest-Length & Area Preservation** | Surface area retention (`surface_area_retention`) & bounding volume (`bbox_volume_retention`) | `surface_area_retention` in `[0.97, 1.03]`; `bbox_volume_retention >= 0.95` | `measure_silhouette_and_displacement` (`workbench/mesh_untangle.py`) |
| **Anti-Smoothing Silhouette Lock** | 5-view orthographic `silhouette_iou_proxy` | `>= 0.98` (front, side, top, +/-45 deg diagonals) | `measure_silhouette_and_displacement` (`workbench/mesh_untangle.py`) |
| **Anti-Smoothing Displacement Budget** | Vertex travel (`max_disp_mm`, `mean_signed_normal_disp_mm`) | Audited per drape/repair pass; no systematic inward normal shrink | `measure_silhouette_and_displacement` (`workbench/mesh_untangle.py`) |
| **Pre-Export Enforcement** | Hero export strict gate | `workbench export-hero CASE.json --strict-qa` publishes `reports/mesh-qa.json` (`passed: true`, hashed in `reports/file-hashes.json`) and rejects failing builds before `hero_inspect` / atomic publish | `workbench/export_bureau.py`, `workbench/hero_qa.py` |

*(Note on multi-layer artist hair cards: internal card-vs-card crossings inside `Hair` are reported transparently in `summary.raw_self_intersections` and `summary.hair_card_self_intersections` and exempted from `max_self_intersections` only when `allow_hair_card_self_intersections` is `true`; all `Hair` cross-penetrations against `Body`/`Head`/`Eye.*`/`Cornea.*`/`Garment.*`, as well as inverted/degenerate/non-manifold hair triangles, remain strictly gated.)*

---

## 4. D90 / D94 Gate 6 Legacy Prune Matrix (Prune-on-Promote)

The legacy ad-hoc smoothing, backtracking, jitter, Blender `CLOTH`, and retired `Untangling26` adapter paths below are **frozen for pruning** (no new callers or features may depend on them). Once **`NeDO`** clears D90 Gates 1–5 on paired pose-sweep verification, each superseded path is **deleted in the promotion commit** rather than stacked:

| # | File & Exact Lines | Symbol(s) | Legacy Workaround Behavior | Current Callers / Tests | Gate 6 Prune Action After `NeDO` Qualification |
| --- | --- | --- | --- | --- | --- |
| 1 | `workbench/skin_fairing.py:9-57` | `fair_chart_joins` | 18-pass alternating Taubin/Laplacian smoothing (`+0.65 / -0.32`) + `+/-0.0009 * scale` normal clamp | None (dead code) | **Delete entire file** immediately on promotion |
| 2 | `workbench/sheet_contact.py:36-82` | `resolve`, `resolve_triangles` | Greedy pairwise SAT shove over 40–100 Blender `BVHTree` rounds without silhouette guard | `tests/test_layered_fit.py:4` tests `separate` only | **Delete `resolve` and `resolve_triangles`** (retire module after migrating `test_layered_fit.py`) |
| 3 | `workbench/contact_fit.py:31-140, 204-255` | `fit_without_crossings`, `advance`, `retain_disjoint`, `clear_posterior_rows` | 9 mm voxel Gaussian displacement blur + per-vertex gain attenuation + `*0.75` row retraction | `tests/test_layered_fit.py:87`, `tests/test_subdivided_head.py:54`; `clear_sphere` used by `test_portrait_parity.py` | **Prune smoothing/retraction functions**; retain rigid optical seating (`clear_sphere`, `seat_optics`) |
| 4 | `workbench/layer_review.py:32-72` | `guarded_displacement` | 40-round `0.5x` vertex-displacement halving backtrack on Blender `BVHTree` overlaps | `workbench/metahuman/native_frame.py:64,128` | **Prune `guarded_displacement`** once `native_frame.seal_profile` migrates to `NeDO` |
| 5 | `workbench/metahuman/dna_bake.py:15-26, 54-114` | `fair`, `project`, `hood_relief` | Uniform graph-Laplacian `fair()` + `0.011 m` norm clamp / `+/-0.003 m` box clip | `scan_calibration.py`, `scan_clearance.py`, `test_canonical.py` | **Prune `fair()` and clamping loops**; retain rigid eye alignment `straight()` and `write_native()` |
| 6 | `workbench/metahuman/scan_clearance.py:87-141, 207-271, 428-520` | `separate`, `fit_lining`, `cover_lining` | Escalating radial pushes + lift clamps + `fair()` smoothing | `workbench/metahuman/scan_pipeline.py:66` | **Prune iterative push+`fair` loops**; retain anatomical topology helpers (`socket_chart`, `conform_socket`) |
| 7 | `workbench/metahuman/lash_cards.py:6-90` | `separate` | 4-round brute-force 19-point discrete `0.13 mm` XYZ grid jitter via Blender `BVHTree` | `workbench/metahuman/dna_bake.py:532` | **Delete entire file** — superseded by `NeDO` / rigid contact clearance |
| 8 | `workbench/garment.py:137-144` | `construct` (Blender `CLOTH` modifier) | Legacy Blender `CLOTH` + `COLLISION` with zero exact post-drape intersection or rest-length audit | `workbench/layer_trial.py:19` | **Replace** `CLOTH`/`COLLISION` modifier block with `NeDO` handoff + mandatory `workbench hero-qa --strict-qa` gate |
| 9 | `workbench/mesh_untangle.py` (Untangling26 adapter section only) | `Untangling26` CLI / `lcs_py` wrapper | Retired competing solver per **D94** | `workbench/cli.py`, `tests/test_mesh_untangle.py` | **Delete `Untangling26` adapter** once `NeDO` adapter lands; **retain** exact CPU BVH/Moller/Sutherland-Hodgman auditor permanently |

### Explicitly Retained Foundations
- `workbench/mesh_untangle.py` (CPU auditor): Exact CPU BVH + Moller + Sutherland-Hodgman intersection auditor and silhouette/displacement metrics.
- `workbench/hero_qa.py`: Automatic pre-export `workbench.mesh-qa/1` QA gate (`reports/mesh-qa.json`) wired into `workbench/export_bureau.py` and `workbench hero-qa`.
- `workbench/strand_clearance.py` & `workbench/hair_import/corridors.py`: Exact tapered-sphere 1D line-swept-sphere strand clearance.
- `workbench/fitting/triangle_contact.py` & `workbench/polygon_diagnostics.py`.

---

## 5. Qualification & Promotion Sequence

1. **Pre-GPU (Complete on CPU):**
   - Exact CPU auditor and automatic pre-export mesh QA sidecar (`reports/mesh-qa.json`, `--strict-qa`) landed (`192ec5f`, `d0f97de`).
   - D94 adopted `zhojyu/nedo` (`ef77a7c9738d`, Apache-2.0) and retired `BS-Cloth` + `Untangling26`.
2. **NeDO Qualification Window (Gates 1–5):**
   - Build clean `NeDO` Python/native adapter using `zhojyu/nedo` (`ef77a7c9738d`) + `checkpoints/2026-12-05.pt` (`462 KB`).
   - Run paired pose-sweep benchmarks across representative dressed garments (poncho/collar/sleeves); verify every D90 metric in Section 3 with `workbench hero-qa --strict-qa`.
3. **Gate 6 Prune-on-Promote Commit:**
   - Enable `strict_qa=True` by default on dressed hero export recipes.
   - Delete every legacy function/module in Section 4 (including the deprecated `Untangling26` adapter) in the same promotion PR, and confirm full `ruff`, `pytest`, and `uv build` parity.
4. **Bureau Runtime Port (Phase 5+):**
   - Export `checkpoints/2026-12-05.pt` (`~225 KB` FP16) into Bureau's SM 6.10 `dx::linalg::Matrix` compute runtime (`crates/renderer/src/neural/`), tune `dt` / iteration budget for 60/120 Hz hero cloth, and prune `crates/character/src/cloth_sim/` once paired D48/D90 Gates 1–5 pass.
