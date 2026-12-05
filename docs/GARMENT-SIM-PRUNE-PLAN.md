# D90 Gate 6 Garment Simulation Integration & Legacy Prune Plan

This document specifies the clean replacement boundary, CPU/GPU handoff, anti-faking acceptance criteria, and Prune-on-Promote schedule for integrating **`BS-Cloth`** (B-spline FEM + IPC garment draping) and **`Untangling26`** (global intersection untangling) into `modeling-workbench`, and deleting the legacy ad-hoc smoothing, backtracking, and shrink-clamp workarounds once qualification passes.

---

## 1. Pinned Commercial-Safe Upstream Components

Both upstream solvers are verified **`Apache-2.0`** and pinned to exact audited commits:

| Component | Repository & Pinned SHA | License | Role in `modeling-workbench` | Compute / Build Model |
| --- | --- | --- | --- | --- |
| **BS-Cloth** | `Simulation-Intelligence/BS-Cloth` @ `9ae0eddbea82` (*Efficient B-Spline Finite Elements for Cloth Simulation*, ACM TOG 45(4), SIGGRAPH 2026) | `Apache-2.0` | Parametric B-spline panel draping and pose-sweep cloth simulation with IPC contact barriers | **CPU C++20** (`premake5`, Eigen + SuiteSparse CHOLMOD / optional Intel MKL Pardiso + TBB); optional `Altrar` Vulkan preview disabled headless via `BSIPC_DISABLE_RENDERER` |
| **Untangling26** | `ChengzhuUwU/Untangling26` @ `c8a3cd61551d` (*Type-Free Global Intersection Analysis with Linear Displacement Fields*, SIGGRAPH Asia 2026) | `Apache-2.0` | Topology-preserving untangling of arbitrary unstructured garment/rigid meshes against fixed body/head obstacles | **GPU collision detection required** (`LuisaCompute` Vulkan/CUDA/DX/Metal backend even with `--physics cpu`); PyPI `untangling26` (cp313) or CMake/Ninja + `pybind11` source build |
| **Exact CPU Oracle & QA Gate** | `workbench/mesh_untangle.py` + `workbench/hero_qa.py` (in-repo) | `MIT` | Independent double-precision CPU BVH + Moller + Sutherland-Hodgman intersection, winding, topology, and silhouette verification | **Pure CPU** (NumPy + SciPy + Pillow/OpenCV); runs automatically on every `workbench export-hero` (`reports/mesh-qa.json`) and standalone via `workbench hero-qa` |

### Audited Upstream Interfaces

#### A. `Simulation-Intelligence/BS-Cloth` (`9ae0eddbea82`)
Inspected files: `LICENSE`, `README.md`, `yaml-config-doc.md`, `premake5.lua`, `B-Spline-IPC/config.yaml`, `B-Spline-IPC/src/EntryPoint.cpp`, `B-Spline-IPC/src/Solver/SolverConfig.h`, `B-Spline-IPC/src/Solver/Solver.cpp`, `B-Spline-IPC/src/Utility/Exporter/ObjExporter.cpp`.

- **Runtime invocation contract:** Reads `config.yaml` strictly from the process current working directory (`B-Spline-IPC/src/EntryPoint.cpp:834`, `yaml-config-doc.md`). All file stems resolve relative to CWD (`models/<stem>.yaml`, `models/<name>.obj`, `seam/<stem>.yaml`).
- **Deformable cloth input (`bs_surfaces` + `seams`):** Requires structured tensor-product B-spline control grids (`resolution.{x,y}`, `linear_resolution.{x,y}`, `rest_size.{x,y}`, optional irregular material-space `[u, v]` via `rest_node_file`, initial 3D control points via `start_node_file`, Dirichlet `fixed_nodes` / `moving_nodes`, and inter-patch `[u1, v1, u2, v2]` constraints via `seams`). Arbitrary unstructured artist triangle soups are **not** directly consumable as `bs_surfaces` without B-spline panel parameterization.
- **Collider input:** Static obstacle meshes (`fixed_trig_meshes`, `fixed_tet_meshes` loaded from `models/<name>.obj`) or a single moving obstacle frame sequence (`animated_meshes`: `directory`, `pattern` with `@` frame token, `length`, `diff`, `stiffness`, `transformations`).
- **Headless output contract:**
  - `write_ipc_mesh: true` directly writes the triangulated IPC contact surface at rest (`ipc_surf/start.obj`, `Solver.cpp:2868`) and every step (`ipc_surf/surf_<k>.obj`, `Solver.cpp:3041`) without needing a second binary.
  - Per-step state logs (`steps/start.yaml`, `steps/step_<k>.yaml`, `Solver.cpp:2875, 3036`) can also be tessellated to `objs/` using a `BSIPC_YAML2OBJ`-compiled utility (`EntryPoint.cpp:748-831`, `ObjExporter.cpp`).
- **Integration caveats verified in source:**
  - `BSIPC_DISABLE_RENDERER` (`EntryPoint.cpp:727`) must be defined on Windows headless builds to suppress the `Altrar` Vulkan window (already disabled by default on Linux in `premake5.lua`).
  - `Eigen::setNbThreads(24)` on Windows (`EntryPoint.cpp:743`) / `32` on Linux (`EntryPoint.cpp:745`) is hardcoded; headless wrappers must account for host CPU core limits (or patch thread count via env/CLI in a local pinned build).
  - Building without Intel oneAPI MKL uses `premake5 --no-mkl` (Eigen native fallback, lower throughput); high-resolution sweeps link MKL Pardiso + SuiteSparse CHOLMOD + TBB.

#### B. `ChengzhuUwU/Untangling26` (`c8a3cd61551d`)
Already adapted and unit-tested in `workbench/mesh_untangle.py`:

- **CLI (`untangling26`):** `untangling26 INPUT [INPUT ...] OUTPUT --material {cloth,rigid} --backend {auto,cuda,vk,dx,metal} --physics {cpu,gpu} --max-iters N --response-depth D --ccd --overwrite` writes `resolved.obj`, per-body `NNN_<name>.obj`, and `summary.json` (exit `0` = zero EF pairs, `1` = iteration budget reached, `2` = error).
- **Python binding (`lcs_py.NewtonSolver`):** Supports exact obstacle pinning via `WorldData.add_fixed_point_by_indices(indices_i32)` and disabling auto-scaling via `set_auto_scaling(False)`, preventing solver cheats that displace the body instead of untangling the garment.
- **Known upstream constraints:** Drops materials, UVs, tangents, and skin weights; requires a LuisaCompute GPU backend for collision detection; does not guarantee silhouette preservation. All attribute transfer and exact CPU geometric verification therefore remain owned by `modeling-workbench`.

---

## 2. Clean Replacement Boundary & Mesh Contract

```text
+-----------------------------------------------------------------------------+
| Stage 1: Parametric Panel Draping (Optional, Panel-Authored Garments)       |
|   BS-Cloth @ 9ae0eddbea82 (CPU C++20, BSIPC_DISABLE_RENDERER)               |
|   In : B-spline panel config (bs_surfaces, seams) + fixed/animated body OBJ |
|   Out: Draped contact triangle mesh (ipc_surf/surf_<k>.obj) + step YAML     |
+--------------------------------------+--------------------------------------+
                                       | (or artist-authored / retopo garment GLB)
                                       v
+-----------------------------------------------------------------------------+
| Stage 2: Global Contact Untangling (Unstructured Garment / Rigid Shells)    |
|   Untangling26 @ c8a3cd61551d via workbench/mesh_untangle.py (GPU-gated)    |
|   In : Target garment/rigid mesh (float64 V, int64 F) + FIXED obstacle mesh |
|        (WorldData.add_fixed_point_by_indices on all obstacle vertices)      |
|   Out: Topology-identical untangled vertex positions V' (exact same F & N)  |
|        Attributes (UV, tangent, joints, weights, materials) re-bound on V'  |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| Stage 3: Mandatory Independent CPU Verification & Pre-Export Gate           |
|   workbench/mesh_untangle.py + workbench/hero_qa.py (Pure CPU, ZERO GPU)    |
|   Wired into: workbench export-hero [--strict-qa] & workbench hero-qa       |
|   In : Final assembled/dressed Y-up metre GLB before sandbox.pack/1 publish |
|   Out: reports/mesh-qa.json (workbench.mesh-qa/1) + reports/export.json     |
|        Refuses publication in --strict-qa mode before consumer admission    |
+-----------------------------------------------------------------------------+
```

### Exact Input / Output Mesh Contract
1. **Coordinate Frame & Units:** Right-handed glTF Y-up, metres, identity scene root, floor at `y = 0.0` (matching `workbench/hero_model.py` and `workbench/hero_arkit.py`). Any Z-up solver stage (`BS-Cloth` ground plane uses `z` per `yaml-config-doc.md`) must apply an explicit orthogonal basis transform `R` (`det(R) = +1`, preserving triangle winding) at the adapter boundary and undo `R^T` on readback.
2. **Topology Preservation:** Neither `BS-Cloth` post-projection nor `Untangling26` repair may silently alter vertex counts, face counts, triangle winding order, UV seams, or `JOINTS_0`/`WEIGHTS_0` bindings. `workbench/mesh_untangle.py:2341-2357` rejects any solver output whose `(V.shape, F)` differs from the input.
3. **Immovable Obstacles:** Body, head, eye, and cornea obstacle meshes are strictly read-only during garment draping and untangling. Independent CPU post-verification always tests the repaired garment against the **original unmoved obstacle** (`workbench/mesh_untangle.py:2372-2394`), rejecting any solver run that attempts to clear penetrations by moving the obstacle.
4. **CPU / GPU Handoff Rules:**
   - **Pure CPU stages** (always safe concurrently with other GPU jobs): `workbench hero-qa`, `workbench mesh-untangle audit`, `workbench export-hero`, `BS-Cloth` headless simulation (`BSIPC_DISABLE_RENDERER`, CPU thread cap configured).
   - **GPU-gated stage** (run only when the workstation GPU is uncontested): `Untangling26` repair (`workbench mesh-untangle repair`), which initializes a LuisaCompute Vulkan/CUDA device for intersection contour detection.
   - **No silent fallback:** When `Untangling26` (or a future `BS-Cloth` binary) is not installed locally, the adapter returns a structured `status: "unavailable"` JSON report with exact pinned install instructions and refuses to substitute Laplacian smoothing, shrink-clamping, or Blender `CLOTH` defaults (`workbench/mesh_untangle.py:2264-2281`).

---

## 3. D90 Anti-Faking Acceptance Criteria

No garment drape, untangle repair, or dressed hero export qualifies for promotion unless **all** criteria below pass under independent pure-CPU verification:

| Category | Metric | Required Gate Threshold | Verified By |
| --- | --- | --- | --- |
| **Zero Penetrations** | Solid/garment self-intersections (`self_intersections`) | `== 0` (exact float64 Moller + 2D Sutherland-Hodgman, welded UV seams) | `workbench/mesh_untangle.py`, `workbench/hero_qa.py` |
| **Zero Penetrations** | Cross-mesh penetrations (`cross_penetrations`: body/garment/head/eye/cornea/hair) | `== 0` against original unmoved obstacles (including edge-chord piercing with all vertices outside) | `workbench/mesh_untangle.py`, `workbench/hero_qa.py` |
| **Zero Flipped / Degenerate Faces** | Flipped-winding closed shells (`flipped_winding_closed_shells`) | `== 0` (centered signed-volume check on every closed manifold component) | `workbench/mesh_untangle.py`, `workbench/hero_qa.py` |
| **Zero Flipped / Degenerate Faces** | Inverted / normal-reversed / degenerate triangles | `inverted_triangles == 0`, `normal_reversed_triangles == 0`, `degenerate_triangles == 0`, `non_manifold_edges == 0` | `workbench/mesh_untangle.py`, `workbench/hero_qa.py` |
| **Rest-Length & Area Preservation** | Edge rest-length strain (`|L - L_rest| / L_rest`) | `p95 <= 0.02` (2%), `max <= 0.05` (5%) for woven/coated shells; zero collapsed edges | Garment drape / untangle qualification check |
| **Rest-Length & Area Preservation** | Surface area retention (`surface_area_retention`) & bounding volume (`bbox_volume_retention`) | `surface_area_retention` in `[0.97, 1.03]`; `bbox_volume_retention >= 0.95` | `measure_silhouette_and_displacement` (`workbench/mesh_untangle.py`) |
| **Anti-Smoothing Silhouette Lock** | 5-view orthographic `silhouette_iou_proxy` | `>= 0.98` (front, side, top, +/-45 deg diagonals) | `measure_silhouette_and_displacement` (`workbench/mesh_untangle.py`) |
| **Anti-Smoothing Displacement Budget** | Vertex travel (`max_disp_mm`, `mean_signed_normal_disp_mm`) | `max_disp_mm <= 15.0` mm (repair pass); no systematic inward normal shrink (`mean_signed_normal_disp_mm` audited) | `measure_silhouette_and_displacement` (`workbench/mesh_untangle.py`) |
| **Pre-Export Enforcement** | Hero export strict gate | `workbench export-hero CASE.json --strict-qa` publishes `reports/mesh-qa.json` (`passed: true`, hashed in `reports/file-hashes.json`) and rejects failing builds before `hero_inspect` / atomic publish | `workbench/export_bureau.py`, `workbench/hero_qa.py` |

*(Note on multi-layer artist hair cards: internal card-vs-card crossings inside `Hair` are reported transparently in `summary.raw_self_intersections` and `summary.hair_card_self_intersections` and exempted from `max_self_intersections` only when `allow_hair_card_self_intersections` is `true`; all `Hair` cross-penetrations against `Body`/`Head`/`Eye.*`/`Cornea.*`/`Garment.*`, as well as inverted/degenerate/non-manifold hair triangles, remain strictly gated.)*

---

## 4. D90 Gate 6 Legacy Prune Matrix (Prune-on-Promote)

The eight ad-hoc smoothing, backtracking, jitter, and legacy cloth workarounds below are **frozen for pruning** (no new callers or features may depend on them). Per D90 Gate 6, **none are deleted prematurely before GPU qualification passes**; once `Untangling26` and `BS-Cloth` clear D90 Gates 1–5 on paired pose-sweep verification, each superseded path is **deleted in the promotion commit** rather than stacked:

| # | File & Exact Lines | Symbol(s) | Legacy Workaround Behavior | Current Callers / Tests | Gate 6 Prune Action After GPU Qualification |
| --- | --- | --- | --- | --- | --- |
| 1 | `workbench/skin_fairing.py:9-57` | `fair_chart_joins` | 18-pass alternating Taubin/Laplacian smoothing (`+0.65 / -0.32`, L35–42) + `+/-0.0009 * scale` normal clamp (L54) inside hardcoded face/ear boxes (L30–31) | None (dead code) | **Delete entire file** immediately on promotion |
| 2 | `workbench/sheet_contact.py:36-82` | `resolve`, `resolve_triangles` | Greedy pairwise SAT shove (`+/-delta/2`, L55–56, L80–81) over 40–100 Blender `BVHTree` rounds without global contours or silhouette guard | `tests/test_layered_fit.py:4` tests `separate` (L6–33) only | **Delete `resolve` and `resolve_triangles`** (retire entire module after migrating `test_layered_fit.py` to `mesh_untangle`) |
| 3 | `workbench/contact_fit.py:31-140, 204-255` | `fit_without_crossings`, `advance`, `retain_disjoint`, `clear_posterior_rows` | 9 mm voxel Gaussian displacement blur (L57–78) + per-vertex gain attenuation (`-0.09` L95, `*0.40` L130) + `*0.75` row retraction (L254) | `tests/test_layered_fit.py:87`, `tests/test_subdivided_head.py:54`; `clear_sphere` (L142–163) used by `tests/test_portrait_parity.py:47` | **Prune `fit_without_crossings`, `advance`, `retain_disjoint`, `clear_posterior_rows`**; retain rigid optical seating (`clear_sphere`, `seat_optics` L142–202) |
| 4 | `workbench/layer_review.py:32-72` | `guarded_displacement` | 40-round `0.5x` vertex-displacement halving backtrack on Blender `BVHTree` overlaps (freezes/flattens contacting patches) | `workbench/metahuman/native_frame.py:64,128` | **Prune `guarded_displacement`** once `native_frame.seal_profile` migrates to `Untangling26`; retain read-only `tessellate` (L4–17) & `contact_pairs` (L20–29) until callers switch to `mesh_untangle` |
| 5 | `workbench/metahuman/dna_bake.py:15-26, 54-114` | `fair`, `project`, `hood_relief` | Uniform graph-Laplacian `fair()` (`0.5*(delta + avg)`, L15–26) + `0.011 m` norm clamp (L68) / `+/-0.003 m` box clip (L112) | `workbench/metahuman/scan_calibration.py:98,227,231`, `scan_clearance.py:431`, `workbench/tests/test_canonical.py:5` | **Prune `fair()` and smoothing/clamping loops** after qualification; retain rigid eye alignment `straight()` (L117–135) and DNA serializer `write_native()` (L138+) |
| 6 | `workbench/metahuman/scan_clearance.py:87-141, 207-271, 428-520` | `separate`, `fit_lining`, `cover_lining` | Escalating radial pushes (`0.20 + 0.32*step` mm, L136), `0.0015 m` lift clamps (L122), `0.0018 m` `-X` pushes (L258), and `+X` pushes smoothed via `fair()` (L492) | `workbench/metahuman/scan_pipeline.py:66`; `socket_chart` (L12–55) used by 4 audit modules | **Prune iterative push+`fair` loops** (`separate`, `fit_lining`, `cover_lining`); **retain** anatomical topology helpers `socket_chart` (L12–55) and `conform_socket` (L58–84) |
| 7 | `workbench/metahuman/lash_cards.py:6-90` | `separate` | 4-round brute-force 19-point discrete `0.13 mm` XYZ grid jitter via Blender `BVHTree` (L42–85) | `workbench/metahuman/dna_bake.py:532` | **Delete entire file** — superseded by `Untangling26 --material rigid` with pinned skin/globe obstacles |
| 8 | `workbench/garment.py:137-144` | `construct` (Blender `CLOTH` modifier) | Legacy Blender `CLOTH` (`distance_min = 0.002 * h`, L137–139) + `COLLISION` (L142–144) with zero exact post-drape intersection or rest-length audit | `workbench/layer_trial.py:19` | **Replace** `CLOTH`/`COLLISION` modifier block with `BS-Cloth` / `Untangling26` handoff + mandatory `workbench hero-qa --strict-qa` admission gate |

### Explicitly Retained Foundations (Not Ad-Hoc Smoothing Hacks)
- `workbench/mesh_untangle.py`: Exact CPU BVH + Moller + Sutherland-Hodgman intersection auditor, silhouette/displacement metrics, and `Untangling26` adapter.
- `workbench/hero_qa.py`: Automatic pre-export `workbench.mesh-qa/1` QA gate (`reports/mesh-qa.json`) wired into `workbench/export_bureau.py` and `workbench hero-qa`.
- `workbench/strand_clearance.py` & `workbench/hair_import/corridors.py`: Exact tapered-sphere 1D line-swept-sphere strand clearance (distinct geometric domain from triangle-mesh untangling).
- `workbench/fitting/triangle_contact.py`: Exact rational (`Fraction`) 2D overlap witness math.
- `workbench/polygon_diagnostics.py`: Recorded native polygon-loop shape measurements (its explicit `'self_intersection': {'status': 'not_measured'}` gap at line 138 is now closed by `workbench/mesh_untangle.py` and `workbench/hero_qa.py`).

---

## 5. Qualification & Promotion Sequence

1. **Pre-GPU (Complete on CPU):**
   - Exact CPU auditor and `Untangling26` adapter landed (`workbench/mesh_untangle.py`).
   - Automatic pre-export mesh QA sidecar (`reports/mesh-qa.json`) and `--strict-qa` gate landed (`workbench/hero_qa.py`, `workbench/export_bureau.py`, `workbench/cli.py`).
2. **GPU Qualification Window (Gates 1–5):**
   - Install pinned `Untangling26` (`c8a3cd61551d`) in an isolated Python 3.13 environment and confirm `workbench mesh-untangle doctor` reports `available: true`.
   - Build pinned headless `BS-Cloth` (`9ae0eddbea82`, `-DBSIPC_DISABLE_RENDERER`) for parametric panel drape validation.
   - Run paired pose-sweep benchmarks across representative dressed garments and rigid accessories; verify every D90 metric in Section 3 with `workbench hero-qa --strict-qa`.
3. **Gate 6 Prune-on-Promote Commit:**
   - Enable `strict_qa=True` by default on dressed hero export recipes.
   - Delete every legacy function/module marked **Delete / Prune** in Section 4 in the same promotion PR, update unit tests, and confirm full `ruff`, `pytest`, and `uv build` parity.
