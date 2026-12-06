# CLI & Workflow Reference

Detailed commands and module entry points for `modeling-workbench`. See [workbench/SKILL.md](../workbench/SKILL.md) for lane routing and inspection gates.

## Core Project Commands

| Command | Purpose |
| --- | --- |
| `workbench doctor` | Verify Python environment and locate Blender |
| `workbench init PROJECT` | Create or reopen a private project directory |
| `workbench status PROJECT` | Print current project state and candidates |
| `workbench ingest PROJECT FILE [--label NAME] [--slot body\|head\|garment]` | Import a GLB/FBX in isolated headless Blender and render an 8-view turntable |
| `workbench inspect PROJECT [--candidate SHA]` | Print geometry, bounds, UV, material, and skin-weight inspection JSON |
| `workbench review PROJECT [--port 8765] [--no-browser]` | Start the local loopback review board |
| `workbench view PROJECT --azimuth DEG [--elevation DEG] [--target X Y Z] [--width M]` | Render a custom orthographic view |
| `workbench pose PROJECT --rig ARMATURE --bone BONE --axis X\|Y\|Z --degrees DEG` | Capture a reversible bone-rotation check |
| `workbench overlay PROJECT GUIDE.glb` | Overlay a registered guide mesh on the selected candidate |
| `workbench contact PROJECT OBJ_A OBJ_B` | Count evaluated triangle intersections between two objects |
| `workbench hero-qa TARGET [--strict-qa] [--report PATH]` | Run exact CPU intersection, winding, and topology QA on a mesh or `sandbox.pack/1` directory |
| `workbench mesh-untangle doctor\|audit\|repair ...` | Run exact CPU triangle-intersection audit (`hero_qa` foundation); legacy `Untangling26` repair adapter deprecated per D94 in favor of `NeDO` |
| `workbench export-hero CASE.json [--threads N] [--strict-qa]` | Export a private hero pack, write `reports/mesh-qa.json`, and run Bureau CPU admission |
| `workbench edit PROJECT spec.json` | Apply explicit scale, material, bake, weld, origin, or offset edits to an isolated copy |
| `workbench assemble PROJECT fit.json [--body SHA] [--head SHA] [--garment SHA]` | Combine independent slot candidates and check collar/seam alignment |
| `workbench concept PROJECT IMAGE` / `workbench turnaround PROJECT VIEWS_DIR` | Register concept art and 4-view cardinal turnarounds |
| `workbench face-motion PROJECT INPUT [--model face_landmarker.task]` | Drive facial morphs from Audio2Face CSV/JSON or MediaPipe video tracking |
| `workbench skill list\|info\|run ...` | Run bundled authoring skills (`image-to-sculpt`, `image-to-lowpoly`, `blockout-to-real`, `multiview-to-real`) |
| `workbench-mcp PROJECT` | Start the workspace-bound stdio MCP server |

Import runs with factory startup, a disposable Blender profile, two threads, and CPU Cycles (three-minute timeout per process). Identical source bytes reuse the existing candidate hash. Use embedded textures when exporting FBX.

## Facial Authoring (`workbench/metahuman/`)

Realistic human faces use MetaHuman Character head DNA evaluated locally via the MIT OpenRigLogic runtime (`workbench.metahuman.ue_bridge` handles UE Editor export):

- `workbench metahuman PROJECT path/to/head.dna --bindings BINDINGS --output exports/rig-check` — reopen DNA in isolated Blender and inspect regional fit, eyes, and expressions.
- `workbench metahuman-canonical PROJECT CASE.json [STAGE]` — run canonical 4K bake, material comparison (`direct-bake`), local lid/mouth adjustment (`local-plan`, `local-bake`, `local-material`), `proof`, `reel`, and `publish`.
- `workbench metahuman-scan PROJECT path/to/pass.json STAGE` — run `fit`, `transfer`, `materials`, `probe`, `render`, and `review` for isolated scan passes.

Stylized, creature, and non-human characters use standard Blender bone and shape-key workflows (`pose`, `face-motion`, `assemble`, and Gate 3 review).

## Reference Packs & Optional Providers

Install `tripo-workflow` (and `fal-hy3d` for optional fal runs):

- `workbench tripo-pack PROJECT SLOT init|request|record|normalize` — bind original-art turnaround packs and normalize cardinal/oblique views.
- `workbench tripo-qa PROJECT SLOT` — audit source hashes, framing, landmarks, and visual inspection receipts (exits `2` on open holds).
- `workbench tripo-handoff PROJECT SLOT` — prepare verified upload bundles for external Studio tools.
- `workbench tripo-ingest-batch PROJECT INBOX_MANIFEST` and `workbench tripo-bakeoff PROJECT [SLOT]` — ingest local GLBs and render matched multi-camera clay/shaded comparisons.
- Optional OpenAPI client (separately billed; reads `TRIPO_API_KEY` or `--key-file`):
  ```sh
  workbench api submit PROJECT --model EXACT_PROVIDER_MODEL_ID [--quad]
  workbench api status TASK_UUID
  workbench api collect PROJECT TASK_UUID
  ```
  `api retopo`, `api segment`, `api texture`, and `api rig` each create an explicit paid task from an existing task ID; submissions are never retried automatically.

## Realistic artist hair

`workbench hero-hair STAGE CASE.json [--threads N]` runs locally on CPU. The five stages are `import`, `edit`, `verify`, `export`, and `review`. The bound-project MCP tool `hero_hair` takes the same stage and a project-relative case. Keep each case and its inputs in a private directory outside Git. A case refers to a real artist asset, either an exported UE 5.8 wardrobe or independently licensed card meshes or groom curves.

| Recipe field | Meaning |
| --- | --- |
| `actor`, `head_object` | The neutral, lit Blender actor and the head mesh used for binding. MetaHuman actors can identify the head using its `riglogic_role`. |
| `surface`, `poses` | LOD0 NPZ with world-space `xyz` in metres, ordered `triangles` and per-triangle-corner `uv`. Map `neutral`, `turn`, `tilt`, `speech`, `blink` to corresponding posed vertices (NPY or NPZ with a `head` array). Supply `rigid_vertices` for a measured skull frame on an atypically oriented character. |
| `rest`, `topology`, `dna`, `dna_sha256` | Optional signed neutral, triangle order and DNA for MetaHuman. The collision surface and rendered actor must agree. |
| `layers` | Each layer declares a unique `name`, `role` (cards, strands, guides, facial), and `objects`. Specify its `source` as FBX, GLB/glTF, Blender/BGEN, or Alembic, or name objects already on the actor. An optional 4×4 `transform` places an imported asset in actor space. |
| `cameras`, `references` | Registered orthographic camera JSON and equal-size photographs named front, front-right, right, front-left, left and back. Each camera records `projection` (2×4), `size`, `pixel_scale_per_m` and `toward_camera`. Optional `macro_box` and `probe_box` use native front-sensor pixels. |
| `card_maps` or `atlases` | Provide alpha, root (dark root to light tip), normal or tangent, and the artist's depth and ID maps when supplied. Color accepts RGB or RGBA. Packed scalar input can use `{"file":"atlas.png","component":"A","invert":false}`. Normal and tangent maps accept `opengl` or `directx` convention. Map named material slots to different atlas sets using a layer's `material_atlases`. |
| `contract` | For simulated scalp strands, supply a matching head contract containing LODs, simulation settings and collision capsules. The importer verifies the native head triangle and DNA hashes when provided. For a Blender Z-up gravity vector, set `simulation_vector_axis` to `Z-up`. The delivery uses Y-up metres and its card fallback resolves to the `Hair` mesh. |
| Facial layer `photo_masks` | Map registered camera names to grayscale root-density photographs or painted masks. White keeps the artist follicles, black removes them and gray feathers the density. Visibility and surface orientation weight the camera votes. Unseen follicles survive. The native scene exposes a separate photographic trim modifier. |

Within a layer, optional `edits` have a slider `name`, a `method` and an initial `strength` from 0 to 1. A `conform` uses corresponding noncoplanar 3D `source_m` and `target_m` landmarks. A smooth `brush` uses `center_m`, `radius_m` and `delta_m` for the part, fringe, silhouette or ear tuck. Curve `length` takes `scale`, and `damp` pulls tips toward a named artist `guide`. The non-conform curve edits pin the root. Card optical sliders in `card_optics` use native Principled names. The paired strands retain their native melanin and lobe widths. Use `workbench hair-wardrobe` for the local UE wardrobe transfer and `workbench facial-wardrobe RECIPE fit` to trim real facial grooms with registered photographs.

`artist-editable.blend` keeps source geometry below the edit stack. Verification reopens it, binds imported follicles to artist LOD0 triangles, and tests card faces and finite-radius shafts against the skull and pinnae in all five poses. The receipt lists native root exits separately. Run verify, export and review again after sculpting. The delivery includes a card GLB with embedded coverage and normalized material atlases, a `bureau.groom/1` manifest and GLB, and standalone RTXCR line lists for supplied representations. Root-to-tip points along decreasing V of the serialized card UVs. The readback checks the actual tangent handedness and the texture gradient. Review includes the six-view turntable, per-view native comparisons, pixel diffs and the pose receipt.

## Legacy strand authoring and shared LSS tools

Install `hair-author` (and `metahuman` for DNA-bound pose clearance) with Blender 5.2+ and a C++17 compiler on `PATH`.

### Macro Hair Pipeline

```sh
workbench hair ingest PROJECT [--case PATH]
workbench hair decompose PROJECT
workbench hair edit PROJECT --operation '{"op":"bend","lock_id":2,"station":15,"delta_mm":[0,1,0]}'
workbench hair fit PROJECT
workbench hair inspect PROJECT
workbench hair refine PROJECT
workbench hair synthesize PROJECT
workbench hair export PROJECT
workbench hair render PROJECT
```

Supported edit ops include `bend`, `merge`, `split`, `reprofile`, `prune`, `separate-contours`, and `add-wisp`. MCP equivalents (`hair_ingest`, `hair_decompose`, `hair_edit`, `hair_fit`, `hair_inspect`) operate on the bound project.

### Offline Scalp Strand Pipeline

```sh
python -m workbench.strand_studio FLOOR TRIAL base
python -m workbench.strand_binding FLOOR/rest.npz TRIAL/A
python -m workbench.strand_clearance TRIAL/A FLOOR/rest.npz TRIAL/native-poses.npz --repair
python -m workbench.strand_clearance TRIAL/A FLOOR/rest.npz TRIAL/native-poses.npz --finish-with-max-trim 0
python -m workbench.strand_lss FLOOR/rest.npz TRIAL/A TRIAL/contract.json
python -m workbench.strand_validate TRIAL/A FLOOR/rest.npz
python -m workbench.strand_studio FLOOR TRIAL prepare --arm A
python -m workbench.strand_studio FLOOR TRIAL photograph --arm A
python -m workbench.strand_studio FLOOR TRIAL contacts --arm A
python -m workbench.strand_review TRIAL TRIAL/review-case.json
```

`strand_lss` writes `groom.glb` (uint32 surface attachment attributes) and standalone `rtxcr/*.gltf` non-indexed line-list files.

## Reversible Mechanism Trials

Python entry points for reversible rig/expression trials on an isolated Blender copy:

- `workbench.trials.begin(source, directory)` — fork an accepted scene.
- `workbench.study_extract.extract` / `workbench.study` — measure margin loops, blink band, jaw axis, and skin weights.
- `workbench.reopen_poses.evaluate` / `workbench.reopen_poses.verify` — capture and verify posed states in an independent Blender process.
- `workbench.checks.run_checks`, `workbench.polygon_diagnostics.compare_polygon_shapes`, `workbench.overlap_views.render`, `workbench.review_sheets`, `workbench.motion.encode`.
## Sculpted shell to bound scalp hair

Use `hair-from-shell` followed by `hair-refine-4view` for a sculpted scalp hairstyle. Both commands run locally on CPU with the `hair-author` extra and the C++17 clearance probe. Each writes a new arm containing `bound.npz`, the `bureau.groom/1` manifest and GLB, portable line assets, `authoring.json` and the independent `export-check.json` readback. The output directory appears only after clearance and readback succeed.

### Acquire and align a shell

For an authorized cloud generation, give the connected personal Tripo Studio MCP original, non-MetaHuman hair concept art. Keep MetaHuman geometry, photographs of the MetaHuman, DNA renders and their derivatives local. Record the source of each concept view in the private case before upload.

1. Upload each approved image with `tripo_create_image_upload_grant` and complete its signed PUT. An existing personal uploaded image ID also works.
2. Call `tripo_multiview_to_model` with front and the available calibrated turnaround references, or `tripo_image_to_model` for a single concept. Select `family="hd"`, `model_version="v3.5-20261108"`, `geometry_quality="detailed"`, and `texture=false`. Use one stable idempotency key per approved job.
3. Poll `tripo_get_model_task` to success. Read the resulting model ID with `tripo_get_model_asset` and save the native geometry privately. For compressed geometry, decode locally in the DCC or obtain an uncompressed OBJ from the Studio export tool.
4. Isolate the hair, align it locally on the head, apply transforms and close each sculpted volume. Give each crossing layer its own solid. The shell must overlap its follicle region on the native scalp.

### Author and refine

```console
workbench hair-from-shell rest.npz groom-config.json shell-arm main-shell.glb bangs.obj
workbench hair-refine-4view rest.npz groom-config.json refined-arm shell-arm/bound.npz views.json --seconds 120
```

The native rest packet stores `xyz[V,3]` in Z-up metres, `triangles[F,3]` in native face order, and per-corner `uv[F,3,2]`. Stage 1 also reads boolean `scalp_mask[F]`. For a head facing a direction other than −Y, supply its rest-frame forward vector as `anterior[3]` so baby hairs follow the frontal and nape regions. Supply skull, ear and neck collision surfaces. For an open neck, `cap_triangles[C,3]` can close the collision volume using existing vertices while preserving native host indices. If the native head is unsuitable for a solid volume, optionally supply a separately audited closed exterior in the same rest frame as `exterior_xyz[V2,3]` and `exterior_triangles[F2,3]`. The exterior defines the tracing volume and the refinement distance field. Native triangles remain authoritative for follicles, image occlusion and swept clearance. Use `prepare_head_exterior(rest, pitch)` to sample an exterior candidate, then verify its topology and distances against the native scalp. Evaluate transported strands against each posed native head separately. Solids must be consistently outward-wound. Shell NPZ uses `xyz` and `triangles`; OBJ uses the rest frame and GLB uses glTF Y-up metres. Mesh QA runs on each solid separately because overlap defines the active region.

For a single closed sculpt, pass `--coverage-views views.json` to `hair-from-shell` to measure the visible native scalp inside the concept hair mask in each camera. Above 2% uncovered in any view, the solver completes a local thin layer over the uncovered native faces and audits the result before tracing. `--margin-pitch` sets the voxel pitch in metres. The receipt records before/after pixel counts. Near the shell, strands transport their heading along the sculpt tangent at sampled layer depths. The full swept curves receive an independent native clearance check after resampling.

The default 96-cell longest grid dimension can be changed with `--resolution 128`. The solver orients the surface curvature field using geodesic distance, gravity, concave valleys and crown winding. Six-neighbour relaxation extends it through the shell-minus-head volume. A projected update constrains inward velocity at the head boundary. Seeded area sampling with minimum-distance rejection places real follicles in the shell/cap intersection. Short border hairs, variable emergence depth and attraction to same-layer guides populate the underside. CPU clearance measures complete segments and tapered radii with the existing 0.50 mm follicle seating allowance.

Default counts are 50,000 main shafts, 1,000 front and 1,000 back baby hairs and 1,500 guides, with 24 samples each. `--counts MAIN FRONT BACK GUIDES` and `--points` change these. Each closed layer needs at least three guides. Use the existing strand export configuration with `dnaSHA256`, `lod`, `simulation` and `collisionCapsules` for the actual host. Normal production budgets apply. For a smaller explicitly layered asset, provide the existing `physicalLayers` declaration with matching group names, IDs, counts and mesh names. Both profiles use the shared validator.

The four-view JSON has exactly `front`, `back`, `left` and `right` entries. Each entry has the following shape (shown for one front camera).

```json
{
  "camera": {
    "projection": [[1800, 0, 0, 255.5], [0, 0, -1800, 255.5]],
    "toward_camera": [0, -1, 0]
  },
  "alpha": "front-mask.png",
  "rgb": "front-rgb.png",
  "head_width_px": 260
}
```

The affine 2×4 matrix maps rest-frame XYZ to pixel centres, with image Y increasing down. The unit vector points toward that camera. The grayscale mask encodes coverage in [0, 255]. Input paths resolve relative to the packet. Supply either matching RGB and head width for local quadrature Gabor measurement, or `field` naming an NPZ with `angle` (radians modulo π in image coordinates) and `confidence` in [0, 1].

For a registered reference groom, `hair-from-shell --length-reference` accepts a packed NPZ with metre-space `xyz` and integer per-curve `counts`. Only root positions and measured arc lengths supply a local length budget for main strands and guides. The sculpt supplies the strand trajectories. When arc-length sampling would cut across a concave fold, the tracer spends export stations on the bends of the dense path before certifying the final chords. The combined GLB and portable glTF assets carry the native DNA and triangle-order digests in `asset.extras`.

The refiner accepts a standard bound four-group workbench groom. It fits a trilinear displacement lattice and one log-length per root using all four images in each objective evaluation. At normalized arc length s, the displacement and root-relative extension are multiplied by `1 − exp(−4s)`. Segment splats integrate opacity, use the head depth buffer, and use soft nearest-depth weighting for axial orientation. Lattice Laplacian, neighbouring follicle lengths and the head signed distance regularize the fit. At each nonzero trial, the fitter projects contacted shaft endpoints locally against exact native triangles and smooths tangentially while keeping roots fixed. Image tangents supply a bounded, length-preserving local direction proposal. File-based observations use the projected physical strand diameters and increase the coverage weight on concept-supported native scalp. The fitter evaluates the projected geometry and certifies the exported float32 curves. Existing bound metadata and authored guide weights accompany the accepted curves.

`--grid-size` defaults to 5 and `--iterations` to 35. The default 120-second optimization budget is checked between complete joint evaluations. Initialization, an in-flight evaluation and final clearance/readback can extend elapsed time. Inspect `authoring.json` for the stop reason, trial history, accepted fraction, actual stored-curve losses per view, elapsed seconds and measured root shift. Mechanical acceptance covers the neutral host; native posed photography and artistic approval require their own evidence.


### Shell guides and editable Blender lock layers

`workbench hair-shell-nodes REST CONFIG OUTPUT DOMAIN SCULPT VIEWS POSES` runs the CPU guide solve, direct quartic guide fit, native Blender interpolation, exact posed qualification and portable export. DOMAIN is the registered closed hair volume used for tracing. SCULPT is the original registered ridge surface before scalp margin completion. Both use rest-frame metres. REST contains native XYZ, triangle order, UVs, follicle mask, anterior direction and optional audited solver exterior. VIEWS uses the four calibrated observations described above. POSES maps pose labels (including `neutral`) to NPZ files containing `head` in native vertex order. File paths in the pose packet resolve beside that packet.

The default recipe fits 2,200 guides and plants 43,000 main, 19,000 underfill and 2,000 baby fibres. Use `--length-reference` for measured follicle-local guide lengths. The output includes the live interpolation graph and its follicle attributes in `artist-editable.blend`, along with the retained qualified curves. The editable source collection can be enabled for sculpting and the retained collection toggled off. Re-evaluate binding and pose clearance after edits. `qualified/groom.json` describes the matched export and its micrometre radius bounds.

A photographed pass can supply optical feedback through `--underfill-mattes`. Pass a JSON object mapping the four view names to calibrated, hair-only opacity PNGs. RGBA uses alpha and grayscale uses luminance. Two thirds of the underfill budget may be reassigned to target-supported, visibly exposed native faces. The main layer and babies keep their planted follicles. To correct the silhouette as well, pass the exact corresponding input `refined-guides.npz` with `--measured-guides`. This fits root-pinned per-guide controls to the measured contour differences and checks the projected curves against native geometry before re-synthesizing and qualifying the full strand budget.

For a coverage-only correction, pass `--coverage-repair PACKET`. Its `source` names the previous synthesis output directory. Each entry in `observations` supplies a calibrated `camera`, hair-only `opacity` PNG, pixel `box` as [left, top, right, bottom], and optional `target` mask. Without a target, the visible native follicle cap defines support. Input paths resolve beside the packet. This mode preserves every guide, main follicle and baby follicle, and moves up to one third of the undercoat to optically thin regions. Set a positive integer `extra_underfill` in the packet to append that many new follicles at measured gaps while retaining every existing follicle. The final portable segment budget still applies. Use `feather_front: true` with a front hairline observation to redistribute half of the existing front babies. Their editable launch follows the oriented native cap edge, then blends into the guide over the first 15 mm. This mode keeps the strand budget fixed.
