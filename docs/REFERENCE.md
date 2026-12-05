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
| `workbench mesh-untangle doctor\|audit\|repair ...` | Run exact CPU triangle-intersection audit or pinned `Untangling26` repair with CPU post-verification |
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
