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

## Strand Hair & LSS Export (`workbench/hair_author/`, `workbench/strand_*`)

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
