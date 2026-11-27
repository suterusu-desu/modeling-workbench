# Modeling Workbench v2

A small offline authoring kit for Blender. Import a self-contained Studio GLB or FBX, measure the geometry Blender actually imported, and review eight CPU-rendered views. Each character has one private project folder. The toolkit and its synthetic fixtures are MIT licensed. Art, Studio exports and credentials stay outside this checkout.

## Hero Character Authoring Workflow (Tripo Studio Agentic Canvas + H3.5)

Veteran's expression pilot starts with four pose references generated from the approved neutral reconstructed as independent, unsegmented H3.5 head cages with 4K PBR materials. Capture a calm blink, a relaxed "Ah", a closed smile and an open smile. Inspect the front and both profiles, then register each exported mesh to the approved neutral using stationary cranium, ears and nasal root. Measure drift outside the moving feature and inspect each cage against its reference views. Use the registered lids and lip borders to fit the blink hinge, jaw, smile and combination. Compare the posed orange skin with the blue cage in front, three-quarter and profile views before a production bake.

For these protagonists the clean neutral commit is `36c0f80`. Veteran uses `cage-skin-orbits` and Overlook uses `cage-temporal-groom`. Start each fit from its approved neutral scene. Keep previous unguided rig trials, lid color edits, mouth probes and their bakes in the project archive. The shared mathematical foundations and oral material authoring remain available independently.

For protagonist production, start in **Tripo Studio → Agentic Canvas**. The reusable node template covers the multipart base body, a dedicated dry bare-head bust and independent sculpted hair, and an independently generated outer garment. Each uses H3.5 Preview at Ultra detail with 4K PBR, with Detailed Part Segmentation reserved for body, hair sources and outerwear. Inspect the unsegmented bare face’s material for 4096² base color and at least 2048² normals. Preserve the full-detail segmented GLBs before building an 80k–150k-triangle runtime character. If Studio simplifies for auto-rigging, transfer only the skeleton and weights to the hero. [Reusable Canvas node template](workbench/templates/hero-character-canvas.md)

Join the replacement bust inside the turtleneck collar, keep 3D hair separate, and fit the seamless ICT neutral to the approved full-resolution bare-head cage. The authoring fit uses one Catmull-Clark subdivision (44,576 quads) and measures visible skin in both directions. Each anatomical region must meet p95 ≤ 0.40 mm against the independently spike-filtered skin target. Use area-weighted samples over the outward-visible surface. Retain the sample-count percentile and maximum as diagnostics. Enable `beard_fringe` for projecting facial hair. Inspect the smooth skin, ear folds and eyes at native resolution. Use a 1024 diagnostic bake first, then set `reviewed_cage` to the passing fit directory when requesting the 4096 bake. Skin the garment exported from Canvas over the body. Gate 3 includes real poncho-off and poncho-on turntables, expression checks and timed playback. The import commands below also support standalone inspection of existing assets.

## Start with a Studio export

Use Python 3.12+ and Blender 5.x. From this checkout on Windows:

```powershell
uv venv --python 3.12
uv pip install -e ".[test]"
$wb = ".\.venv\Scripts\workbench.exe"
& $wb doctor
$p = Join-Path $HOME "Documents\Workbench Projects\First H35 Character"
& $wb init $p
& $wb ingest $p "$HOME\Downloads\first-h35.glb" --label "H3.5 Preview"
& $wb inspect $p
& $wb review $p
```

Use the actual export path. On macOS/Linux, activate the venv and use `workbench` directly. Set `MODELING_BLENDER` to an executable if auto-discovery finds a different version. Import uses factory startup, a disposable Blender profile, two threads and CPU Cycles. Each process has a three-minute limit. A repeated import of identical bytes reuses the inspected candidate. A GLB carries triangulated primitives, so its imported face counts describe the exported mesh. Use embedded textures when exporting FBX.

The loopback review server opens your browser. Stop it with Ctrl+C. Gate 2 shows every candidate at the same orbit angle with framing fitted per candidate. Select one to open Gate 3. The full JSON report includes world bounds and floor height, polygon sizes, UV layers, open edges, material slots, PBR values and texture nodes, skin weights and bone rest matrices. The upper-region crop assumes upright geometry. Use `view` for another orientation. Use names from the report to capture a pose:

```sh
workbench pose PROJECT --rig ARMATURE --bone BONE --axis X --degrees 15
```

Refresh the board to compare imported and posed images and record feedback. Missing rig or material evidence belongs in the change request. Source hashes identify candidates, and fresh evidence invalidates the affected sign-off.

## Start with a concept

`workbench concept PROJECT IMAGE` copies the concept and returns a prompt plus the exact reference path for Codex ImageGen. Supply both to ImageGen. Generate each view separately at native resolution and run `workbench turnaround PROJECT VIEWS_DIRECTORY`. Supply four cardinal PNGs for each slot, named `body-front` through `body-right` and `head-front` through `head-right` in front, left, back, right order. Add four optional `garment-*` files to show the outerwear separately. Existing legacy view directories remain readable. The board pairs the concept and turnaround for Gate 1. Review for identity drift, swapped sides, pose and framing. Request changes and register the replacement, or approve the sheet. A Studio-only project begins at candidate selection.

## Independent candidates and collar fitting

Import with `workbench ingest PROJECT FILE --slot body`, `--slot head` or `--slot garment`. Gate 2 records a choice for each slot. For a proportion trial run `workbench assemble PROJECT fit.json`. The fit file names the body head and hair to replace in `body_head_parts`, the bust’s `bare_head` and its `hair` objects. Adjust `head_scale`, `neck_offset` (Blender XYZ metres), `collar_z` and `bust_join_z` to seat the neck inside the standing collar. Optional `--body`, `--head` and `--garment` candidate hashes preview alternatives. Inspect the collar crop and both silhouettes on the **Assembly & proportion** tab before binding. Keep each source and trial for comparison.

## Facial rig and Gate 3

Select an imported character at Gate 2, then use **Run CPU face test** in Gate 3 or run:

```sh
workbench face-test PROJECT
workbench face-test PROJECT --candidate FULL_SHA256 --fit fit.json
```

For a hero with an approved 4K bare head, install the `seamless` extra and use a fit specification with `whole_head`, `neutral_only`, `source_skin` (untouched GLB path, mesh, uniform scale and translation), its accepted `master_sha256`, and measured landmarks and collar. The neutral-only trial returns a directory for `workbench overlay PROJECT MASTER.glb --cage-fit TRIAL_DIRECTORY`. Inspect all four registered views and both native-resolution portraits. The measurement records both directions, the anatomical regions, and the physical scale assumption. Review a failed fit locally before allocating any expression generation. The untouched GLB is the measurement authority. A wireframe alone cannot establish appearance.

For parity against the original triangles, set `surface_target` to `"raw"` and `source_pbr` to `true` in the same fit specification. The overlay then checks a 0.30 mm regional p95 in both directions, frontal lid and lip folds, and intersections with each globe and cornea. The material transfer preserves the imported skin shader and its packed metallic and roughness channels. Use `workbench.portrait_parity.capture` in an isolated native trial for matched Cycles views and `compare` on the host for foreground RGB error, luminance SSIM and signed color drift. Keep the visual decision with the measured scene before requesting its production bake.

For a legacy front-mask trial, the command grafts an expressive USC ICT Face Model Light front mask onto the selected skin. The original ears, cranium, neck and collar survive the graft, and the separate 3D hair follows the head joint. The fit bakes source skin albedo, tangent normal and roughness onto the expressive region. Jaw, dual-layer eyes and the upper and lower lid controls bind to the head. Inspect both the neutral pose and the open mouth at the graft perimeter.

Supply a fit JSON for the upright neutral body facing Blender −Y.

| Field | Meaning |
| --- | --- |
| `mesh`, `head_bone` | Exact source skin object and head joint names |
| `head_height`, `hair_objects` | Crown-to-chin distance in metres and the names of the separate hair meshes to bind to the head |
| `landmarks` | World XYZ triples keyed by zero-based Multi-PIE 68-point index. Indices 68/69 are the negative/positive X ear extrema. Unspecified points are fitted automatically. |
| `keep_materials` | Named source slots to preserve as separate geometry, for example a beard |
| `replace_objects`, `replace_materials` | Original eye or mouth components to remove when replacing their geometry |
| `texture_size` | Power of two from 64 through 4096. Default 1024 per facial material. |

Each run records a source-hashed trial under `edits/`. Keep `face.glb`, `clean-face.json` and `ICT-LICENSE.txt` together. The GLB carries the skinned body, separate optical surfaces, mouth interior and 52 named ARKit position targets. The public Light model supplies the expressions, with combined bilateral inner-brow and cheek-puff targets and a workbench-authored tongue protrusion. The packer and original notice document the exact upstream revision. [Template provenance](workbench/ict/NOTICE.md)

Gate 3 shows a six-panel CPU contact sheet. Its report checks exported displacement data, intersections against the globe and wet cornea in each sampled pose, eye visibility at neutral and full blink, and sight lines into the open mouth. The bone-driven blink is available as a separate render. A failed fit retains the original candidate. A completed trial with failed geometric checks retains its evidence and the CLI exits with status 2. Check facial likeness and material quality visually before sign-off.

For Bureau's existing procedural blink, set `CLEAN_FACE` to the fitted character's `clean-face.json` when loading its GLB. The binding describes the head, eye joints, lid prefixes and glTF anatomical axes. The current `clean_face.rs` animates the lids. Eye bones and ARKit gaze targets are available to a gaze driver. Apply each eyelid or gaze motion through one driver at a time to avoid double deformation. The exported names can be bound to ARKit coefficient sources such as Audio2Face. Runtime compute skinning and provider integration require separate execution in their consumers.

### Moving face preview

Install the optional tracking and video dependencies with `uv pip install -e ".[motion]"`. Import an Audio2Face wide CSV with time in seconds or JSON with `facsNames`, `weightMat` and `exportFps` using `workbench face-motion PROJECT performance.csv --candidate SHA`. To track a synthetic portrait video on CPU, supply the video and `--model face_landmarker.task`. The driver uses frame presentation timestamps. MediaPipe supplies a neutral category and 51 facial coefficients; tongue protrusion remains at rest unless an input supplies it. The trial publishes an animated GLB, a coefficient track and a Gate 3 video. The optional `generate_portrait_video` function explicitly submits a fal image-to-video job and records a resumable request ID.

## Optional Tripo OpenAPI

Studio credits and OpenAPI billing are separate. Local ingest requires no account or API key. The optional v3 client reads `TRIPO_API_KEY` or `workbench api --key-file PATH …` at invocation. Its submit command uploads the approved four cardinal views. Supply the exact geometry model ID enabled for your account. The public model list on 2026-11-25 listed H3.1 as the latest H-series API geometry model. Studio H3.5 Preview is available through local import. [Tripo model IDs](https://developers.tripo3d.ai/en/docs/models-and-versions)

```sh
workbench api submit PROJECT --model EXACT_PROVIDER_MODEL_ID
workbench api status TASK_UUID
workbench api collect PROJECT TASK_UUID
```

`--quad` requests quad output, which can be FBX. Each `api retopo`, `api segment`, `api texture` or `api rig` invocation creates a separate paid task from an existing task ID. Check provider history after an interrupted submission. The client never resubmits automatically. [Tripo v3 multiview](https://developers.tripo3d.ai/en/docs/generation-multiview-to-model/standard)

## Native tools and integration

- `workbench view PROJECT --azimuth 45 --elevation 10` renders a custom orthographic view. Optional `--target X Y Z --width M` sets explicit framing.
- `workbench overlay PROJECT GUIDE.glb` shows a registered guide as a blue cage over the orange candidate. `workbench contact PROJECT FIRST SECOND` counts triangle intersections between two named evaluated meshes.
- `workbench edit PROJECT spec.json` saves a separate packed Blender copy, inspection and turntable. Fields are optional. Examples include `{"scale":0.01,"floor":true}`, `{"assignments":[{"object":"Body","source":"Surface","role":"skin","faces":[0,1]}]}`, `{"bake_color":{"object":"Body","size":512}}`. Roles include skin, hair, eyes, cloth and glass. Local vertex `offsets` use object, vertices and delta. Static `weld` entries take object, vertices and distance; `origin` takes object and local_xyz. `normalize_weights` takes mesh names; `texture_limit` caps the longest side. Inspect the returned files before retaining a trial.
- `workbench-mcp PROJECT` starts the workspace-bound stdio server. Human visual decisions stay in the browser. Provider calls are explicit CLI/Python operations.
- `workbench export-plan character|anymachine|anyscene` describes Phase 2's contract boundary. Character descriptors and declared SOMA motion are separate. The anymachine manifest binds local frames and a normalized actuator input. Room packaging awaits the upstream anyscene contract. Exporters currently write no Bureau bundles.
- Run `python -m pytest` and `uv build` to check this checkout. Blender-backed tests run when the executable is available. The original tools remain on `legacy-v1`.


## Reversible facial mechanism trials

Fork the accepted Blender scene with `workbench.trials.begin(source, directory)`. Extract the reference rig in background Blender with `study_extract.extract` and measure the margin loops, blink band, jaw axis and skin weights with `study`. Capture evaluated states with `reopen_poses.evaluate` and compare them in an independent Blender process with `reopen_poses.verify`. Use identical controls, cameras, physical units and native polygon IDs for the before/after checks.

`checks.run_checks` measures the declared closure, corner, attachment and gaze relationships. `polygon_diagnostics.compare_polygon_shapes` compares native polygon loops and each capture's own tessellation. `correction_scope` and `repair_analysis.analyze` evaluate bounded local and coupled responses offline. For visual review, use `overlap_views.render` for posed cage wireframes, `review_sheets.aligned_overlay` for image landmarks, `review_sheets.clay_render` for geometry and `motion.encode` for matched multi-column video from reopened frame samples. Install the seamless extra for cage measurements and the motion extra for video.

[Operator skill](workbench/SKILL.md)
