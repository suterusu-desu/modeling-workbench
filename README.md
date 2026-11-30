# Modeling Workbench v2

A small offline authoring kit for Blender. Import a self-contained Studio GLB or FBX, measure the geometry Blender actually imported, and review eight CPU-rendered views. Each character has one private project folder. The toolkit and its synthetic fixtures are MIT licensed. Art, Studio exports and credentials stay outside this checkout.

## Facial authoring by character style

Use MetaHuman Character and its exported head DNA for every `realistic-human` face. The native MIT OpenRigLogic runtime evaluates the joint, corrective shape and animated material channels. Keep character inputs, engine bindings, textures, grooms, and review receipts in the private project. Preserve the original 4K scan for registration and matched-camera comparison.

Import the measured head into Unreal, track and inspect the Identity, conform the Character with its eyes and teeth, rig with joints and blendshapes, and export the DCC package. The Python operations live in `workbench.metahuman.ue_bridge`. Run `workbench metahuman PROJECT path/to/head.dna --bindings BINDINGS --output exports/rig-check` or call the project-bound `metahuman_evaluate` tool to reopen the DNA in Blender. DNA and output paths are relative to PROJECT. Inspect the regional distances, texture transfer, eyes at rest and through closure, and moving expressions against the approved source.

Use the general Blender bone and shape-key workflow for stylized, creature and non-human characters. Import the authored rig, inspect its weights and shape keys, then use pose, face-motion, assemble, and the Gate 3 review tools. Historical trials are retained in their private projects.

Run `workbench metahuman-canonical PROJECT CASE.json` or call the project-bound `metahuman_canonical` tool for the default direct 4K workflow. The character case binds its solved Identity, observed cage and measured hood and mouth targets. The command publishes the split-wipe, fixed 4× difference, moving detail and standalone replay. A groom trial uses a separate output and an approved direct floor. [Case inputs and visual gates](workbench/SKILL.md#facial-authoring-by-character-style)

### Direct cage material trial on locked DNA

For a material-only comparison, copy the approved canonical case specification into a sibling output folder. Set `output` to that folder, `appearance` to its `appearance` subfolder, `direct_cage` to true, and `direct_baseline` to the approved character folder. Supply the approved `dna_sha256` as `approved_dna_sha256` and the baseline's project-relative `native-replay.json` as `appearance_baseline`. Set `review_filename` to the desired HTML filename. Run `workbench metahuman-canonical PROJECT CASE direct-bake`, then `proof` and `reel`. Inspect the native portraits and record the visible residuals in the output's `inspection.json` under `observations` before `publish`.

The bake imports the registered donor, reprojects base color, tangent normal and roughness into three 4096-square maps, and preserves the DNA's eye calibration. The trial shares read-only poses and DCC inputs with the baseline. The review measures the cage against both material passes with the same camera and includes the full quarter-speed performance with slowed dialogue.

For a measured hood and mouth rest correction, set `portrait_baseline` and `source_dna` to the approved direct pass. Use a new sibling output with private poses. Inspect the duplicate Character with `workbench.metahuman.editor`, then run `local-plan` with the case's frontal seam interval, camera scale, mouth corners and bilateral crease landmark indices. Apply the resulting `lid-sculpt.json` to that duplicate with the editor's `sculpt` action. Run `local-bake`, `proof`, `reel` and `publish`. Use `local-material` to reproject an already baked local DNA. The bake preserves the measured mobile lid margins, resolves visibility from the three neutral cameras, and protects the surrounding direct material. Compare the fixed-exposure autopsy and moving macros alongside the standalone replay receipt before adopting the candidate.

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

## Original-art reference packs and provider comparisons

Install the `tripo-workflow` extra. Use `workbench tripo-pack PROJECT SLOT init ORIGINAL_ID` to bind the owner's original turnaround. `request sheet` prints the native image-generation prompt and the exact conditioning paths. Save the actual native output with `record sheet NATIVE_PNG PROMPT_FILE`. Repeat `request VIEW` and `record VIEW NATIVE_PNG PROMPT_FILE` for front, left, back and right. The haired head also has two oblique check views. The sheet cells guide new photographs. Only native per-view outputs enter normalization. Slot specifications cover clean heads, haired heads, bodies, garments and props.

Run `workbench tripo-pack PROJECT SLOT normalize` and `workbench tripo-qa PROJECT SLOT`. Inspect the ruler, normalized portraits and native-pixel detail sheet. The QA report includes source hashes, color differences, periodic texture energy and reflected-profile correlation. Head scale comes from an isotropic per-view registration. Visible facial landmark residuals and occluded features are reported separately. An operator can record corrected observations against the native SHA in `landmark-corrections.json`. Copy `visual-inspection.template.json` to `visual-inspection.json`, record each observation against the displayed images, and rerun QA. Hashes bind the review to those exact pictures. Exit status 2 holds a pack for correction.

`workbench tripo-handoff PROJECT SLOT` prepares verified images in `turnaround/tripo-v2/studio-upload/`. Operate Tripo Studio Agentic Canvas directly in Control mode. Wire each image to its named camera input on HD Model and Texture Generation. Connect Segmentation after texturing for a parted result. Reopen the saved graph to check its wires and record the actual settings and native GLB at ingest. The optional clean-head three-view bundle keeps front, right and back. Bundle preparation and ingest run offline.

Use `workbench tripo-ingest-batch PROJECT INBOX_MANIFEST` after obtaining local GLBs. A manifest has format `tripo-inbox/1` and a `candidates` list. Each entry supplies a relative `file`, `slot`, `generator`, `model` and `settings`; optional fields include `sha256`, `recipe` and `job_id`. Add `--seam-mm DISTANCE` to test coincident vertices on a working copy. `workbench tripo-bakeoff PROJECT SLOT` renders the original materials and neutral clay from five orthographic cameras. Use `--calibration PROJECT_RELATIVE_JSON` to register camera axes and anatomical framing for raw exports with different coordinate systems or extraneous geometry.

For Studio exports, drop the GLBs in `PROJECT/candidates/tripo-v2-inbox/` and run `workbench tripo-bakeoff PROJECT`. Use names such as `head-clean__tripo-h3.5-4view.glb`, `head-haired__tripo-h3.5-4view.glb`, and `head-clean__tripo-h3.5-3view.glb`. An inbox `manifest.json` can declare other filenames and the settings actually used. The command imports the drops, includes existing candidates for their slots, applies the recorded control framing, and writes the review paths.

The H3.5 Preview Ultra triangle target is 5 million. Hy3D 3.6 uses the maximum in fal’s model schema, currently 2 million. For authorized live fal runs install both the `tripo-workflow` and `fal-hy3d` extras. `workbench.tripo_workflow.hy3d.launch` accepts the project, slot, live catalog receipt, and private run directory. It checks the pack hashes, uses the public catalog ID for billing, and consumes one `WORKBENCH_FAL_GRANT` reservation before sending the queue request. Keep each request receipt to recover results with `hy3d.collect`. A queue state of `COMPLETED` can carry an error. Ingest the downloaded GLB only after a successful result.

For a six-view haired-head request, pass `include_obliques=True` to `hy3d.launch`. The approved `front-left.png` and `front-right.png` join the four Studio views as fal’s `left_front` and `right_front`. The request receipt records each file hash and the view assignment.

## Offline scalp strand trials

Use a private directory for each groom. The editor bridge in `python -m workbench.strand_ue_workflow --help` extracts native UE groom strands, builds a binding to a signed LOD0 target, checks its topology and combs the baked fibres. The Blender alternative, `python -m workbench.strand_blender case.json`, measures the registered hair volume and saves editable Geometry Nodes interpolation alongside sampled strands. Both authors write the same four groups in metres.

From the workbench environment with the `metahuman` extra, run the following on a private arm directory. The CPU clearance probe requires a C++17 compiler on PATH. The studio reads the signed floor and writes the neutral, head-turn and speech proof into a separate trial directory.

```
python -m workbench.strand_studio FLOOR TRIAL base
python -m workbench.strand_binding FLOOR/rest.npz TRIAL/A
python -m workbench.strand_clearance TRIAL/A FLOOR/rest.npz TRIAL/native-poses.npz --repair
python -m workbench.strand_clearance TRIAL/A FLOOR/rest.npz TRIAL/native-poses.npz --finish-with-max-trim 0
python -m workbench.strand_lss FLOOR/rest.npz TRIAL/A TRIAL/contract.json
python -m workbench.strand_validate TRIAL/A FLOOR/rest.npz
python -m workbench.strand_studio FLOOR TRIAL prepare --arm A
python -m workbench.strand_studio FLOOR TRIAL photograph --arm A
python -m workbench.strand_studio FLOOR TRIAL contacts --arm A
```

Inspect the repair receipt before accepting a candidate. A positive trim limit explicitly permits removal of that fraction of intersecting fibres per group and records their original indices. The manifest takes the signed DNA hash, LOD ladder, simulation defaults and joint collision capsules from the private contract. `groom.glb` carries the Bureau uint32 attachment attributes. Each standalone `rtxcr/*.gltf` references its adjacent binary and uses the NVIDIA nonindexed line-list layout. Run the Khronos validator on each arm's `rtxcr` directory. Once both arms have matching camera and motion receipts, `python -m workbench.strand_review TRIAL TRIAL/review-case.json` publishes the local comparison with the supplied reference crops and photographic landmarks.


### Offline macro hair authoring

Install the `hair-author` extra, Blender 5.2 and a local C++17 compiler. An authoring case lives under the bound project's `exports/` directory. Use absolute input paths inside that project. Its `case.json` identifies the private LOD0 rest mesh and DNA, the original volume GLB and part, the volume and source registrations, the signed export frame, and the named reference photos. Keep the axis convention and all distances in metres. The projection matrices map head vertices to the original photo pixels.

Run `workbench hair ingest PROJECT`, `decompose`, `fit`, then `inspect`, passing `PROJECT` on each command. The default case is `exports/hair-author-v1/phase1/case.json`. Use `--case` for another export folder. The same operations are available as the project-bound MCP tools `hair_ingest`, `hair_decompose`, `hair_edit`, `hair_fit`, and `hair_inspect`. Decomposition creates the editable `locks.blend` and installs the Hair Author sidebar in the current Blender user's startup folder. Open the scene, edit in the sidebar and sync to the manifest before rerunning fit. Each lock records its full section width and thickness in millimetres, its twist in radians, and its LOD0 triangle binding.

Declarative edits use `workbench hair edit PROJECT --operation JSON`. A bend accepts `{"op":"bend","lock_id":2,"station":15,"delta_mm":[0,1,0]}`. Merge takes `source_ids` and a destination `lock_id`. Split takes original polygon `face_ids`. Reprofile accepts width, thickness, or twist per station. Prune removes a lock. Use `separate-contours` with a measured `lock_id` and `max_branches` to split a solid envelope bridging detached tendrils, then refit. The Veteran gate records its operation and before/after measurements in `section-operations.json`. Add-wisp accepts a traced 3D wire. Rerun fit and inspect after editing. Fit reads face, left, right and back. The editable and original snapshots are `locks.blend` and `locks-original.blend`. Full measured transverse widths stay in the manifest; `profile_clearance_scale` records per-ring seating on the head. Inspect registers the three held-out photographs only after the fit. The review compares their original silhouettes and orientations against the actual fitted guide profiles, including native-pixel differences. Phase 1 ends at this review.


### Phase 2 damp hair and LSS export

Run `workbench hair refine PROJECT` against the approved Phase 1 case. It copies the measured inputs into a sibling `phase2/` directory, separates crown lobes, refines the face-framing wisps, and freezes the guides before evaluating the three held-out cameras. The refinement receipt ties root binding, clearance, flow reversals and per-view improvements to the exact manifest revision. An explicit owner acceptance of a silhouette delta can be recorded in private `guide-acceptance.json` with the frozen revision and the exact accepted per-view deltas. Root, clearance, curvature and orientation checks still apply. The corresponding MCP stages use the same project-bound inputs.

In the private `phase2/stage-settings.json`, supply `studio` (the signed bare Cycles scene), `native_poses` (native turn and speech samples), `groom_contract` (DNA hash, LOD and simulation parameters), and optionally `rim_reference`. Paths resolve inside the character workspace. Once the refinement qualifies, run `workbench hair synthesize PROJECT`, `workbench hair export PROJECT`, and `workbench hair render PROJECT`. Synthesis samples the scalp density and measured lock profiles, seats the finite-radius shafts in the native motion poses, and records three guide weights per render curve. Export reads back the Bureau and RTXCR binary streams. Render uses the calibrated Chiang material, registered photo crops, and fresh native DNA evaluation. Open `phase2/review.html` for local inspection or `phase2/review-shareable.html` for the self-contained WebP gallery.
