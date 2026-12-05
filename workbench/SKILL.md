---
name: modeling-workbench
description: Ingest a local Studio GLB or FBX, build an eight-view concept turnaround, and inspect Blender geometry, materials and poses in a private v2 authoring workspace.
---

# Modeling Workbench

## Authoring Lane Routing Table

| Input and intended deliverable | Lane | Evidence for review |
| --- | --- | --- |
| `realistic-human` face or head | `workbench/metahuman/` | Canonical UE 5.8 DNA, direct 4K transfer, matched-camera diff and standalone replay |
| Aligned sculpted scalp hair shell | `hair-from-shell` followed by `hair-refine-4view` | Native root and swept-clearance readback, four-view convergence and separate real-hero photography |
| Imported scalp or facial hair | `workbench hero-hair` on privately imported artist cards or curves | Editable fit, photographic trim, CPU six-view comparisons, five-pose clearance and deployment readback |
| Single image of a prop, garment, poncho or stylized creature | [image-to-sculpt](skills/image-to-sculpt/SKILL.md) | Registered views, recorded sculpt steps, held-out silhouette and map residuals |
| Single image to an exact triangle-budget mesh, proxy or LOD | [image-to-lowpoly](skills/image-to-lowpoly/SKILL.md) | Silhouette against the input and four agreeing counts from mesh JSON, evaluated Blender geometry, reimported GLB and parsed GLB |
| Greybox with a fixed lookdev camera | [blockout-to-real](skills/blockout-to-real/SKILL.md) | Projected PBR maps, fitted lights, object-level residuals and a relight |
| Walkable greybox with multiple cameras | [multiview-to-real](skills/multiview-to-real/SKILL.md) | Calibrated views, cross-view coverage, held-out camera and relit PBR scene |

**Epic / NoAI source boundary.** Neural inference, fal, Marigold, MoGe and image-edit tools may process only our original concept art, our own greybox scenes, or our non-MetaHuman Tripo/Blender meshes and their renders. Never supply MetaHuman DNA renders, Epic MetaHuman assets or derivatives to any of those tools, including local inference. Check the actual source provenance before conditioning. Renaming an image does not change its origin.

Run `workbench skill list` or `workbench skill info NAME` to locate the pinned manual and its references. Install the desired optional extra (`sculpt`, `lowpoly`, `blockout`, or `multiview`), adding `marigold-iid` for optional local Marigold-IID-Appearance v1.1. The case and all asset arguments below are relative to the initialized project. The low-poly `new` command seeds an editable label vocabulary and material palette. Set the subject’s camera, landmarks, budgets and materials before fitting. The upstream quadruped proxy, head kit and worked timings are subject-specific.

```console
workbench skill run image-to-sculpt PROJECT edits/prop new --input concepts/prop.png
workbench skill run image-to-lowpoly PROJECT edits/lod new --input concepts/prop.png
workbench skill run image-to-lowpoly PROJECT edits/lod validate_variant --mesh edits/lod/variants/mesh.json --exact-budget
workbench skill run blockout-to-real PROJECT edits/fixed new --input concepts/room.json
workbench skill run multiview-to-real PROJECT edits/room new --input concepts/room.json --generator mock
workbench skill run multiview-to-real PROJECT edits/room run --to generate --generator mock
```

The project-bound MCP equivalents are `skill_list`, `skill_info` and `skill_run`. For `skill_run`, pass the native stage and options as separate entries in `arguments`. Offline runs strip fal credentials. For an owner-authorized paid run, put `--authorize-fal --max-calls N --source-origin original-art|own-greybox|non-metahuman-mesh` before the skill name and provide `FAL_KEY` through the environment or an explicit local `--key-file`. The hard cap counts attempted submissions in that invocation, including failures. Upstream case caps and estimated-dollar checks also apply where provided. A call cap is separate from the provider’s final dollar charge.

### Measurement lessons

- Search camera pose against the actual generated pixels. Left/right swaps and inaccurate requested angles can fit the wrong silhouette. Compare outlines and normals, then exclude inconsistent views before carving.
- Reserve at least one untouched validation camera before target generation and fitting. Check the held-out silhouette, parallax and disoccluded surfaces before approving the scene.
- Read the dimensions of the returned image. Check the model’s total pixel cap and panel seams before using a grid. Recalibrate a fixed-camera render if the returned size changes.
- Inspect roughness against lighting, silhouettes and cast shadows. Move the light to identify baked illumination. For a low-poly mesh, compare the measured result with ordinary decimation at the same budget and disclose buried triangles.

## Art Director Stop-the-Line Rule

**Mandatory for every image inspected during authoring. Stop stage advancement on any visible defect and finish listing every defect in the current inspection.** At every reference, raw export, assembly, and Gate 3 inspection, open the original image at 1:1. Pan across the entire image and inspect the full silhouette as well. For a model, render native close-ups of the front, both sides and back. Inspect isolated skin, hair, eyes and garment interiors as appropriate. A downsampled contact sheet serves only as navigation.

Start the private project review record with every visible defect, its view and its precise location. When a region is occluded or the available pixels cannot resolve it, record that inspection as pending. Record surface resolution separately by following the face primitive’s material to its embedded base-color and normal image. Pixel dimensions, source provenance and render observations are separate evidence. Inspect for speckles, black triangles, shards, shell poke-through, torn flaps, enlarged low-resolution inputs, undersized facial maps, baked hair shadows, dead or clipped eyes, misshapen ears, fused locks, seam gaps, and any other visible defect. Preserve natural photographic pores, freckles, beard stubble and shaved-scalp microtexture under fitted hair. Open a hold for an identifiable failure such as broken geometry, black flecks, smeared hair, upscaled blur, insufficient facial maps, dead or clipped eyes, or a torn seam. When the owner resolves an appearance question at native resolution, record the decision against those exact inputs.

A visible defect blocks advancement of the affected asset. Preserve the original and the failed evidence, trace the defect to the image, generation, mesh, texture, fit or lighting that introduced it, and repair that source. Downstream scripts, shader overrides, denoising, texture enlargement or flattering camera angles must never conceal defective geometry or insufficient source texture detail. Reinspect the same region at the same scale and under the same light before advancing. Preserve accepted independent assets. Weight counts, morph counts, intersection tests and passing builds do not release an art hold. Show a failed candidate only when explicitly identified as diagnostic evidence. Gate 3 readiness requires defensible AAA game hero quality for the face, eyes, hair, seam and garment silhouette in close-up and motion. Owner acceptance stays separate.

**Bare head production.** Generate four separately rendered native square images of at least 1024 pixels per side, all anchored to the same approved identity and dry front portrait. Match crown height, chin and collar crop, orthographic camera height, neutral light and dry complexion. Expose brows, eyelids, ears, cheeks and the entire scalp. Preserve facial hair belonging to the design. Record original file dimensions and generation provenance. A crop enlarged from a body turnaround or a subdivided low-resolution sheet fails this requirement.

Run these four individual images through one unsegmented H3.5 Preview Ultra bare-bust generation with 4K PBR. Inspect the actual face primitive and its material in the untouched GLB. Require a native 4096 × 4096 base-color image and a normal map at least 2048 × 2048. Keep the original export and its inspection. A 4K badge, an unrelated material, a resized low-resolution image, and a texture bake from insufficient source detail do not qualify the skin. Fit the separately inspected sculpted hair to this bare head, clean the inside boundary, and parent it to the head joint. Check the hairline, temples, ear clearance and cheek in profile before fitting the seamless neutral. Match the natural skull, ears and neck to the master.

Run `workbench doctor` and `workbench init PROJECT` outside the source checkout. Use a self-contained export and keep the original. Native work runs in isolated, headless Blender on CPU. Use `workbench-mcp PROJECT` for a workspace-bound stdio connection.

## Facial authoring by character style

For an in-place shaved-reference edit, run `python -m workbench.tripo_workflow.source_overlay CASE.json` before a Studio submission. The private case pins the source and edit PNG hashes for each view, identifies inspected source pixels to preserve, and supplies independent native-pixel feature stations and skin patches. Frontal framing can use a single registered camera similarity. Profile observations include mirrored source landmarks and separately annotated chin traces. Inspect the native pairs, overlay, contours, and fixed 4× RGB difference in `review.html`. An unresolved correspondence remains open in `gate.json`. A trace through dense facial hair is an estimate of the skin edge.

Use MetaHuman Character and its exported head DNA for every `realistic-human` face. The native MIT OpenRigLogic runtime evaluates the joint, corrective shape and animated material channels. Keep character inputs, engine bindings, textures, grooms, and review receipts in the private project. Preserve the original 4K scan for registration and matched-camera comparison.

Import the measured head into Unreal, track and inspect the Identity, conform the Character with its eyes and teeth, rig with joints and blendshapes, and export the DCC package. The Python operations live in `workbench.metahuman.ue_bridge`. Run `workbench metahuman PROJECT path/to/head.dna --bindings BINDINGS --output exports/rig-check` or call the project-bound `metahuman_evaluate` tool to reopen the DNA in Blender. DNA and output paths are relative to PROJECT. Inspect the regional distances, texture transfer, eyes at rest and through closure, and moving expressions against the approved source.

For a new scan, keep the Identity capture, tracked curves, solved template and DCC package in a sibling of the approved comparison. Bind the source mesh and its SHA-256, native bindings, reference receipt and floor in that sibling's `pass.json`. Run `workbench metahuman-scan PROJECT path/to/pass.json STAGE` in the order `fit`, `transfer`, `materials`, `probe`, `render`, `review`. The fit reopens the serialized DNA for the five poses and the blink sweep. The review compares the photographic inputs, winning scan and previous head under the same portrait framing.

Install the `metahuman` extra. Run `workbench metahuman-canonical PROJECT CASE.json` or the project-bound `metahuman_canonical(specification)`. Both use the direct 4K recipe by default. Its authoring inputs are the solved Identity, inspected landmark registration, calibrated showcase, observed cage archive and synchronized dialogue. Each character supplies its own measurements in the common metric frame.

The case binds `character`, `pilot`, `showcase`, `region_archive`, `output` (a new child of the pilot), `appearance` (its private appearance folder), `dna_name`, `bindings`, `native_python`, and `review_filename`. Set `ue.engine` to the UE 5.8 installation, `ue.project` to the project-relative .uproject, and `ue.identity` and `ue.character` to asset paths in the same content folder. Bind the measured `feature_fit`, `identity_measurements.iris` camera seeds and `autopsy` regions. Measure these on the current character's registered cage. The command conforms the Character, requests joints and blendshapes, obtains 4K texture sources and exports DCC. It bakes cage and gaze corrections into the DNA, measures the local upper hood and mouth seal, commits the native sculpt on a duplicate and verifies the standalone result. The direct shader uses the cage PBR and the native WM1–3 and CM1–3 wrinkle families. The neutral camera visibility guard protects exposed skin across the hood, lip and ear fill domains.

Keep any hair candidate in a separate sibling output. Bind `groom_floor`, `approved_dna_sha256`, `appearance_baseline` and `facial_hair` (measured relief archive, approved fiber reference, original registered photo views and anatomical support polygons). Reuse the signed floor's DNA, maps and pose track. Open the fixed-camera portraits, native eye and moving mouth macros, split and 4× difference before promoting a groom. A single regressed view beyond measured repeat noise or insufficient lit mustache contrast holds the approved floor. The motion witness uses 375 native frames and an independent standalone replay. The attachment includes the affine triangle coefficients, 24-byte tangent-frame surface bindings, and position and radius streams in metres.

### Never-Repeat Failure Modes

- Preserve smooth skull, cheek and nostril geometry. Fitting vertices to 2D silhouette contours introduced crown bumps and nostril lumps.
- Transfer the untouched scan PBR directly. Blending skin repaints from separate ImageGen prompts caused burnt-orange complexions and green cheek patches.
- Limit under-hair correction to measured root relief with a byte-identical border. Hard-edged procedural erasure left pale patches and brow halos.
- Retain the wide feathered cheek-to-jaw footprint and straight brow taper. Narrow sideburns produced a chin strap. Thick, elevated brow fibers read as arched ink strokes.
- Judge every proposed change with the center-nose split and fixed 4× RGB difference against the untouched cage. Keep the approved floor whenever portrait likeness regresses.

Use the general Blender bone and shape-key workflow for stylized, creature and non-human characters. Import the authored rig, inspect its weights and shape keys, then use pose, face-motion, assemble, and the Gate 3 review tools. Historical trials are retained in their private projects.

**Concept-locked materials.** Install the `concept-lock` extra. Run `workbench concept-lock PROJECT CASE.json STAGE` or the project-bound `concept_lock` tool. Use `guides` for front, three-quarter and profile clay, depth, surface-normal and albedo passes. The case takes a project-relative `blend` and mesh `object`, or a read-only MetaHuman `dna`, evaluated neutral `pose` and native `bindings`. Supply the current `albedo`, a separate `output`, orthographic `center` and `width` in scene units. Z is up. Front defaults to +X and `yaw_offset` rotates all five cameras.

Use `requests` with original art from the project turnaround and up to four named output `views`. Each image must match its original `provenance.json` digest keyed by filename stem. Send only the listed original art and prompt to the host image tool once per pending view. All mesh guides stay local for registration and comparison. Inspect the captures. Mark paired anatomical landmarks in `alignment[view]` as normalized top-origin `[[guide_x,guide_y],[capture_x,capture_y]]` pairs. `project` tests visibility and blends low-frequency pigment and finer detail by surface orientation into a 4096-square albedo. The coverage map records unobserved areas. `check` measures coherent color and luminance changes in labeled `regions` polygons, comparing frontal pigment against the most face-on visible capture. Optional `check_images` supplies matched lighting, repeat and prior renders. Inspect the native-size material and hair A/B before rendering motion.

**Starting from Studio.** Run `workbench ingest PROJECT FILE --label NAME`, then `workbench inspect PROJECT` and `workbench review PROJECT`. This path consumes zero OpenAPI credits. With several candidates, select one in review or pass its full `--candidate` ID.

**Starting from a concept.** Run `workbench concept PROJECT IMAGE`. When the owner requests image generation, pass the returned reference and prompt to the Codex image generation tool. Keep four full-body cardinals in the top row and four framing-matched head-and-collar cardinals in the bottom row. For a hero, assemble the review sheet from the eight individual native sources, retain the originals, and run `workbench turnaround PROJECT VIEWS_DIRECTORY`. Open Gate 1, compare the concept, all four body silhouettes and the matching four head views. Regenerate a rejected sheet using the review note.

**Candidate selection.** In Gate 2, scrub the shared orbit across candidates. Check head and full-body silhouette, front/back orientation and seams. For a hero, import each file with its body, head or garment slot. Choose each slot independently. Run `workbench assemble PROJECT fit.json` and check the seam, scale and silhouette on the Assembly & proportion tab. Review actual dimensions in the inspection. Only the user selects the preferred candidate. A Studio-only import can enter here directly.

**Rig, pose and material.** Inspect face counts, UV layers, slot assignments, textures, open edges, floor height, rest bones and deform weights. Render a meaningful bone rotation with `workbench pose PROJECT --rig NAME --bone NAME --axis X --degrees 15`. Refresh Gate 3. Compare pose and imported shape, record visible gaps, and let the user sign off or request changes. A candidate without a rig can retain a change request. Use `view` and `overlay` for a closer look. Keep explicit local edit trials separate from their source.

**Provider boundary.** Paid API jobs require separately authorized OpenAPI credits and an exact published geometry model ID. Keep credentials in the environment or an explicitly supplied local key file. Never include them in prompts, arguments, reports or commits. Recover a submitted task by ID. The Studio H3.5 drop-in is the path for a preview model without a confirmed API ID.

**Bureau export.** Read `workbench export-plan KIND` for the contract. Use `workbench export-hero CASE.json --threads 2` for a private DNA hero. The directory inspection selects the DNA contract and records the live Bureau loader's verdict. Compare the separate physical measurements with the character specification before accepting the asset.

**Reversible expression trials.** Fork the accepted native scene with `trials.begin`. Bind the same stationary anatomy, camera, native polygons and material rows before and after the edit. Use the subject’s registered expression cages. Compare exterior and lining separately, inspect the native clay and shaded macros, and verify the saved controls and geometry through `reopen_poses.verify`. Review aligned photos, posed overlap wires and normal- and slow-speed motion together before retaining a candidate. See [docs/REFERENCE.md](../docs/REFERENCE.md) for the Python entry points.
