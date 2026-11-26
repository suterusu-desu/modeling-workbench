---
name: modeling-workbench
description: Ingest a local Studio GLB or FBX, build an eight-view concept turnaround, and inspect Blender geometry, materials and poses in a private v2 authoring workspace.
---

# Modeling Workbench

Run `workbench doctor` and `workbench init PROJECT` outside the source checkout. Use a self-contained export and keep the original. Native work runs in isolated, headless Blender on CPU. Use `workbench-mcp PROJECT` for a workspace-bound stdio connection.

**Starting from Studio.** Run `workbench ingest PROJECT FILE --label NAME`, then `workbench inspect PROJECT` and `workbench review PROJECT`. This path consumes zero OpenAPI credits. With several candidates, select one in review or pass its full `--candidate` ID.

**Starting from a concept.** Run `workbench concept PROJECT IMAGE`. When the owner requests image generation, pass the returned reference and prompt to the Codex image generation tool. Keep eight equal square cells in the specified 4×2 order. Save its result and run `workbench turnaround PROJECT SHEET.png`. Open Gate 1, compare the concept, all four cardinal silhouettes, the three obliques and the face. Regenerate a rejected sheet using the review note.

**Candidate selection.** In Gate 2, scrub the shared orbit across candidates. Check head and full-body silhouette, front/back orientation and seams. Review actual dimensions in the inspection. Only the user selects the preferred candidate. A Studio-only import can enter here directly.

**Rig, pose and material.** Inspect face counts, UV layers, slot assignments, textures, open edges, floor height, rest bones and deform weights. Render a meaningful bone rotation with `workbench pose PROJECT --rig NAME --bone NAME --axis X --degrees 15`. Refresh Gate 3. Compare pose and imported shape, record visible gaps, and let the user sign off or request changes. A candidate without a rig can retain a change request. Use `view` and `overlay` for a closer look. Keep explicit local edit trials separate from their source.

**Facial fit.** Run `workbench face-test PROJECT`, the workspace-bound `face_test` MCP tool, or **Run CPU face test** in Gate 3. The trial fits the licensed ICT Light template, exports both facial tiers, and renders neutral, blink, gaze, mouth, brow and smile evidence. Inspect the report, the bone-driven blink, baked skin and the source likeness before sign-off. Use the landmark, source mesh, head joint or neck overrides in README.md for unusual scans. Distribute the accompanying ICT license with fitted heads.

**Provider boundary.** Paid API jobs require separately authorized OpenAPI credits and an exact published geometry model ID. Keep credentials in the environment or an explicitly supplied local key file. Never include them in prompts, arguments, reports or commits. Recover a submitted task by ID. The Studio H3.5 drop-in is the path for a preview model without a confirmed API ID.

**Bureau boundary.** Read `workbench export-plan KIND` for the neutral contract. Stop after recording the first real asset's gaps. Phase 2 chooses fixups from that evidence.
