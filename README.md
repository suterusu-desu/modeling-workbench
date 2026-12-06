# Modeling Workbench

Offline Blender authoring, measurement, and local visual review for 3D characters and assets.

Each project lives in its own private directory outside this repository. Art, renders, proprietary engine assets, and API credentials never belong in the checkout.

## Capabilities

| Area | What it does |
| --- | --- |
| **Ingest & review** | Import GLB/FBX into isolated headless Blender, measure actual topology/UVs/materials/rig weights, and inspect candidates side-by-side in a local browser board (`workbench review`). |
| **Turnarounds & assembly** | Manage multi-view reference packs, slot-based `body` / `head` / `garment` candidates, proportion fitting, pose captures, overlays, and mesh-intersection checks. |
| **Realistic human faces** | Evaluate MetaHuman head DNA via MIT OpenRigLogic, bake 4K PBR maps, and verify gaze, blink closure, wrinkles, and dialogue motion (`workbench/metahuman/`). |
| **Sculpted scalp hair** | Trace follicles through an aligned shell with `workbench hair-from-shell`, fit four calibrated views with `workbench hair-refine-4view`, and export validated `bureau.groom/1` strands. |
| **Imported scalp and facial hair** | Import artist-authored cards and grooms, shape them on a private actor, verify five poses, and deploy card meshes and bound strands with `workbench hero-hair`. |
| **Authoring skills** | Bundled MIT workflows for `image-to-sculpt`, `image-to-lowpoly`, `blockout-to-real`, and `multiview-to-real` (`workbench skill`). |
| **MCP server** | Workspace-bound stdio server exposing inspection, editing, and skill tools to local agents (`workbench-mcp`). |

## Requirements

- **Python 3.12+**
- **Blender 5.x** (set `MODELING_BLENDER` if auto-discovery picks another executable)
- Optional: a **C++17 compiler on `PATH`** for the native strand clearance probe

## Quick Start

```powershell
uv venv --python 3.12
uv pip install -e ".[test]"

workbench doctor
workbench init ./my-character
workbench ingest ./my-character ./model.glb --label "Candidate A"
workbench inspect ./my-character
workbench review ./my-character
```

On Windows without activating the virtual environment, call `.\.venv\Scripts\workbench.exe`. `workbench review` opens a local loopback board in your browser (`Ctrl+C` to stop).

To expose a project over stdio MCP:

```sh
workbench-mcp ./my-character
```

## Optional Extras

Install only what your workflow needs (`uv pip install -e ".[extra]"`):

| Extra | Purpose |
| --- | --- |
| `metahuman` | MetaHuman DNA evaluation, wrinkle/skin transfer, and motion reels |
| `hair-import` | Canonical artist hair import, editable fit, CPU clearance and deployment |
| `hair-author` | Retained macro-lock research, strand measurements and editing utilities |
| `hair-engine` | Legacy procedural scalp research and archived case replay |
| `tripo-workflow` | Multi-view reference pack normalization, QA, and multi-candidate bake-offs |
| `likeness` | Offline perceptual, landmark, and multi-view silhouette scoring |
| `marigold-iid` | Optional local Marigold-IID-Appearance v1.1 albedo/roughness estimation |
| `motion` | Facial performance import (Audio2Face CSV/JSON, MediaPipe video tracking) |
| `sculpt`, `lowpoly`, `blockout`, `multiview` | Bundled authoring skills under `workbench/skills/` |
| `test` | `pytest` and test fixtures |

## Export a private Bureau DNA hero

Run `workbench export-hero /private/character/export-case.json --threads 2` with Blender 5.2, local OpenRigLogic Python bindings, the `metahuman` extra, Rust and a Bureau checkout supporting pack-directory inspection. The exporter reads the actual head and body DNA, registers the approved scene, gathers its packed face textures, and writes the native headless skinned body, hair cards, paired bound groom, face and rig declarations. Before admission, it runs exact CPU mesh intersection, flipped-winding, and topology QA (`reports/mesh-qa.json`); pass `--strict-qa` (or set `"strict_qa": true` in the case JSON) to fail publication whenever defects exceed configured thresholds. It runs Bureau's own `hero_inspect` on the model and the finished pack before publication. Pass the **directory** to inspect a DNA hero. The raw GLB inspection uses the ARKit mesh contract.

Use `format = workbench.hero-export/1` in the private JSON case. Supply `name`, `slug`, `mass_kg`, `radius_m`, `head_sha256`, `body_sha256` and `creator_version` (the MetaHuman Creator plugin’s `VersionName`). Paths resolve beside the case. Set `project`, `locked` (signed hero-hair directory), `head_dna`, `body_dna`, `dcc` (native Maps and Masks), `lookdev`, `material_graph` (exported wrinkle functions and mask array), `bindings`, `consumer` (Bureau checkout), `cache` and `output`. Supply `build_wrapper` for a coordinated Bureau checkout. Optional `control_map` supplies an extracted private ARKit mapping. Otherwise the exporter reads the checked-out Bureau table and verifies the target controls against the DNA.

For wardrobe preparation, supply `poncho` and `prep` together. The exporter verifies both four-view reference packs and writes the garment and collar requirements. When the fitted outfit is available, set `dressed_model` to the private headless GLB containing the signed cards and the same native skeleton. The published pack carries the source hashes, geometric measurements and exact loader output in `reports/`.

## Canonical realistic hair

Start every realistic hero with UE 5.8 MetaHuman hair cards and their paired strand groom, or a matching artist-authored asset licensed for the project. The importer accepts FBX, GLB/glTF, native Blender card meshes and hair curves (including BGEN exports), and Alembic curves. For facial hair, import the artist's moustache, beard and stubble and trim them against matched photographs. Full hero scalp synthesis from scratch is deprecated. Keep MetaHuman exports, commercial and CC0 packs, textures, editable scenes and deliveries in the private character project outside Git. Process these assets locally.

Install `.[hair-import]` and make Blender 5.2 and a C++17 compiler available. Use one private recipe per actor and revision.

```sh
workbench hero-hair import /private/character/hair/case.json
workbench hero-hair edit   /private/character/hair/case.json
workbench hero-hair verify /private/character/hair/case.json
workbench hero-hair export /private/character/hair/case.json
workbench hero-hair review /private/character/hair/case.json
```

The editable scene retains the original cards and follicles. Shape the part, fringe, length and ear tuck with Blender controls, then re-run verification after a manual edit. Export reads the qualified geometry back from Blender and checks the deployed card tangents and strand line lists. The review places the artist import and the delivery alongside the reference at six fixed cameras. See the [recipe fields and outputs](docs/REFERENCE.md#realistic-artist-hair) for the native wardrobe and photo-trim entry points.

## Development

The procedural `hair-engine` and `hair synthesize` commands remain available for replaying research cases. Shared binding, clearance, optical and LSS tools remain in use by the artist workflow.

```sh
python -m pytest
uv build
```

Blender-backed tests run automatically when a supported Blender executable is available.

## Documentation & License

- [CLI & workflow reference](docs/REFERENCE.md) — subcommands, provider boundaries, facial DNA, strand grooming, and reversible trials
- [Garment simulation integration & prune plan](docs/GARMENT-SIM-PRUNE-PLAN.md) — D90/D94 Gate 6 `NeDO` (`zhojyu/nedo`) unified cloth/deformable boundary and legacy prune matrix (retiring `BS-Cloth` & `Untangling26`)
- [Operator skill manual](workbench/SKILL.md) — lane routing and inspection gates for agent workflows
- [LICENSE](LICENSE) — MIT License ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for vendored MIT skills)
