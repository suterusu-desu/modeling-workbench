# Modeling Workbench

Offline Blender authoring, measurement, and local visual review for 3D characters and assets.

Each project lives in its own private directory outside this repository. Art, renders, proprietary engine assets, and API credentials never belong in the checkout.

## Capabilities

| Area | What it does |
| --- | --- |
| **Ingest & review** | Import GLB/FBX into isolated headless Blender, measure actual topology/UVs/materials/rig weights, and inspect candidates side-by-side in a local browser board (`workbench review`). |
| **Turnarounds & assembly** | Manage multi-view reference packs, slot-based `body` / `head` / `garment` candidates, proportion fitting, pose captures, overlays, and mesh-intersection checks. |
| **Realistic human faces** | Evaluate MetaHuman head DNA via MIT OpenRigLogic, bake 4K PBR maps, and verify gaze, blink closure, wrinkles, and dialogue motion (`workbench/metahuman/`). |
| **Strand hair & LSS** | Author, fit, and validate 3D scalp and facial-hair strand grooms in Blender with root-binding, motion clearance probes, and line-list (`rtxcr/*.gltf`) export (`workbench/hair_author/`). |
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
| `hair-author` | Macro hair decomposition, strand fitting, and LSS export |
| `hair-engine` | Full-head 3D clay fitting, continuous native scalp follicles, multi-tier wet locks, CPU Warp rods and editable Blender curves |
| `tripo-workflow` | Multi-view reference pack normalization, QA, and multi-candidate bake-offs |
| `likeness` | Offline perceptual, landmark, and multi-view silhouette scoring |
| `marigold-iid` | Optional local Marigold-IID-Appearance v1.1 albedo/roughness estimation |
| `motion` | Facial performance import (Audio2Face CSV/JSON, MediaPipe video tracking) |
| `sculpt`, `lowpoly`, `blockout`, `multiview` | Bundled authoring skills under `workbench/skills/` |
| `test` | `pytest` and test fixtures |

## Development

Run `workbench hair-engine <private-case-directory> all` with `"mode": "full-head-3d"` in the private `case.json`. The `register` stage deforms the original clay triangles in a shared 3D field from all six locked silhouettes and their native head depths. The `geometry` stage seeds actual scalp triangles, traces a volumetric flow from the part through the crown and nape, settles three strand layers, and checks five native poses. The `studio` and `review` stages produce the CPU Cycles portraits, native opacity measurements, `full-head.blend`, Bureau LSS and standalone RTXCR line lists. Each stage can run individually.

For a shared card-and-strand rig, run `python -m workbench.hair_engine.layered_trial initialize <bound-character-case> <new-directory>`, then `workbench hair-engine <new-directory> all`. The character case provides the LOD0, facial groom, anatomical part, scalp perimeter, registered cameras and native poses. Four editable quad-strip layers drive both the atlas-mapped cards and follicle-bound fibres. The CPU studio measures each against the original turnaround. The private `review-recipe.json` specifies native crop rectangles and the selected Cycles hair model. Edits to the strips in Blender propagate to the fibre families. Transfer saved strip edits through `python -m workbench.hair_engine.ribbon_edit <source-case> <edited.blend> <new-directory>` and requalify that directory before export. A character with its own prepared Blender actor can supply `actor_scene` and `dna_file` in its case.

The full-head case supplies `floor` and `face` releases, `haired` photo pack, `cage`, `rigid_registration`, `camera_file`, `dna_sha256`, `roll_sha256` and `optical_calibration`. Supply the ordered 3D scalp perimeter and front-to-crown part as `perimeter_m` and `part_m` in the registered head frame. Set `optical_fit` to record per-class measured adjustments. The locked source geometry and photographs stay in the private workspace.

Saved two-patch cases remain readable by the same command through their `patches` declaration.

```sh
python -m pytest
uv build
```

Blender-backed tests run automatically when a supported Blender executable is available.

## Documentation & License

- [CLI & workflow reference](docs/REFERENCE.md) — subcommands, provider boundaries, facial DNA, strand grooming, and reversible trials
- [Operator skill manual](workbench/SKILL.md) — lane routing and inspection gates for agent workflows
- [LICENSE](LICENSE) — MIT License ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for vendored MIT skills)
