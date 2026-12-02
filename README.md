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
| `hair-engine` | Two-patch scalp proof with native clay sections, geodesic hairline populations, Warp rods and three editable Blender curve layers |
| `tripo-workflow` | Multi-view reference pack normalization, QA, and multi-candidate bake-offs |
| `likeness` | Offline perceptual, landmark, and multi-view silhouette scoring |
| `marigold-iid` | Optional local Marigold-IID-Appearance v1.1 albedo/roughness estimation |
| `motion` | Facial performance import (Audio2Face CSV/JSON, MediaPipe video tracking) |
| `sculpt`, `lowpoly`, `blockout`, `multiview` | Bundled authoring skills under `workbench/skills/` |
| `test` | `pytest` and test fixtures |

## Development

Run `workbench hair-engine <private-case-directory> all` to build the two-patch proof from the local `case.json`. The case supplies the locked LOD0, the registered clay donor, the photographic camera packet, the hairline and section traces, and a measured optical swatch. The output includes `two-patch.blend`, a Bureau LSS asset, standalone RTXCR line lists and `review.html`. The `register`, `geometry`, `studio` and `review` stages are individually repeatable. Use `--device cpu` to reserve the GPU for another job.

To compare a refinement, set `previous_proof` to the frozen bundle and declare an `audit_box` in native photo pixels for each patch. The review measures first-hit layer coverage against the same crop and checks the wet optical classes in a separate Cycles render. A rear patch can declare `secondary_from` after its primary traces and `secondary_trace` with `box`, `spacing_px` and `overlap_px` to derive overlapping nape locks from the photographed edge.

```sh
python -m pytest
uv build
```

Blender-backed tests run automatically when a supported Blender executable is available.

## Documentation & License

- [CLI & workflow reference](docs/REFERENCE.md) — subcommands, provider boundaries, facial DNA, strand grooming, and reversible trials
- [Operator skill manual](workbench/SKILL.md) — lane routing and inspection gates for agent workflows
- [LICENSE](LICENSE) — MIT License ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for vendored MIT skills)
