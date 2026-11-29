# Vendored authoring skills

Gökay Aydoğan (gokayfem) published these four toolchains under the MIT license. Each installed skill carries the upstream copyright notice, permission text and `CREDITS.md`. The licenses of external models, weights and services are separate. This package distributes the skill code and manuals.

| Skill | Upstream revision |
| --- | --- |
| image-to-sculpt | [454381c13f2506b12d392e9286a8d32fc9549566](https://github.com/gokayfem/image-to-sculpt/tree/454381c13f2506b12d392e9286a8d32fc9549566) |
| blockout-to-real | [ac82c32b00b56d6221a08796176cd8036694e123](https://github.com/gokayfem/blockout-to-real/tree/ac82c32b00b56d6221a08796176cd8036694e123) |
| multiview-to-real | [4885e248aa58f425eba88309b14176524a4ec3ef](https://github.com/gokayfem/multiview-to-real/tree/4885e248aa58f425eba88309b14176524a4ec3ef) |
| image-to-lowpoly | [6c359e15de5ca825cb4bc36e5be05840c52c83d2](https://github.com/gokayfem/image-to-lowpoly/tree/6c359e15de5ca825cb4bc36e5be05840c52c83d2) |

## Workbench adaptations

- Each lane lives under `workbench/skills`. Small contract and acceptance templates used by case creation and scoring live under the lane’s `references/templates`. The launcher binds the project, Python interpreter, UTF-8 environment and Blender executable.
- The three fal-capable lanes use the Workbench key boundary. Every submission reserves one call from the explicit invocation budget, including uncertain or failed submissions. The sculpt prompt-only helper uses the same boundary. Blockout defaults to a single submission attempt.
- Fixed-camera and multiview stages use Python file I/O with OpenCV’s native in-memory codecs for Unicode paths, including floating-point EXRs. Their extras select OpenCV 4.x because the tested Windows 5.1 wheel omits OpenEXR. Blockout propagates Blender Python exceptions as failed stages and copies its temporary detail maps on Windows-compatible filesystems.
- The low-poly GPU lock uses a kernel byte-range lock on Windows and flock on POSIX. New cases can define region, material and landmark labels in `contract/vocabulary.json`. The optional `validate_variant --exact-budget` check requires equality across the four native counts.
