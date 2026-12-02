"""Local prototype runner. The private case declares the sources and patch traces."""

import ast
import importlib.metadata
from pathlib import Path
import shutil
import subprocess


def available_device():
    smi = shutil.which("nvidia-smi")
    if not smi:
        return "cpu"

    def query(args):
        return subprocess.run(
            [smi, args, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=6,
        ).stdout

    try:
        apps = query("--query-compute-apps=process_name").lower()
        utilization = int(query("--query-gpu=utilization.gpu").splitlines()[0])
    except (ValueError, IndexError, OSError, subprocess.SubprocessError):
        return "cpu"
    if utilization >= 30 or any(
        x in apps for x in ("bureau", "sandbox.exe", "nsight", "nsys", "renderdoc")
    ):
        return "cpu"
    return "gpu"


def provenance(root):
    from ..strand_lss import json_file
    from ..trials import fingerprint

    sources = sorted(Path(__file__).parent.glob("*.py"))
    imports = set()
    for f in sources:
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imports.update(n.name.split(".")[0] for n in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imports.add(node.module.split(".")[0])
    excluded = {
        "nvdiffrast",
        "geomhair",
        "neuralhaircut",
        "haar",
        "hairgs",
        "hairstep",
        "difflocks",
        "gaussianhaircut",
    }
    if excluded.intersection(k.lower() for k in imports):
        raise ValueError("Unapproved research dependency")
    packages = {}
    for package, license_id in (
        ("numpy", "BSD-3-Clause"),
        ("scipy", "BSD-3-Clause"),
        ("opencv-python-headless", "Apache-2.0"),
        ("warp-lang", "Apache-2.0"),
    ):
        dist = importlib.metadata.metadata(package)
        packages[package] = {
            "version": dist["Version"],
            "upstream_project_license": license_id,
            "installed_license_expression": dist.get("License-Expression"),
            "redistributed": False,
        }
    json_file(
        root / "provenance.json",
        dict(
            authored_engine_license="MIT",
            source_sha256={f.name: fingerprint(f) for f in sources},
            external_authoring_tools=packages,
            private_inputs="Owner-supplied photographs, clay geometry, approved LOD0 and facial groom. No external scalp groom or model weights.",
            packaging="Source only. Installed host wheels, Blender, native rig runtime, driver libraries and private geometry are separate from the engine distribution.",
            local_import_roots=sorted(imports),
            forbidden_imports=[],
        ),
    )


def run(root, stage, device="auto"):
    root = Path(root).resolve(strict=True)
    from ..trials import run_native
    from .registration import register, case, read

    architecture = read(root / "case.json").get("mode")
    if architecture == "layered-guide-curves":
        from .layered_trial import run_layered

        return run_layered(root, stage)
    if architecture == "full-head-3d":
        return full_head(root, stage)
    from .sections import measure
    from .fibres import expand
    from .rods import settle
    from .exchange import encode
    from .quality import geometry
    from .review import publish

    cfg = case(root)

    def mode():
        return "cpu" if device == "cpu" else available_device()

    if stage in ("all", "register"):
        register(root)
    if stage in ("all", "geometry"):
        measure(root)
        expand(root)
        settle(root, "cuda:0" if mode() == "gpu" else "cpu")
        encode(root)
        geometry(root)
    if stage in ("all", "studio"):
        run_native(
            None,
            "from workbench.hair_engine.studio import prepare;prepare(sys.argv[-1])",
            [root],
            timeout=260,
        )
        run_native(
            root / "two-patch.blend",
            "from workbench.hair_engine.studio import verify_native;verify_native(sys.argv[-1])",
            [root],
            timeout=120,
        )
        run_native(
            root / "two-patch.blend",
            "from workbench.hair_engine.studio import render;render(sys.argv[-2],sys.argv[-1],('matte','settled','repeat','clay','sections','expanded'))",
            [root, mode()],
            timeout=1500,
            threads=12,
            progress_dir=root / "renders",
            stall_timeout=220,
        )
        if "previous_proof" in cfg:
            from ..trials import fingerprint
            from .registration import read

            for scene, target in (
                (Path(cfg["previous_proof"]), root / "control-mattes"),
                (root, root / "layer-mattes"),
            ):
                cache = target / "capture.json"
                receipt = read(cache) if cache.is_file() else {}
                if (
                    receipt.get("samples") == 384
                    and receipt.get("blend") == fingerprint(scene / "two-patch.blend")
                    and (scene != root or receipt.get("rendered_wet_class_parity"))
                    and all(
                        (target / (k + "-layers.npy")).is_file()
                        and receipt.get("weights_sha256", {}).get(k)
                        == fingerprint(target / (k + "-layers.npy"))
                        for k in cfg["patches"]
                    )
                ):
                    continue
                run_native(
                    scene / "two-patch.blend",
                    "from workbench.hair_engine.studio import layer_visibility;layer_visibility(*sys.argv[-2:])",
                    [scene, target],
                    timeout=240,
                    threads=12,
                )
    if stage in ("all", "review"):
        provenance(root)
        receipt = publish(root)
        return {
            "passed": receipt["passed"],
            "checks": receipt["checks"],
            "review": str(root / "review.html"),
        }
    return {"stage": stage, "output": str(root)}


def full_head(root, stage):
    from ..trials import run_native
    from .volume import fit_shell
    from .hierarchy import author
    from .full_motion import settle_full
    from .exchange import encode

    if stage in ("register", "all"):
        fit_shell(root)
    if stage in ("geometry", "all"):
        author(root)
        run_native(
            None,
            "from workbench.hair_engine.full_studio import tilt;tilt(sys.argv[-1])",
            [root],
            timeout=180,
        )
        settle_full(root)
        encode(root)
    if stage in ("studio", "all"):
        run_native(
            None,
            "from workbench.hair_engine.studio import prepare;prepare(sys.argv[-1])",
            [root],
            timeout=320,
            threads=12,
        )
        scene = root / "full-head.blend"
        run_native(
            scene,
            "from workbench.hair_engine.studio import verify_native;verify_native(sys.argv[-1])",
            [root],
            timeout=180,
        )
        for mode in ("matte", "renders"):
            run_native(
                scene,
                "from workbench.hair_engine.full_studio import render;render(*sys.argv[-2:])",
                [root, mode],
                timeout=4500,
                threads=16,
                progress_dir=root / mode,
                stall_timeout=650,
            )
        run_native(
            scene,
            "from workbench.hair_engine.studio import layer_visibility;layer_visibility(*sys.argv[-2:])",
            [root, root / "optical-visibility"],
            timeout=480,
            threads=12,
            progress_dir=root / "optical-visibility",
            stall_timeout=120,
        )
    if stage in ("review", "all"):
        from .full_review import publish

        provenance(root)
        return publish(root)
    return {"stage": stage, "output": str(root)}
