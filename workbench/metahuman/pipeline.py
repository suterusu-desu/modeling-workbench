"""Operate a project-bound canonical LOD0 bake, performance and local review."""

import json
import shutil
import subprocess
from pathlib import Path

from ..trials import run_native
from ..workspace import local


def run(project, specification, stage):
    case = json.loads(local(project, specification).read_text(encoding="utf-8-sig"))
    root = local(project, case["output"])
    showcase = local(project, case["showcase"])
    baseline = local(project, case["pilot"])
    source = local(project, case["source_dna"]).resolve(strict=True)
    archive = local(project, case["region_archive"]).resolve(strict=True)
    bindings = Path(case["bindings"]).resolve(strict=True)
    output = local(root, case["dna_name"])
    if output.resolve() == source or root.resolve() in (
        showcase.resolve(),
        baseline.resolve(),
    ):
        raise ValueError("Use a separate canonical output folder")
    root.mkdir(parents=True, exist_ok=True)
    args = [bindings, output, root]
    if stage == "bake":
        from .cage_groom import sample, clean_footprint
        from .media import dialogue

        # Copy portable inputs when no pre-existing project binding supplies them.
        for folder in ("input", "ue-dcc-export", "lookdev/ue-graphs"):
            dest = root / folder
            if not dest.exists():
                shutil.copytree(showcase / folder, dest)
        for name in [
            "speech.json",
            dialogue(showcase).name,
            "anatomy.json",
            "lookdev/registration.json",
            "lookdev/source-registration.json",
            "lookdev/eyeLeft.png",
            "lookdev/eyeRight.png",
        ]:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(showcase / name, root / name)
        sample(root, archive)
        run_native(
            None,
            "from workbench.metahuman.dna_bake import bake; bake(*sys.argv[-5:])",
            [bindings, source, showcase, root / "observed-cage.npz", output],
            threads=8,
            timeout=900,
        )
        run_native(
            None,
            "from workbench.metahuman.canonical import prepare; b,d,r,a,p,s=sys.argv[-6:];prepare(b,d,r,a,[('Pilot 1',p),('Showcase',s)])",
            [
                *args,
                archive,
                baseline / "poses/neutral.npz",
                showcase / "poses/neutral.npz",
            ],
            threads=8,
            timeout=1200,
        )
        run_native(
            None,
            "from workbench.metahuman.canonical import lash_contacts;lash_contacts(*sys.argv[-4:])",
            [*args, showcase],
            threads=4,
            timeout=120,
        )
        run_native(
            None,
            "from workbench.metahuman.cage_project import project_canonical;project_canonical(*sys.argv[-3:])",
            args,
            threads=8,
            timeout=1800,
        )
        clean_footprint(root)
        if "blink_references" in case:
            from .measure import compare

            references = local(project, case["blink_references"]).resolve(strict=True)
            run_native(
                None,
                "from workbench.metahuman.measure import measure;measure(*sys.argv[-4:])",
                [*args, references],
                threads=4,
                timeout=120,
            )
            compare(root, references)
    elif stage in ("proof", "reel"):
        mode = "canonical-proof" if stage == "proof" else "canonical-motion"
        size, samples = (512, 28) if stage == "proof" else (640, 20)
        run_native(
            None,
            "from workbench.metahuman.lookdev import run; b,d,r,m,w,s=sys.argv[-6:];run(b,d,r,None,mode=m,resolution=int(w),samples=int(s))",
            [*args, mode, size, samples],
            threads=8,
            timeout=3600,
            progress_dir=root / ("frames" if stage == "reel" else "portraits"),
        )
    elif stage == "publish":
        from .movies import movies
        from .canonical_review import publish

        movies(root)
        python = Path(case["native_python"]).resolve(strict=True)
        subprocess.run(
            [
                str(python),
                "-m",
                "workbench.metahuman.replay",
                str(bindings),
                str(output),
                str(root),
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=120,
        )
        return {"review": publish(root, case["character"], output)}
    else:
        raise ValueError("Choose bake, proof, reel or publish")
    return {"stage": stage, "output": str(root), "dna": str(output)}
