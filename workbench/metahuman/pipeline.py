"""Operate a project-bound canonical LOD0 bake, performance and local review."""

import json
import shutil
import subprocess
from pathlib import Path

from ..trials import run_native
from ..workspace import local


def run(project, specification, stage):
    case = json.loads(local(project, specification).read_text(encoding="utf-8-sig"))
    return operate(project, case, stage)


def operate(project, case, stage):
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
    appearance = local(project, case["appearance"]) if case.get("appearance") else None
    if case.get("approved_dna_sha256"):
        import hashlib

        if (
            stage in ("bake", "identity-probe", "identity-solve")
            or hashlib.sha256(output.read_bytes()).hexdigest()
            != case["approved_dna_sha256"]
        ):
            raise ValueError("This material case requires the approved, read-only DNA")
    if (
        stage
        in (
            "groom",
            "skin-check",
            "identity-material",
            "identity-probe",
            "identity-solve",
        )
        and appearance is None
    ):
        raise ValueError(
            "Set a project-relative appearance folder in the canonical case"
        )
    if stage == "identity-solve" and case.get("portrait_constraints"):
        previous = local(project, case["concept_comparison"]["previous"])
        run_native(
            None,
            "from workbench.metahuman.aperture import evaluate;evaluate(*sys.argv[-5:],solve=True)",
            [
                bindings,
                previous / case["dna_name"],
                previous,
                local(project, case["portrait_constraints"]),
                root / "predicted-aperture.json",
            ],
            timeout=120,
        )
        return operate(project, case, "identity-probe")
    if stage == "identity-solve":
        from .identity_fit import solve

        return solve(
            case, root, lambda trial: operate(project, trial, "identity-probe")
        )
    if stage == "identity-material" and case.get("render_calibration"):
        from .portrait_material import calibrate

        return calibrate(project, appearance, case["render_calibration"])
    if stage == "identity-material":
        from .identity_material import prepare

        recipe = case["identity_material"]
        prepare(
            root,
            local(project, recipe["previous"]),
            appearance,
            recipe["diffuse_gain"],
            recipe["iris_gain"],
            recipe.get("scalp"),
        )
        return {"material": str(appearance / "material.json")}
    if stage == "groom":
        from .concept_groom import build

        return build(
            project, json.loads((appearance / "case.json").read_text()), appearance
        )
    if stage == "skin-check":
        run_native(
            None,
            "from workbench.metahuman.concept_groom import verify;verify(*sys.argv[-4:])",
            [*args, appearance],
            threads=4,
            timeout=120,
        )
        for key in ("previous", "current"):
            dest = appearance / key / "skin-check"
            if key == "current" or not (dest / "wince/brow.png").is_file():
                run_native(
                    None,
                    "from workbench.metahuman.lookdev import run;b,d,r,a,e=sys.argv[-5:];run(b,d,r,None,mode='canonical-acting-macros',resolution=640,samples=28,appearance=a or None,evidence=e)",
                    [*args, str(appearance) if key == "current" else "", dest],
                    threads=8,
                    timeout=180,
                )
            if key == "previous" and (dest / "repeat/front.png").is_file():
                continue
            run_native(
                None,
                "from workbench.metahuman.lookdev import run;b,d,r,a,e=sys.argv[-5:];run(b,d,r,None,mode='canonical-skin-check',resolution=640,samples=28,appearance=a or None,evidence=e)",
                [*args, str(appearance) if key == "current" else "", dest],
                threads=8,
                timeout=240,
                progress_dir=dest,
            )
        return {"output": str(appearance), "stage": stage}
    if stage in ("bake", "identity-probe"):
        from .cage_groom import sample, clean_footprint
        from .media import dialogue

        if stage == "bake":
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
        authoring = showcase
        if "neutral_iris_coverage" in case:
            target = float(case["neutral_iris_coverage"])
            if not 0 < target < 1:
                raise ValueError("Iris coverage must be a fraction")
            authoring = root / "authoring"
            for name in (
                "calibration.json",
                "lookdev/registration.json",
                "lookdev/receiver.npy",
            ):
                dest = authoring / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(showcase / name, dest)
            if "portrait_registration" in case:
                calibration = authoring / "calibration.json"
                data = json.loads(calibration.read_text())
                data["portrait_registration"] = case["portrait_registration"]
                calibration.write_text(json.dumps(data, indent=2))
            run_native(
                None,
                "from workbench.metahuman.calibration import rest_aperture; "
                "b,d,r,t=sys.argv[-4:];rest_aperture(b,d,r,float(t))",
                [bindings, source, authoring, target],
                timeout=180,
            )
        constraints = (
            str(local(project, case["portrait_constraints"]))
            if case.get("portrait_constraints")
            else ""
        )
        if stage == "identity-probe":
            probe = root / "fit-probe"
            probe.mkdir(exist_ok=True)
            probe_dna = root / "probe.dna"
            run_native(
                None,
                "from workbench.metahuman.dna_bake import bake;bake(*sys.argv[-6:])",
                [
                    bindings,
                    source,
                    authoring,
                    root / "observed-cage.npz",
                    probe_dna,
                    constraints,
                ],
                threads=8,
                timeout=400,
            )
            run_native(
                None,
                "from workbench.metahuman.lookdev import run;"
                "b,d,r,a,e=sys.argv[-5:];run(b,d,r,None,mode='canonical-identity-probe',"
                "resolution=512,samples=28,appearance=a,evidence=e)",
                [bindings, probe_dna, root, appearance, probe],
                threads=8,
                timeout=150,
            )
            return {"probe": str(probe)}
        sample(root, archive)
        run_native(
            None,
            "from workbench.metahuman.dna_bake import bake; bake(*sys.argv[-6:])",
            [
                bindings,
                source,
                authoring,
                root / "observed-cage.npz",
                output,
                constraints,
            ],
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
            "from workbench.metahuman.lookdev import run; b,d,r,m,w,s,a=sys.argv[-7:];run(b,d,r,None,mode=m,resolution=int(w),samples=int(s),appearance=a or None)",
            [
                *args,
                mode,
                size,
                samples,
                appearance or "",
            ],
            threads=8,
            timeout=3600,
            progress_dir=root / ("frames" if stage == "reel" else "portraits"),
        )
    elif stage == "identity-measure" and "concept_comparison" in case:
        from .portrait_review import measure

        data = case["concept_comparison"]
        run_native(
            None,
            "from workbench.metahuman.concept_groom import verify;verify(*sys.argv[-4:])",
            [*args, appearance],
            threads=4,
            timeout=120,
        )
        previous = local(project, data["previous"])
        for directory, material, label in (
            (previous, local(project, data["previous_appearance"]), "previous"),
            (root, appearance, "repeat"),
        ):
            run_native(
                None,
                "from workbench.metahuman.lookdev import run;b,d,r,a,e=sys.argv[-5:];run(b,d,r,None,mode='canonical-portrait-control',resolution=512,samples=28,appearance=a,evidence=e)",
                [
                    bindings,
                    directory / case["dna_name"],
                    directory,
                    material,
                    root / "meter-controls" / label,
                ],
                threads=8,
                timeout=150,
            )
        for label, directory in (("candidate", root), ("previous", previous)):
            run_native(
                None,
                "from workbench.metahuman.aperture import evaluate;evaluate(*sys.argv[-5:])",
                [
                    bindings,
                    directory / case["dna_name"],
                    directory,
                    local(project, case["portrait_constraints"]),
                    root / (label + "-aperture.json"),
                ],
                timeout=120,
            )
        run_native(
            None,
            "from workbench.metahuman.lid_contacts import compare;compare(*sys.argv[-5:])",
            [*args, previous / case["dna_name"], previous],
            timeout=120,
        )
        return measure(
            project,
            root,
            previous,
            json.loads(local(project, data["registration"]).read_text()),
        )
    elif stage == "identity-measure":
        from .identity_review import measure

        recipe = case["identity_material"]
        refs = root / "references"
        refs.mkdir(exist_ok=True)
        for view in ("front", "left"):
            shutil.copyfile(
                local(project, recipe["concepts"][view]), refs / (view + ".png")
            )
        previous = local(project, recipe["baseline"])
        run_native(
            None,
            "from workbench.metahuman.lid_contacts import compare;compare(*sys.argv[-5:])",
            [*args, previous / case["dna_name"], previous],
            timeout=120,
        )
        return measure(
            root,
            local(project, recipe["baseline"]),
            refs / "front.png",
            case["identity_measurements"],
        )
    elif stage == "publish":
        from .movies import movies
        from .canonical_review import publish

        movies(root, full_slow=bool(case.get("concept_comparison")))
        python = Path(case["native_python"]).resolve(strict=True)

        def verify_at(folder):
            subprocess.run(
                [
                    str(python),
                    "-m",
                    "workbench.metahuman.replay",
                    str(bindings),
                    str(output),
                    str(folder),
                ],
                cwd=Path(__file__).resolve().parents[2],
                check=True,
                timeout=120,
            )

        if case.get("appearance_baseline"):
            from tempfile import TemporaryDirectory

            prior = local(project, case["appearance_baseline"]).read_bytes()
            if (root / "native-replay.json").read_bytes() != prior:
                raise ValueError(
                    "The approved replay receipt already differs from the material baseline"
                )
            with TemporaryDirectory() as directory:
                trial = Path(directory)
                for name in ("performance.json", "performance.npz"):
                    shutil.copyfile(root / name, trial / name)
                verify_at(trial)
                data = (trial / "native-replay.json").read_bytes()
                if json.loads(data) != json.loads(prior):
                    raise ValueError(
                        "Appearance review changed the approved native performance"
                    )
                (appearance / "native-replay.json").write_bytes(data)
        else:
            verify_at(root)
        if case.get("concept_comparison"):
            import numpy as np

            previous = local(project, case["concept_comparison"]["previous"])
            native = json.loads((root / "native-replay.json").read_text())
            prior = json.loads((previous / "native-replay.json").read_text())
            if (
                native["output_sha256"] != prior["output_sha256"]
                or native["runtime"] != prior["runtime"]
                or native["frames"] != prior["frames"]
            ):
                raise ValueError("Original and candidate native control outputs differ")
            with (
                np.load(previous / "performance.npz") as left,
                np.load(root / "performance.npz") as right,
            ):
                equal = {
                    name: bool(np.array_equal(left[name], right[name]))
                    for name in left.files
                }
                if set(left.files) != set(right.files) or not all(equal.values()):
                    raise ValueError(
                        "Performance inputs, primary motion or animated outputs differ"
                    )
            (root / "performance-comparison.json").write_text(
                json.dumps(
                    {
                        "previous_dna": prior["dna_sha256"],
                        "candidate_dna": native["dna_sha256"],
                        "shared_output_sha256": native["output_sha256"],
                        "frames": native["frames"],
                        "runtime": native["runtime"],
                        "equal_arrays": equal,
                    },
                    indent=2,
                )
            )
        return {
            "review": publish(
                root,
                case["character"],
                output,
                appearance=appearance,
                filename=case.get("review_filename"),
            )
        }
    else:
        raise ValueError("Choose bake, proof, reel or publish")
    return {"stage": stage, "output": str(root), "dna": str(output)}
