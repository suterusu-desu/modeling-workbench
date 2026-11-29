"""Operate a project-bound canonical LOD0 bake, performance and local review."""

import json
import shutil
import subprocess
from pathlib import Path

from ..trials import run_native
from ..workspace import local


def run(project, specification, stage="canonical"):
    case = json.loads(local(project, specification).read_text(encoding="utf-8-sig"))
    if stage == "canonical":
        return canonical(project, case)
    return operate(project, case, stage)


def canonical(project, case):
    """Run the direct realistic-human recipe, or evaluate hair on its signed floor."""
    from .direct_transfer import digest
    from . import hair_trial

    if not case.get("autopsy"):
        raise ValueError(
            "Bind the matched-camera autopsy regions before running the canonical recipe"
        )
    output = local(project, case["output"])
    if (output / "direct-parity.json").is_file() and not case.get("groom_floor"):
        # Completed floors stay read-only when reopened through the default entry point.
        from .recipe import reopen_floor

        return reopen_floor(output, case)
    if case.get("groom_floor"):
        from .bound_hair import build

        hair_trial.stage(project, case)
        build(project, case)
    else:
        from .recipe import seed, editor_action

        if not case.get("feature_fit"):
            raise ValueError(
                "Bind the character's cage-derived hood and mouth measurements in feature_fit"
            )
        case = dict(case, direct_cage=True, strict_visibility=True)
        if not case.get("approved_dna_sha256"):
            case = seed(project, case, operate)
        root = local(project, case["output"])
        floor = local(project, case["portrait_baseline"])
        if (
            root == floor
            or digest(floor / case["dna_name"]) != case["approved_dna_sha256"]
        ):
            raise ValueError("Expected a private output and the measured direct seed")
        root.mkdir(parents=True, exist_ok=True)
        manifest = root / "case.json"
        if manifest.exists():
            if (
                json.loads(manifest.read_text(encoding="utf-8-sig"))["dna_name"]
                != case["dna_name"]
            ):
                raise ValueError("The existing output belongs to another character")
        else:
            manifest.write_text(json.dumps(case, indent=2))
        editor_action(project, root, case["ue"], "inspect")
        operate(project, case, "local-plan")
        editor_action(project, root, case["ue"], "sculpt")
        operate(project, case, "local-bake")

    operate(project, case, "proof")
    operate(project, case, "reel")
    return operate(project, case, "publish")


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
    if case.get("feature_fit"):
        from . import local_parity
        from .direct_transfer import digest, prepare

        portrait = local(project, case["portrait_baseline"])
        if (
            root.parent != portrait.parent
            or root == portrait
            or source != (portrait / case["dna_name"]).resolve()
        ):
            raise ValueError(
                "Use the direct baseline DNA and a separate sibling output"
            )
        if (
            digest(source) != case["approved_dna_sha256"]
            or not case.get("direct_cage")
            or appearance != root / "appearance"
            or any(
                (root / folder).resolve() != root.resolve() / folder
                for folder in ("poses", "lookdev", "appearance", "input")
            )
        ):
            raise ValueError(
                "Local calibration requires the locked direct source and private pose and material directories"
            )
        if stage == "local-plan":
            prepare(root, portrait, case, private_poses=True)
            run_native(
                None,
                "from workbench.metahuman.canonical import export_neutral_surface;export_neutral_surface(*sys.argv[-4:])",
                [bindings, source, portrait / "poses/neutral.npz", root / "rest.npz"],
            )
            return local_parity.fit(root, portrait, archive, case["feature_fit"])
        if stage == "local-bake":
            run_native(
                None,
                "from workbench.metahuman.dna_bake import bake_local;bake_local(*sys.argv[-3:])",
                [bindings, source, root],
                threads=8,
                timeout=420,
            )
        if stage in ("local-bake", "local-material"):
            baked = json.loads((root / "local-bake.json").read_text())
            if (
                digest(output) != baked["dna_sha256"]
                or digest(source) != baked["source_dna_sha256"]
            ):
                raise ValueError(
                    "Material bake requires the measured local DNA and its parent"
                )
            run_native(
                None,
                "from workbench.metahuman.cage_project import project_canonical;project_canonical(*sys.argv[-3:],direct=True)",
                args,
                threads=8,
                timeout=1200,
            )
            visible = local_parity.visibility(
                root, strict=bool(case.get("strict_visibility"))
            )
            local_parity.restrict_bake(root, portrait)
            run_native(
                None,
                "from workbench.metahuman.canonical import verify;"
                "from workbench.metahuman.lid_contacts import compare;"
                "from workbench.metahuman.dna_bake import motion_check;"
                "b,d,r,bd,br=sys.argv[-5:];verify(b,d,r);compare(b,d,r,bd,br);motion_check(b,bd,d,r)",
                [*args, source, portrait],
                threads=6,
                timeout=180,
            )
            (root / "visibility.json").write_text(json.dumps(visible, indent=2))
            measurements = json.loads(
                (
                    local(project, case["direct_baseline"]) / "identity-measures.json"
                ).read_text()
            )
            gains = local_parity.match_eyes(root, portrait, measurements)
            (root / "limbus-match.json").write_text(json.dumps(gains, indent=2))
            (appearance / "material.json").write_text(
                json.dumps(
                    {"transfer": "direct-cage", "visible_skin": "visible-neutral.png"}
                )
            )
            return {"output": str(output)}
        if stage not in ("proof", "reel", "publish"):
            raise ValueError(
                "Use local-plan, local-bake, local-material, proof, reel or publish for a fitted rest"
            )
    if case.get("direct_cage") and stage != "seed-direct":
        if stage not in ("direct-bake", "proof", "reel", "publish"):
            raise ValueError(
                "Direct materials use the locked rig and the direct-bake, proof, reel and publish stages"
            )
        if not case.get("approved_dna_sha256") or not case.get("appearance_baseline"):
            raise ValueError(
                "Direct materials require the approved DNA and replay receipt"
            )
    if stage == "direct-bake":
        if not case.get("direct_cage") or appearance != root / "appearance":
            raise ValueError(
                "Direct projection requires a separate appearance case and locked DNA"
            )
        from .direct_transfer import prepare

        prepare(root, local(project, case["direct_baseline"]), case)
    if case.get("approved_dna_sha256"):
        import hashlib

        if stage in ("bake", "identity-probe", "identity-solve") or hashlib.sha256(
            output.read_bytes()
        ).hexdigest() != (
            json.loads((root / "local-bake.json").read_text())["dna_sha256"]
            if case.get("feature_fit")
            else case["approved_dna_sha256"]
        ):
            raise ValueError("This material case requires the approved, read-only DNA")
    if stage == "direct-bake":
        run_native(
            None,
            "from workbench.metahuman.cage_project import project_canonical;"
            "project_canonical(*sys.argv[-3:], direct=True)",
            args,
            threads=8,
            timeout=1200,
        )
        return {"output": str(root / "lookdev/pbr.json")}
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
    if stage == "identity-solve":
        from .identity_fit import solve

        return solve(
            case, root, lambda trial: operate(project, trial, "identity-probe")
        )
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
    if stage in ("bake", "seed-direct", "identity-probe"):
        from .cage_groom import sample, clean_footprint
        from .media import dialogue

        if stage in ("bake", "seed-direct"):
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
        if stage == "identity-probe":
            probe = root / "fit-probe"
            probe.mkdir(exist_ok=True)
            probe_dna = root / "probe.dna"
            run_native(
                None,
                "from workbench.metahuman.dna_bake import bake;bake(*sys.argv[-5:])",
                [bindings, source, authoring, root / "observed-cage.npz", probe_dna],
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
        seed_direct = stage == "seed-direct"
        sample(root, archive, support_only=seed_direct)
        run_native(
            None,
            "from workbench.metahuman.dna_bake import bake; bake(*sys.argv[-5:])",
            [bindings, source, authoring, root / "observed-cage.npz", output],
            threads=8,
            timeout=900,
        )
        run_native(
            None,
            "from workbench.metahuman.canonical import prepare; b,d,r,a,p,s=sys.argv[-6:];"
            + f"prepare(b,d,r,a,[('Pilot 1',p),('Showcase',s)],groom={not seed_direct!r})",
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
            f"from workbench.metahuman.cage_project import project_canonical;project_canonical(*sys.argv[-3:],direct={seed_direct!r})",
            args,
            threads=8,
            timeout=1800,
        )
        if seed_direct:
            for side in ("eyeLeft", "eyeRight"):
                shutil.copyfile(
                    root / "lookdev" / (side + ".png"), appearance / (side + ".png")
                )
            (appearance / "material.json").write_text(
                json.dumps({"transfer": "direct-cage"})
            )
        else:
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
        if stage == "reel" and case.get("feature_fit"):
            run_native(
                None,
                "from workbench.metahuman.dna_bake import performance_contacts;"
                "performance_contacts(*sys.argv[-4:])",
                [bindings, source, output, root],
                threads=4,
                timeout=350,
            )
        if stage == "proof" and case.get("feature_fit"):
            run_native(
                None,
                "from workbench.metahuman.lookdev import run;"
                "b,d,r,a,e=sys.argv[-5:];run(b,d,r,None,mode='canonical-whisker-probe',resolution=512,samples=28,appearance=a,evidence=e)",
                [*args, appearance, root / "filter-probe"],
                threads=8,
                timeout=150,
            )
            local_parity.filter_check(
                root / "filter-probe",
                case["autopsy"]["whisker_macro_regions"],
                portrait / "portraits/B/neutral/beard-front.png",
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

        if case.get("groom_floor"):
            run_native(
                None,
                "from workbench.metahuman.strand_export import verify_motion;verify_motion(*sys.argv[-3:])",
                args,
                threads=4,
                timeout=420,
            )
        movies(root, full_slow=bool(case.get("direct_cage")))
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
            if (
                not case.get("feature_fit")
                and (root / "native-replay.json").read_bytes() != prior
            ):
                raise ValueError(
                    "The approved replay receipt already differs from the material baseline"
                )
            with TemporaryDirectory() as directory:
                trial = Path(directory)
                for name in ("performance.json", "performance.npz"):
                    shutil.copyfile(root / name, trial / name)
                verify_at(trial)
                data = (trial / "native-replay.json").read_bytes()
                expected = json.loads(prior)
                if case.get("feature_fit"):
                    expected["dna_sha256"] = json.loads(
                        (root / "local-bake.json").read_text()
                    )["dna_sha256"]
                if json.loads(data) != expected:
                    raise ValueError(
                        "Appearance review changed the approved native performance"
                    )
                (appearance / "native-replay.json").write_bytes(data)
                if case.get("feature_fit"):
                    (root / "native-replay.json").write_bytes(data)
        else:
            verify_at(root)
        if case.get("direct_cage"):
            from .direct_transfer import review

            return {
                "review": review(root, case, local(project, case["direct_baseline"]))
            }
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
