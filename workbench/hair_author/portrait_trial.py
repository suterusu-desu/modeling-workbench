"""Execute a private portrait trial in independently repeatable host, CUDA or Blender stages."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "stage",
        choices=(
            "fields",
            "intrinsics",
            "raycast",
            "skin",
            "face",
            "lower-face-gate",
            "locks",
            "coverage",
            "qualify",
            "render",
            "prior-render",
            "denoising",
            "blink",
            "alignment",
            "review",
        ),
    )
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.stage == "intrinsics":
        from ..metahuman.portrait_materials import intrinsics

        intrinsics(root)
    elif args.stage == "raycast":
        from .geom_raycast import render

        render(root)
    elif args.stage == "fields":
        from ..metahuman.portrait_materials import fields

        fields(root)
    elif args.stage == "skin":
        from ..metahuman.portrait_projection import project_skin

        import json

        config = json.loads((root / "case.json").read_text())
        if config.get("rebind_previous") or config.get("transfer_skin"):
            from .portrait_rebind import prepare
            from ..metahuman.portrait_polish import follicle_maps
            from ..tripo_workflow import packs

            prepare(root)
            if config.get("lower_face_polish"):
                from ..metahuman.lip_finish import prepare as finish_lips

                finish_lips(root)
            if (root / "pigment-traces.json").is_file():
                from ..metahuman.portrait_repair import repair

                repair(root)
            if (root / "ridge/qualified.npz").exists():
                path = root / "lookdev/polish.json"
                packs.write(path, {**packs.read(path), **follicle_maps(root)})
        elif config.get("polish_profile") == "damp-sweep":
            from ..metahuman.portrait_polish import maps

            maps(root)
        else:
            project_skin(root)
    elif args.stage == "lower-face-gate":
        from ..metahuman.lip_finish import render_gate

        render_gate(root)
    elif args.stage == "face":
        from ..metahuman.finalist_bristles import build

        build(root)
    elif args.stage in ("locks", "coverage"):
        from ..trials import run_native
        from .ridge_locks import scalp

        if args.stage == "coverage":
            from shutil import copyfile

            folder = root / "ridge"
            control = folder / "coverage-control"
            control.mkdir(exist_ok=True)
            for file in [
                folder / "input.npz",
                folder / "guides.npz",
                folder / "construction.json",
                *(folder / "studio").glob("*-matte.png"),
            ]:
                if not (control / file.name).exists():
                    copyfile(file, control / file.name)
            if len(list(control.glob("*-matte.png"))) != 5:
                raise ValueError("Render all five base coverage mattes first")
            scalp(root, count=32, strands=5500, coverage=control)
        else:
            from ..tripo_workflow import packs

            if packs.read(root / "case.json").get("rebind_previous"):
                from .portrait_rebind import scalp as rebind_scalp

                rebind_scalp(root)
            else:
                scalp(root)
        run_native(
            None,
            "from workbench.hair_author.ridge_locks import evaluate; evaluate(sys.argv[-1])",
            [root],
            timeout=240,
        )
    elif args.stage == "qualify":
        from .finalist_clearance import repair, export

        repair(root, folder="ridge")
        export(root, folder="ridge")
        from ..tripo_workflow import packs

        cfg = packs.read(root / "case.json")
        if cfg.get("polish_profile") == "damp-sweep":
            from ..trials import run_native

            run_native(
                None,
                "from workbench.metahuman.eye_clearance_audit import reopened_sweep; reopened_sweep(sys.argv[-2], destination=sys.argv[-1], archived_poses=('neutral','blink','speech','jaw-open','head-turn-35'))",
                [cfg["floor"], root],
            )
        if cfg.get("groom_profile") == "damp-ribbons":
            from .ribbon_audit import hierarchy
            from ..metahuman.portrait_polish import follicle_maps

            hierarchy(root)
            path = root / "lookdev/polish.json"
            packs.write(path, {**packs.read(path), **follicle_maps(root)})
    elif args.stage == "denoising":
        from ..trials import run_native
        from .ribbon_audit import denoising

        run_native(
            None,
            "from workbench.hair_author.finalist_studio import render_samples; render_samples(sys.argv[-1])",
            [root],
            threads=8,
            timeout=360,
            progress_dir=root,
            stall_timeout=120,
        )
        denoising(root)
    elif args.stage == "alignment":
        from ..trials import run_native
        from .split_registration import audit, review

        report = audit(root)
        accepted = [view for view, row in report.items() if row["accepted"]]
        if accepted:
            run_native(
                None,
                "from workbench.hair_author.finalist_studio import render; render(sys.argv[sys.argv.index('--')+1],sys.argv[sys.argv.index('--')+2:],stage='ridge',camera_set='face-cameras.json',destination='face-camera')",
                [root, *accepted],
                threads=8,
                timeout=420,
                progress_dir=root / "face-camera/studio",
                stall_timeout=150,
            )
        review(root)
    elif args.stage == "prior-render":
        from ..trials import run_native
        from ..tripo_workflow import packs

        run_native(
            None,
            "from workbench.hair_author.finalist_studio import render; render(sys.argv[-3], stage='ridge', camera_set=sys.argv[-2], destination=sys.argv[-1])",
            [
                packs.read(root / "case.json")["previous"],
                root / "prior-cameras.json",
                root / "prior-matched",
            ],
            threads=8,
            timeout=420,
            progress_dir=root / "prior-matched/studio",
            stall_timeout=150,
        )
    elif args.stage == "blink":
        from ..trials import run_native
        from ..metahuman.blink_review import publish

        run_native(
            None,
            "from workbench.metahuman.blink_review import render; render(sys.argv[-1],44,63)",
            [root],
            threads=8,
            timeout=630,
            progress_dir=root / "blink",
            stall_timeout=120,
        )
        publish(root, 44, 63)
    elif args.stage == "render":
        from ..trials import run_native

        run_native(
            None,
            "from workbench.hair_author.finalist_studio import render; render(sys.argv[-1],stage='ridge')",
            [root],
            threads=8,
            timeout=420,
            progress_dir=root / "ridge/studio",
            stall_timeout=150,
        )
    else:
        from .portrait_review import publish
        from ..tripo_workflow import packs

        if packs.read(root / "case.json").get("groom_profile") == "damp-ribbons":
            from .ribbon_audit import verify_release

            verify_release(root)
        publish(root)


if __name__ == "__main__":
    main()
