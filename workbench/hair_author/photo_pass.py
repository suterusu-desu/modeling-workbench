"""Run six-view scalp fitting, native synthesis, optical measurement and final verification."""

import argparse
from pathlib import Path


def arguments(parser):
    parser.add_argument(
        "stage",
        choices=("fit", "synthesize", "appearance", "section", "render", "audit"),
    )
    parser.add_argument("face_case", type=Path)
    parser.add_argument("output", type=Path)


def destinations(case, folder):
    from ..likeness_audit.audit import read

    spec = read(case)
    face = Path(spec["neutral"]).resolve().parent.parent
    out = Path(folder).resolve()
    for keep in (
        face,
        Path(spec["baseline_hair"]),
        Path(spec["pack"]),
        Path(spec["floor"]),
    ):
        keep = keep.resolve()
        if out == keep or out.is_relative_to(keep) or keep.is_relative_to(out):
            raise ValueError("Choose a separate output directory for the scalp pass")
    out.mkdir(parents=True, exist_ok=True)
    return spec, face, out


def physical_correction(folder):
    import numpy as np
    from ..strand_binding import GROUPS
    from ..strand_clearance import qualify

    with (
        np.load(folder / "geometry.npz") as g,
        np.load(folder / "native-poses.npz") as p,
    ):
        poses = {"neutral": g["xyz"], **{k[:-5]: p[k] for k in p.files}}
        qualify(folder, g, poses, repair=True, maximum_repair_m=0.003)
    with (
        np.load(folder / "clearance-candidate.npz") as q,
        np.load(folder / "bound.npz") as before,
    ):
        np.save(
            folder / "shaft-correction.npy",
            np.concatenate([q[k] - before[k] for k in GROUPS[:-1]]),
        )


def run(stage, case, folder):
    from ..likeness_audit.audit import read, measure, save
    from ..metahuman.photo_pass import native, render
    from .photo_volume import build
    from .photo_guides import fit
    from .photo_roots import prepare
    from .photo_feedback import refine
    from .photo_fringe import extend
    from .photo_fair import prepare as fair
    from .photo_capture import capture
    from .photo_stereo import inspect
    from .photo_underlay import bake as underlay
    from .photo_occupancy import fit as select
    from .photo_release import release
    from .photo_pigment import calibrate
    from .photo_review import publish
    from .export import export

    spec, face, out = destinations(case, folder)

    def graph(seat=False):
        expr = f"from workbench.hair_author.photo_nodes import synthesize; synthesize(sys.argv[-1],seat={seat})"
        native(expr, [out], out)

    def plates(sub, samples, **options):
        render(face, out, out / sub, dict(samples=samples, **options))

    if stage == "fit":
        build(case, out)
        inspect(case, out)
        fit(case, out)
    elif stage == "synthesize":
        prepare(case, out)
        graph()
        plates("photo-lock-control", 64)
        refine(case, out, out / "photo-lock-control/overcast")
        graph()
        plates("feedback-control", 32)
        extend(case, out, out / "feedback-control/overcast")
        fair(out)
        if spec.get("section_observations"):
            from .photo_section import fit as fit_section

            fit_section(case, out, spec["section_observations"], install=True)
        graph()
        plates("fringe-control", 64)
        select(case, out, out / "fringe-control/overcast")
        physical_correction(out)
        graph(True)
        release(out)
        native(
            "from workbench.hair_author.photo_release import reopen;reopen(sys.argv[-1])",
            [out],
            out,
        )
    elif stage == "appearance":
        underlay(case, out)
        plates("admission-control", 96, scalp_pigment_control="as-grown")
        plates("admitted-reflectance-control", 96, scalp_pigment_control=12)
        calibrate(
            case,
            out,
            out / "admission-control/overcast",
            out / "admitted-reflectance-control/overcast",
        )
        export(out)
        native(
            "from workbench.hair_author.photo_release import reopen;reopen(sys.argv[-1],materials=True)",
            [out],
            out,
        )
    elif stage == "section":
        from .photo_section import trial

        if not spec.get("section_control") or not spec.get("section_observations"):
            raise ValueError(
                "A section trial requires section_control and section_observations in the face case"
            )
        trial(case, spec["section_control"], out, spec["section_observations"])
        capture(case, out, "overcast", labels=["front", "three-quarter", "front-right"])
    elif stage == "render":
        for part in ("overcast", "control", "detail", "raking"):
            capture(case, out, part)
    elif stage == "audit":
        admitted = dict(spec, images=str(out / "overcast"))
        save(out / "audit-case.json", admitted)
        floor = out / "registered-floor"
        reference = read(face / "registered-floor/audit-case.json")
        reference.update(images=str(floor / "overcast"), cameras=spec["cameras"])
        save(floor / "audit-case.json", reference)
        measure(reference, floor / "likeness-audit")
        result = measure(
            admitted, out / "likeness-audit", floor / "likeness-audit/audit.json"
        )
        from ..likeness_audit.hair_control import measure as compare_layers

        compare_layers(case, out / "overcast", out / "layer-controls")
        if (out / "section-trial.json").is_file():
            from .photo_section import compare

            record = read(out / "section-trial.json")
            compare(
                case, record["control"], out, out / "traced-section/observations.json"
            )
        publish(case, out)
        return result["passed"]
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    args = parser.parse_args()
    return 0 if run(args.stage, args.face_case, args.output) else 1


if __name__ == "__main__":
    raise SystemExit(main())
