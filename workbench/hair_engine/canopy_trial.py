"""Execute an isolated photographic groom study from its asset-local JSON recipe."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument(
        "stage",
        choices=(
            "front",
            "crest",
            "visible",
            "compose",
            "orientation",
            "fair",
            "verify",
            "review",
        ),
    )
    args = parser.parse_args(argv)
    recipe = args.recipe.resolve()
    spec = json.loads(recipe.read_text(encoding="utf8"))

    def file(value):
        return recipe.parent / value

    base = file(spec["source"])
    part = spec[args.stage]
    out = file(part["output"])
    if args.stage == "front":
        from .photographic_canopy import build

        build(base, file(part["registered_prior"]), out)
    elif args.stage == "crest":
        from .crest_strands import evaluate

        evaluate(
            base,
            file(part["input"]),
            file(part["strokes"]),
            out,
            part.get("halo_radius_m"),
        )
    elif args.stage == "visible":
        from .visible_strands import sparse_route

        sparse_route(base, file(part["input"]), part["camera_observation"], out)
    elif args.stage == "compose":
        from .canopy_assembly import compose

        compose(base, [file(p) for p in part["patches"]], out)
    elif args.stage == "orientation":
        from .strand_orientation_fit import field_fit

        field_fit(
            base,
            file(part["input"]),
            out,
            part["fit_cameras"],
            part["owners"],
            part.get("fixed_tip_owner"),
        )
    elif args.stage == "fair":
        from .shaft_fairing import run

        run(
            base,
            file(part["geometry"]),
            out,
            part.get("max_mm", 2.4),
            part.get("joint_angle_deg", 38),
        )
    elif args.stage == "verify":
        from .canopy_assembly import verify

        verify(base, out)
    elif args.stage == "review":
        from .canopy_review import publish

        publish(
            base,
            file(part["proof"]),
            part["crops"],
            out,
            part.get("observations"),
            part.get("experiments"),
        )


if __name__ == "__main__":
    main()
