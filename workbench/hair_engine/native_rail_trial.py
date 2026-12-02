"""Optical ablation on observed and reconstructed 3D rail owners, preserving each lock's stock."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw

from ..strand_lss import json_file
from ..trials import fingerprint
from .native_proof import _geometry, _measure, _native, _read, _save_npz
from .registration import photo_mask
from .review import rgba_over_gray
from .wetness import assign, rail_assignment, shoulder_order


def run(
    source, geometry, rails, output, recipe, threads, assembly=None, pass_through=()
):
    source, geometry, rails, output, recipe = [
        Path(q).resolve() for q in (source, geometry, rails, output, recipe)
    ]
    output.mkdir(exist_ok=True, parents=True)
    cfg = _read(source / "case.json")
    plan = dict(
        _read(recipe),
        source=str(source),
        geometry=str(geometry),
        rail_delta=str(rails),
        haired=cfg["haired"],
        camera_file=cfg["camera_file"],
        threads=threads,
        source_blend_sha256=fingerprint(source / "full-head.blend"),
        geometry_sha256=fingerprint(geometry),
        rail_sha256=fingerprint(rails),
    )
    if bool(assembly) != bool(pass_through):
        raise ValueError(
            "An assembly and explicit coordinate-only passes must be supplied together"
        )
    if assembly:
        plan["assembly_sha256"] = fingerprint(assembly)
        plan["coordinate_only_passes"] = [str(Path(a).resolve()) for a in pass_through]
    json_file(output / "proof-plan.json", plan)
    json_file(output / "case.json", cfg)
    json_file(output / "palette.json", _read(source / "palette.json"))
    data = _geometry(source, geometry)
    _save_npz(output / "bound.npz", data)
    choices, retained, audit = {}, {}, {}
    with np.load(source / "families.npz") as source_families, np.load(rails) as delta:
        radial = source_families["radial_center"]
        for g in plan["optical_layers"]:
            idx, authored = delta[g + "_rows"], delta[g + "_points"]
            if len(np.unique(idx)) != len(idx) or data[g][idx].shape != authored.shape:
                raise ValueError("Invalid rail delta rows")
            # Compositing may give a different region precedence; do not light those rows as rails.
            exact = np.all(data[g][idx] == authored, axis=(1, 2))
            live = np.zeros(len(data[g]), bool)
            live[idx[exact]] = True
            if assembly:
                from .packet_lineage import lineage

                live = lineage(g, data[g], rails, assembly, pass_through)
            retained[g] = live
            ids, classes, families = (
                data[g + s] for s in ("_strand_id", "_mat", "_lock")
            )
            rank = shoulder_order(data[g], families, radial, ids)
            left = assign(classes, families, rank, stable_ids=ids)
            right = rail_assignment(classes, families, rank, live, ids)
            if any(
                not np.array_equal(
                    np.sort(left[families == f]), np.sort(right[families == f])
                )
                for f in np.unique(families)
            ):
                raise ValueError("Changed per-family optical inventory")
            choices[g + "_shoulder"], choices[g + "_rail"] = left, right
            audit[g] = {
                "authored": len(idx),
                "retained": int(live.sum()),
                "exact_original_geometry": int(exact.sum()),
                "changed_rows": int((left != right).sum()),
                "rail_classes_before": np.bincount(left[live], minlength=5).tolist(),
                "rail_classes_after": np.bincount(right[live], minlength=5).tolist(),
                "per_family_class_counts_identical": True,
            }
    _save_npz(output / "wet-candidates.npz", choices)
    _save_npz(output / "rail-owners.npz", retained)
    json_file(output / "assignment.json", audit)
    _native(
        source / "full-head.blend",
        "from workbench.hair_engine.native_candidate_scene import update_native;update_native(sys.argv[-1])",
        [output],
        None,
        threads,
        150,
    )
    target = output / "optical-crops"
    target.mkdir(exist_ok=True)
    _native(
        output / "full-head.blend",
        "from workbench.hair_engine.native_candidate_scene import optical_crops;optical_crops(sys.argv[-1],['shoulder','rail'])",
        [output],
        target,
        threads,
        1500,
    )
    scores = {k: _measure(output, plan, k) for k in ("shoulder", "rail")}
    json_file(output / "scores.json", scores)
    for k, patch in plan["patches"].items():
        x, y, r, b = patch["box"]
        target_rgb, _ = photo_mask(Path(plan["haired"]) / (patch["view"] + ".png"))
        photo = Image.fromarray(target_rgb[y:b, x:r, ::-1])
        images = [
            Image.fromarray(
                rgba_over_gray(
                    cv2.imread(
                        str(target / (k + "-" + tag + ".png")), cv2.IMREAD_UNCHANGED
                    )
                )[:, :, ::-1]
            )
            for tag in ("shoulder", "rail")
        ]
        diff = ImageChops.difference(*images).point(lambda a: min(255, a * 4))
        h, w = b - y, r - x
        sheet = Image.new("RGB", (4 * w, h + 28), (31, 32, 35))
        draw = ImageDraw.Draw(sheet)
        for i, (label, im) in enumerate(
            zip(
                (
                    "Roll-02",
                    "Shoulder allocation",
                    "3D rail allocation",
                    "4x arm difference",
                ),
                [photo, *images, diff],
                strict=True,
            )
        ):
            sheet.paste(im, (i * w, 28))
            draw.text((i * w + 5, 6), label, fill="white")
        sheet.save(output / (k + "-1x.png"))
    from .native_glint import evaluate

    evaluate(output)
    return scores


def inspect_hits(output, threads):
    """Attribute the optical A/B to visible physical rail rows at 8× native pixel spacing."""
    import OpenEXR

    from .studio import LAYERS

    output = Path(output)
    plan = _read(output / "proof-plan.json")
    _native(
        output / "full-head.blend",
        "from workbench.hair_engine.native_candidate_scene import guard_hits;guard_hits(sys.argv[-2],sys.argv[-1].split(','))",
        [output, ",".join(plan["patches"])],
        None,
        threads,
        300,
    )
    receipt = _read(output / "guard-rays.json")
    results = {}
    with (
        np.load(output / "rail-owners.npz") as owners,
        np.load(output / "wet-candidates.npz") as modes,
    ):
        for k, patch in plan["patches"].items():
            with OpenEXR.File(str(output / "guard-rays" / (k + ".exr"))) as exr:
                rgba = exr.channels()["RGBA"].pixels
                hit = rgba[..., 3] > 0.999
                row = (
                    np.rint(rgba[:, :, 0] * receipt["encoding_denominator"]).astype(
                        "i4"
                    )
                    - 1
                )
                layer = np.rint(rgba[:, :, 1] * 4).astype("i4") - 1
            masks = {
                k: np.zeros(row.shape, bool)
                for k in ("rail", "changed_rail", "changed_all")
            }
            for g in plan["optical_layers"]:
                in_layer = (layer == LAYERS.index(g)) & hit
                physical = row[in_layer]
                rail = owners[g][physical]
                changed = (
                    modes[g + "_rail"][physical] != modes[g + "_shoulder"][physical]
                )
                masks["rail"][in_layer] = rail
                masks["changed_all"][in_layer] = changed
                masks["changed_rail"][in_layer] = changed & rail
            x, y, r, b = patch["box"]
            photo, _ = photo_mask(Path(plan["haired"]) / (patch["view"] + ".png"))
            images = [cv2.cvtColor(photo[y:b, x:r], cv2.COLOR_BGR2GRAY).astype(float)]
            for lab in ("shoulder", "rail"):
                image = rgba_over_gray(
                    cv2.imread(
                        str(output / "optical-crops" / (k + "-" + lab + ".png")),
                        cv2.IMREAD_UNCHANGED,
                    )
                )
                images.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float))
            record = {"hair_first_hit_samples": int(hit.sum())}
            for kind, mask in masks.items():
                if mask.shape != ((b - y) * 8, (r - x) * 8):
                    raise ValueError("Native first-hit raster changed dimensions")
                coverage = mask.reshape(b - y, 8, r - x, 8).mean(axis=(1, 3))
                measurable = coverage >= 0.15
                rec = {
                    "first_hit_samples": int(mask.sum()),
                    "share_of_visible_hair": float(mask.sum() / max(hit.sum(), 1)),
                    "pixels_at_least_15pct": int(measurable.sum()),
                }
                if measurable.any():
                    rec["mean_unsigned_arm_change_levels"] = float(
                        np.abs(images[2] - images[1])[measurable].mean()
                    )
                    rec["mean_signed_arm_change_levels"] = float(
                        (images[2] - images[1])[measurable].mean()
                    )
                    rec["mean_abs_error_to_reference"] = {
                        tag: float(np.abs(im - images[0])[measurable].mean())
                        for tag, im in zip(
                            ("shoulder", "rail"), images[1:], strict=True
                        )
                    }
                record[kind] = rec
            results[k] = record
    json_file(output / "first-hit-attribution.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "geometry", "rails", "output", "recipe"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--assembly")
    parser.add_argument("--pass-through", action="append", default=[])
    parser.add_argument(
        "--first-hit",
        action="store_true",
        help="Measure the first visible native row on 8 × 8 rays per crop pixel",
    )
    options = vars(parser.parse_args())
    first_hit = options.pop("first_hit")
    run(**options)
    if first_hit:
        inspect_hits(options["output"], options["threads"])


if __name__ == "__main__":
    main()
