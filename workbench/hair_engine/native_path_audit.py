"""Trace an inspected image-space ridge to visible native fibre, lock target and knot span."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..strand_lss import json_file
from .review import read, rgba_over_gray, strip


def sample_luminance(image, path):
    """Measure center minus the adjacent bilateral flank along an arc at fixed native pixels."""
    points = np.asarray(path, float)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    samples = np.linspace(0, arc[-1], max(2, int(arc[-1] * 3)))
    points = np.column_stack([np.interp(samples, arc, points[:, k]) for k in range(2)])
    tangent = np.gradient(points, axis=0)
    norm = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    norm /= np.maximum(np.linalg.norm(norm, axis=1, keepdims=True), 1e-9)
    gray = cv2.GaussianBlur(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype("f4"), (0, 0), 0.65
    )

    def line(offset):
        p = points + offset * norm
        return cv2.remap(
            gray,
            p[:, 0, None].astype("f4"),
            p[:, 1, None].astype("f4"),
            cv2.INTER_LINEAR,
        ).ravel()

    def contrast(offset):
        return line(offset) - np.maximum(line(offset - 2.8), line(offset + 2.8))

    center = contrast(0)
    nearby = np.maximum.reduce([contrast(off) for off in (-1.5, -0.75, 0, 0.75, 1.5)])
    return {
        "samples": len(samples),
        "median_exact_signed_bilateral_rise": float(np.median(center)),
        "median_best_within_1_5px": float(np.median(nearby)),
        "fraction_best_rise_6_levels": float((nearby >= 6).mean()),
    }


def inspect(trial, observations, trace, comparison=None, owners_file=None):
    import OpenEXR

    from .registration import photo_mask
    from .studio import LAYERS

    trial, observations, trace = map(Path, (trial, observations, trace))
    cfg, plan = read(trace), read(trial / "proof-plan.json")
    receipt = read(trial / "guard-rays.json")
    view = cfg["crop"]
    spec = plan["patches"][view]
    off = np.array(spec["box"][:2])
    M = np.array(read(plan["camera_file"])[spec["view"]]["projection"])
    with OpenEXR.File(str(trial / "guard-rays" / (view + ".exr"))) as exr:
        rgba = exr.channels()["RGBA"].pixels
    layer = np.rint(rgba[..., 1] * 4).astype("i4") - 1
    rows = np.rint(rgba[..., 0] * receipt["encoding_denominator"]).astype("i4") - 1
    full, _ = photo_mask(Path(plan["haired"]) / (spec["view"] + ".png"))
    x, y, r, b = spec["box"]
    photo = full[y:b, x:r].copy()
    mode = cfg["arm"]

    def beauty(root):
        return rgba_over_gray(
            cv2.imread(
                str(Path(root) / "optical-crops" / (view + "-" + mode + ".png")),
                cv2.IMREAD_UNCHANGED,
            )
        )

    shots = {"reference": photo, "candidate": beauty(trial)}
    if comparison:
        shots["prior"] = beauty(comparison)
    result = {
        "geometry_sha256": plan["geometry_sha256"],
        "first_hit_witness": receipt["patches"][view],
        "trace": cfg,
        "areas": {},
    }
    probe = np.array(cfg["paths"]["whole"], "i4")
    plates = [("Photograph", photo)]
    if comparison:
        plates.append(("Earlier shoulders", shots["prior"]))
    plates.append(("Current shoulders", shots["candidate"]))
    marked = shots["candidate"].copy()
    cv2.polylines(marked, [probe], False, (226, 195, 44), 1, cv2.LINE_AA)
    plates.append(("Inspected arc", marked))
    strip(trial / "trace-comparison.png", plates)
    with (
        np.load(trial / "bound.npz") as bound,
        np.load(
            Path(owners_file) if owners_file else trial / "rail-owners.npz"
        ) as owners,
        np.load(observations) as tracks,
    ):
        for name, path in cfg["paths"].items():
            path = np.asarray(path, float)
            region = np.zeros(layer.shape, "u1")
            cv2.polylines(
                region,
                [np.rint(path * 8).astype("i4")],
                False,
                255,
                round(16 * cfg["radius_px"]),
            )
            has = (rgba[..., 3] > 0.999) & (region > 0)
            report = {
                "total_hair_rays": int(has.sum()),
                "first_hit_per_layer": {},
                "image_ridge": {
                    m: sample_luminance(im, path) for m, im in shots.items()
                },
            }
            correspondence = {}
            for li, g in enumerate(LAYERS):
                active = has & (layer == li)
                report["first_hit_per_layer"][g] = int(active.sum())
                if g not in plan["optical_layers"]:
                    continue
                active[active] &= owners[g][rows[active]]
                yy, xx = np.nonzero(active)
                shaft = rows[active]
                xy = np.column_stack((xx, yy)) / 8 + 0.0625
                actual = bound[g]
                tr = np.full(len(actual), -1, dtype="i4")
                cut = tr.copy()
                tr[tracks[g + "_rows"]] = tracks[g + "_track"]
                cut[tracks[g + "_rows"]] = tracks[g + "_cut"]
                trees = {}
                for row in np.unique(shaft):
                    pix = xy[shaft == row]
                    idx = int(tr[row])
                    if idx < 0:
                        raise ValueError(
                            "A captured physical shaft has no registered observed track"
                        )
                    if idx not in trees:
                        points = (
                            tracks["track_" + str(idx)] @ M[:, :3].T + M[:, 3] - off
                        )
                        segments = (
                            points[:-1, None]
                            + np.diff(points, axis=0)[:, None]
                            * np.linspace(0, 1, 16)[None, :, None]
                        )
                        trees[idx] = cKDTree(segments.reshape(-1, 2))
                    observed = trees[idx].query(pix)[0]
                    p = actual[row] @ M[:, :3].T + M[:, 3] - off
                    v = np.diff(p, axis=0)
                    delta = pix[:, None] - p[None, :-1]
                    t = np.clip((delta * v).sum(2) / (v * v).sum(1).clip(1e-12), 0, 1)
                    dist = np.linalg.norm(delta - v * t[:, :, None], axis=2)
                    k = dist.argmin(axis=1)
                    s = k + t[np.arange(len(k)), k] - cut[row]
                    store = correspondence.setdefault(idx, [[], []])
                    store[0].extend(observed)
                    store[1].extend(s)
            report["tracked_rays"] = sum(
                len(data[0]) for data in correspondence.values()
            )
            report["per_track"] = {
                str(idx): {
                    "rays": len(ds),
                    "median_to_own_observation_px": float(np.median(ds)),
                    "p90_to_own_observation_px": float(np.quantile(ds, 0.90)),
                    "fraction_before_support_cut": float(
                        (np.asarray(phase) < -0.5).mean()
                    ),
                    "median_knots_from_cut": float(np.median(phase)),
                }
                for idx, (ds, phase) in sorted(
                    correspondence.items(), key=lambda item: -len(item[1][0])
                )
            }
            result["areas"][name] = report
    json_file(trial / "traced-first-hits.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("trial", "observations", "trace"):
        parser.add_argument("--" + k, required=True)
    parser.add_argument("--comparison")
    parser.add_argument("--owners-file")
    inspect(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
