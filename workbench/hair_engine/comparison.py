"""Native-camera comparison of a patch refinement with its frozen control."""

from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.spatial import cKDTree
from ..strand_binding import unit
from ..strand_lss import json_file
from ..trials import fingerprint
from .ribbon import arc_fraction
from .review import load, read, rgba_over_gray, strip


def visible(weights, target):
    alpha = weights.sum(2)
    hits = weights[target]
    total = hits.sum(axis=0, dtype=float)
    missing = (target & (alpha < 0.5)).astype("u1")
    _, _, stats, _ = cv2.connectedComponentsWithStats(missing, 8)
    return {
        "visible_undercoat_share": float(total[0] / total.sum()),
        "visible_canopy_share": float(total[1:].sum() / total.sum()),
        "first_hit_mass_per_photo_pixel": (total / len(hits)).tolist(),
        "hair_recall": float((alpha[target] >= 0.5).mean()),
        "largest_missing_component_px": int(stats[1:, cv2.CC_STAT_AREA].max(initial=0)),
    }


def sections(root, cfg):
    rows = {}
    with (
        np.load(root / "ordered-sections.npz") as sec,
        np.load(root / "bound.npz") as group,
    ):
        canopy, locks = group["DampRibbons"], group["DampRibbons_lock"] // 10
        hero, hero_locks = group["Heroes"], group["Heroes_lock"] // 10
        for patch, spec in cfg["patches"].items():
            for i in range(len(spec["paths"])):
                key = patch + str(i)
                c, w, h, wide, up = (
                    sec[key + "_" + n] for n in ("c", "a", "b", "e1", "e2")
                )
                s = arc_fraction(c)
                t = unit(np.diff(c, axis=0))
                angles = np.rad2deg(np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1)))
                distal = s >= 0.6
                ratio = [float(axis[-1] / np.interp(0.6, s, axis)) for axis in (w, h)]
                fam = i + (0 if patch == "A" else 100)
                # The settled streams must really converge, including stagger.
                # Test world-space spread across actual endpoints relative to
                # the cross section in the body of the same lock.
                fibres = canopy[locks == fam]
                center = fibres.mean(0)
                local_t = unit(np.gradient(center, axis=0))
                offset = fibres - center
                axial = np.sum(offset * local_t, axis=2)
                spread = np.sqrt(
                    np.mean(
                        np.sum((offset - axial[:, :, None] * local_t) ** 2, axis=2),
                        axis=0,
                    )
                )
                heroes = hero[hero_locks == fam]
                # Distance to an ellipse swept along the fitted centerline.
                # Exclude only the hidden scalp-to-crest connection.
                fine = np.linspace(0, 1, 12 * len(s))
                stations = np.stack([np.interp(fine, s, v) for v in c.T], axis=-1)
                flyaway = []
                if len(heroes):
                    q = heroes[:, 14:].reshape(-1, 3)
                    _, ix = cKDTree(stations).query(q)
                    off = q - stations[ix]
                    ew = np.stack([np.interp(fine[ix], s, v) for v in wide.T], axis=-1)
                    en = np.stack([np.interp(fine[ix], s, v) for v in up.T], axis=-1)
                    du = np.maximum(
                        abs(np.sum(off * ew, axis=1)) - np.interp(fine[ix], s, w), 0
                    )
                    dv = np.maximum(
                        abs(np.sum(off * en, axis=1)) - np.interp(fine[ix], s, h), 0
                    )
                    flyaway = (1000 * np.hypot(du, dv)).tolist()
                rows[key] = dict(
                    distal_width_and_depth_monotone=all(
                        np.all(np.diff(a[distal]) <= 1.0e-8) for a in (w, h)
                    ),
                    tip_to_shoulder_axes=ratio,
                    max_center_turn_deg=float(angles.max()),
                    tip_heading_change_deg=float(
                        np.rad2deg(
                            np.arccos(
                                np.clip(t[-1] @ t[round(0.72 * (len(t) - 1))], -1, 1)
                            )
                        )
                    ),
                    settled_tip_spread_to_body=float(
                        spread[-1] / max(spread[int(0.55 * len(spread))], 1.0e-9)
                    ),
                    settled_transverse_tip_rms_mm=float(spread[-1] * 1000),
                    settled_axial_tip_stagger_p95_mm=float(
                        np.percentile(abs(axial[:, -1]), 95) * 1000
                    ),
                    hero_envelope_offset_p95_mm=float(np.percentile(flyaway, 95))
                    if flyaway
                    else None,
                )
    return rows


def publish_comparison(root, cfg):
    control = Path(cfg["previous_proof"])
    report = {
        "frozen_control": str(control),
        "patches": {},
        "sections": sections(root, cfg),
    }
    crops = [
        ("previous", control, root / "control-mattes"),
        ("polished", root, root / "layer-mattes"),
    ]
    for label, scene, mattes in crops:
        receipt = read(mattes / "capture.json")
        if (
            receipt["blend"] != fingerprint(scene / "two-patch.blend")
            or receipt["samples"] != 384
            or any(
                receipt.get("weights_sha256", {}).get(k)
                != fingerprint(mattes / (k + "-layers.npy"))
                for k in cfg["patches"]
            )
        ):
            raise ValueError(
                "Layer visibility must come from its certified 384-sample scene"
            )
    for k, spec in cfg["patches"].items():
        x, y, r, b = spec["box"]
        old_spec = read(control / "case.json")["patches"][k]
        if old_spec["box"] != spec["box"] or old_spec["roi"] != spec["roi"]:
            raise ValueError(
                "Control and refinement require identical crop and evaluation windows"
            )
        m = (
            load(root / "registration" / (spec["view"] + "-target.png"), 0)[y:b, x:r]
            > 0
        )
        photo = load(Path(cfg["haired"]) / (spec["view"] + ".png"), cv2.IMREAD_COLOR)[
            y:b, x:r
        ]
        masks = []
        views = []
        ids = []
        row = {}
        for label, run, matte_dir in crops:
            weights = np.load(matte_dir / (k + "-layers.npy"))
            im = rgba_over_gray(load(run / "renders" / (k + "-settled.png")))
            masks.append(weights.sum(2) > 0.87)
            views.append(im)
            ids.append(np.uint8(np.clip(weights[:, :, ::-1], 0, 1) * 255))
            row[label] = {}
            boxes = {"patch": spec["roi"], "detail": spec["audit_box"]}
            if "gap_box" in spec:
                boxes["upper_part"] = spec["gap_box"]
            for region, box in boxes.items():
                l, t, rr, bb = box
                window = np.s_[t - y : bb - y, l - x : rr - x]
                row[label][region] = visible(weights[window], m[window])
            if "secondary_trace" in spec:
                spacing = int(round(spec["secondary_trace"]["spacing_px"]))
                l, _, rr, _ = spec["audit_box"]
                y_index = np.arange(len(weights))[:, None]
                bed = np.where(weights[:, :, 0] >= 0.5, y_index, -1).max(0)
                canopy = np.where(weights[:, :, 1:].sum(2) >= 0.5, y_index, -1).max(0)
                columns = slice(l - x, rr - x)
                local = maximum_filter1d(canopy, 2 * spacing + 1)[columns]
                row[label]["outer_bed"] = dict(
                    traced_tip_spacing_px=spacing,
                    max_bed_extension_beyond_adjacent_tips_px=int(
                        np.max(bed[columns] - local)
                    ),
                    individual_columns_showing_bed_between_tips=int(
                        np.sum(bed[columns] > canopy[columns])
                    ),
                )
        shared = m & masks[0] & masks[1]
        row["matched_hair_pixels"] = int(shared.sum())
        row["detail_box"] = spec["audit_box"]
        for label, im in zip(
            ("photograph", "previous", "polished"), [photo, *views], strict=True
        ):
            lum = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[shared]
            row.setdefault(label, {})["luma_p10_p50_p90_p99"] = np.percentile(
                lum, [10, 50, 90, 99]
            ).tolist()
            row[label]["mean_abs_rgb_on_shared_hair"] = float(
                cv2.absdiff(photo, im)[shared].mean()
            )
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype("f4")
            fine = cv2.GaussianBlur(gray, (0, 0), 0.55) - cv2.GaussianBlur(
                gray, (0, 0), 2.0
            )
            row[label]["fine_glint_contrast_p90"] = float(
                np.percentile(abs(fine[shared]), 90)
            )
        strip(
            root / "plates" / (k + "-before-after.png"),
            [
                ("Roll-02", photo),
                ("Previous", views[0]),
                ("Polished", views[1]),
                (
                    "4x photo diff",
                    np.minimum(
                        255, 4 * cv2.absdiff(photo, views[1]).astype(int)
                    ).astype("u1"),
                ),
            ],
        )
        strip(
            root / "plates" / (k + "-visible-layers.png"),
            [("Previous", ids[0]), ("Polished", ids[1])],
        )
        report["patches"][k] = row
    json_file(root / "canopy-comparison.json", report)
    return report
