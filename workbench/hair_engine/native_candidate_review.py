"""Matched six-view stills, coverage and native macro diagnostics for the combined scalp."""

import html
from pathlib import Path

import cv2
import numpy as np

from ..strand_lss import json_file
from ..trials import fingerprint
from .image_flow import orientation_field
from .registration import photo_mask
from .review import compare, load, read, rgba_over_gray, strip


def _structure(photo, image, mask):
    width = max(int(np.ptp(np.where(mask)[1])), 2)
    source_angle, source_conf = orientation_field(
        cv2.cvtColor(photo, cv2.COLOR_BGR2RGB), mask, width
    )
    angle, conf = orientation_field(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), mask, width)
    shared = mask & (source_conf >= 0.3) & (conf >= 0.3)
    # Axes are unoriented. The sign of the double-angle cosine distinguishes
    # perpendicular directions and must survive the error calculation.
    error = 0.5 * np.rad2deg(
        np.arccos(np.cos(2 * (source_angle[shared] - angle[shared])).clip(-1, 1))
    )
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype("f4")
    band = cv2.GaussianBlur(y, (0, 0), 1.1) - cv2.GaussianBlur(y, (0, 0), 4.2)
    return {
        "valid_direction_px": len(error),
        "appearance_axis_median_deg": float(np.median(error)) if len(error) else None,
        "luminance_p99": float(np.percentile(y[mask], 99)),
        "lock_band_rms": float(band[mask].std()),
    }


def publish(root):
    root = Path(root)
    plan = read(root / "proof-plan.json")
    floor = Path(plan["source"])
    cases = read(plan["camera_file"])
    native = read(root / "reopen.json")
    scene_sha = fingerprint(root / "full-head.blend")
    if native["blend_sha256"] != scene_sha:
        raise ValueError("Reopen receipt does not describe current groom")
    out = root / "proof-plates"
    out.mkdir(exist_ok=True)
    metrics, sections = {}, []
    macros = plan.get(
        "macros", {name: patch for name, patch in plan["patches"].items()}
    )
    for v, camera in cases.items():
        photo, target = photo_mask(Path(plan["haired"]) / (v + ".png"))
        image = rgba_over_gray(load(root / "renders" / (v + ".png")))
        legacy = rgba_over_gray(load(floor / "renders" / (v + ".png")))
        opacity = load(root / "matte" / (v + ".png"))[..., 3] / 255
        old_opacity = load(floor / "matte" / (v + ".png"))[..., 3] / 255
        for stage in ("renders", "matte"):
            imfile = root / stage / (v + ".png")
            r = read(imfile.with_suffix(".json"))
            if (
                r["blend_sha256"] != scene_sha
                or r["camera"] != camera
                or r["samples"] != 384
                or r["device"] != "CPU"
                or r["denoised"]
                or r["filter_width"] != 0.75
                or fingerprint(imfile) != r["image_sha256"]
            ):
                raise ValueError("Unmatched native capture for " + v + " " + stage)
        intersection = target & (opacity >= 0.8) & (old_opacity >= 0.8)
        intersection = cv2.erode(
            intersection.astype("u1"),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        ).astype(bool)
        delta = cv2.absdiff(photo, image)
        matte = np.full_like(image, 23)
        hit = opacity >= 0.5
        matte[hit & target] = (72, 167, 82)
        matte[target & ~hit] = (46, 61, 224)
        matte[hit & ~target] = (198, 50, 190)
        metrics[v] = {
            "released_coverage": compare(target, old_opacity),
            "combined_coverage": compare(target, opacity),
            "common_hair_px": int(intersection.sum()),
            "RGB_L1_common": float(delta[intersection].mean()),
            "release_RGB_L1_common": float(
                cv2.absdiff(photo, legacy)[intersection].mean()
            ),
            "appearance": {
                k: _structure(photo, im, intersection)
                for k, im in (
                    ("target", photo),
                    ("released", legacy),
                    ("combined", image),
                )
            },
        }
        diff = cv2.convertScaleAbs(delta, alpha=4)
        strip(
            out / (v + ".png"),
            [("Roll-02", photo), ("Released groom", legacy), ("Combined groom", image)],
        )
        strip(
            out / (v + "-diagnostics.png"),
            [("Target", photo), ("Hair occupancy", matte), ("Absolute diff 4x", diff)],
        )
        name = html.escape(v)
        sections.append(
            f'<section><h2>{name}</h2><a href="proof-plates/{name}.png"><img src="proof-plates/{name}.png" alt="{name} matched portraits"></a><p><a href="proof-plates/{name}-diagnostics.png">Coverage and 4× RGB difference</a> · <a href="renders/{name}.png">Native beauty</a> · <a href="matte/{name}.png">Native matte</a></p></section>'
        )
        for name, mc in macros.items():
            if v != mc["view"]:
                continue
            x, y, x1, y1 = mc["box"]
            strip(
                out / (name + "-macro.png"),
                [
                    (lab, im[y:y1, x:x1])
                    for lab, im in (
                        ("Target", photo),
                        ("Released", legacy),
                        ("Combined", image),
                        ("4x difference", diff),
                    )
                ],
            )
    json_file(root / "proof-metrics.json", metrics)
    from .native_proof import _measure

    full_optics = _measure(root, plan, "final", full_frame=True)
    json_file(root / "final-optics.json", full_optics)
    nav = " · ".join(
        f'<a href="proof-plates/{html.escape(k)}-macro.png">{html.escape(k)}</a>'
        for k in macros
    )
    header = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Combined scalp groom</title><style>body{background:#eeede8;color:#253236;max-width:1120px;margin:32px auto;padding:0 4vw;font:16px/1.5 system-ui}h1,h2{letter-spacing:-.035em}img{width:100%;height:auto}a{color:#215b62}section{margin:36px 0}</style><h1>Combined scalp groom</h1><p>Each view uses one locked camera. The released and combined grooms share the native CPU Cycles studio, 384 samples and a 0.75 px filter. Open plates for original pixel spacing.</p>'
    links = '<p><a href="proof-metrics.json">Per-view measurements</a> · <a href="optical-selection.json">Frontal highlight trials</a> · <a href="final-optics.json">Full-frame optical remeasurement</a> · <a href="reopen.json">Native reopen</a> · <a href="native-parity.json">Bound strands and shader inputs</a></p>'
    available = [
        ("full-head.blend", "Native Blender groom"),
        ("groom.glb", "Bureau groom"),
        ("rtxcr/DampRibbons.gltf", "RTXCR damp locks"),
        ("lss-proof.json", "Exchange read-back"),
        ("guide-refit.json", "Rerouted guide owners"),
        ("five-poses.json", "Five-pose clearance"),
    ]
    links += (
        "<p>"
        + " · ".join(
            f'<a href="{path}">{label}</a>'
            for path, label in available
            if (root / path).is_file()
        )
        + "</p>"
    )
    selection = read(root / "optical-selection.json")
    checked = selection["protected_highlights_passed"]
    clamp = (
        "A frontal and held-out physical A/B determined this choice."
        if checked is None
        else (
            "The measured frontal highlight limit passed."
            if checked
            else "The frontal highlight measurement is held for review."
        )
    )
    state = f"<p>{clamp} This groom uses the {html.escape(selection['selected'])} optical allocation. Appearance awaits visual sign-off.</p>"
    (root / "review.html").write_text(
        header
        + state
        + links
        + "<h2>Native macros</h2><p>"
        + nav
        + "</p>"
        + "".join(sections)
        + "</html>",
        encoding="utf8",
    )
