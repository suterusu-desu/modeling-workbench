"""Audit native photographic splits with a single uniform camera scale and translation."""

from pathlib import Path

import numpy as np


def uniform_camera(rendered, photographed):
    a, b = np.asarray(rendered, float), np.asarray(photographed, float)
    ac, bc = a - a.mean(0), b - b.mean(0)
    denominator = np.sum(ac * ac)
    if len(a) < 3 or denominator < 1 or a.shape != b.shape:
        raise ValueError("Camera calibration needs distinct corresponding anchors")
    scale = np.sum(ac * bc) / denominator
    return float(scale), b.mean(0) - scale * a.mean(0)


def through_rigid_registration(camera, rotation, offset):
    """Express a target camera in source space for row vectors mapped by x @ R + offset."""
    rotation, offset = np.asarray(rotation), np.asarray(offset)
    if (
        not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or np.linalg.det(rotation) < 0
    ):
        raise ValueError("Expected a rigid camera registration")
    projection = np.asarray(camera["projection"])
    basis = projection[:, :3] @ rotation.T
    translation = projection[:, 3] + projection[:, :3] @ offset
    return dict(
        camera,
        projection=np.column_stack((basis, translation)).tolist(),
        toward_camera=(rotation @ camera["toward_camera"]).tolist(),
    )


def audit(root):
    from ..tripo_workflow import packs

    root = Path(root)
    specs = packs.read(root / "registration-marks.json")
    cameras = packs.read(root / "studio-cameras.json")
    report = {}
    for view, row in specs.items():
        cam = dict(cameras[view])
        points = row["points"]
        scale, shift = 1.0, np.zeros(2)
        accepted = False
        stats = {}
        if row["fit"]:
            fit = np.array([points[k] for k in row["fit"]])
            scale, shift = uniform_camera(fit[:, 1], fit[:, 0])
            check = np.array([v for k, v in points.items() if k not in row["fit"]])
            if len(check) < 3:
                raise ValueError("Reserve at least three independent anatomical checks")
            before = np.linalg.norm(check[:, 0] - check[:, 1], axis=1)
            after = np.linalg.norm(check[:, 0] - (scale * check[:, 1] + shift), axis=1)
            accepted = np.median(after) < np.median(before) and np.max(after) < np.max(
                before
            )
            stats = dict(
                check_before_px=float(np.median(before)),
                check_trial_px=float(np.median(after)),
            )
        if accepted:
            matrix = np.asarray(cam["projection"]) * scale
            matrix[:, 3] += shift
            cam.update(
                projection=matrix.tolist(),
                pixel_scale_per_m=cam["pixel_scale_per_m"] * scale,
            )
        # Old residuals were attached before later camera refinement.
        for key in ("landmark_residual_px", "outline_median_residual_px"):
            cam.pop(key, None)
        cameras[view] = cam
        report[view] = dict(
            trial_scale=scale,
            trial_translation_px=shift.tolist(),
            accepted=bool(accepted),
            applied_scale=scale if accepted else 1.0,
            divider_x=row["divider"],
            fitted=row["fit"],
            points={
                k: dict(
                    photo=a,
                    rendered=b,
                    adjusted=(scale * np.array(b) + shift).tolist() if accepted else b,
                    original_error_px=float(np.linalg.norm(np.subtract(a, b))),
                )
                for k, (a, b) in points.items()
            },
            **stats,
        )
    packs.write(root / "face-cameras.json", cameras)
    packs.write(root / "registration-audit.json", report)
    return report


def render_check(original, corrected, row):
    """Locate the marked image patches again on a separately rendered camera."""
    import cv2

    before = np.asarray(original.convert("L"))
    after = np.asarray(corrected.convert("L"))
    half = round(31 * row["applied_scale"]) // 2
    radius = half + 8
    measured = {}
    errors = []
    for tag, point in row["points"].items():
        x, y = np.rint(point["rendered"]).astype(int)
        ex, ey = np.rint(point["adjusted"]).astype(int)
        tile = before[y - 15 : y + 16, x - 15 : x + 16]
        window = after[ey - radius : ey + radius + 1, ex - radius : ex + radius + 1]
        if tile.shape != (31, 31) or window.shape != (2 * radius + 1, 2 * radius + 1):
            continue
        tile = cv2.resize(
            tile, (2 * half + 1, 2 * half + 1), interpolation=cv2.INTER_AREA
        )
        response = cv2.matchTemplate(window, tile, cv2.TM_CCOEFF_NORMED)
        _, score, _, offset = cv2.minMaxLoc(response)
        center = np.array([ex, ey]) + offset - 8
        error = float(np.linalg.norm(center - point["photo"]))
        measured[tag] = dict(
            correlation=score, observed_center=center.tolist(), photo_error_px=error
        )
        if tag not in row["fitted"] and score >= 0.85:
            errors.append(error)
    return dict(
        points=measured,
        matched_checks=len(errors),
        observed_holdout_median_px=float(np.median(errors)) if errors else None,
    )


def review(root):
    from ..tripo_workflow import packs

    """Keep raw pixels and the registered camera renders available under a movable wipe."""
    import html
    import os
    from PIL import Image, ImageDraw, ImageChops
    from ..tripo_workflow.bakeoff import plate

    root = Path(root)
    report = packs.read(root / "registration-audit.json")
    cfg = packs.read(root / "case.json")
    folder = root / "alignment"
    folder.mkdir(exist_ok=True)
    url = lambda path: html.escape(
        os.path.relpath(path, root).replace(os.sep, "/"), quote=True
    )
    panels = []
    readback = {}
    for view, row in report.items():
        src = Path(cfg["pack"]) / "normalized" / (view + ".png")
        old = root / "ridge/studio" / (view + ".png")
        new = root / "face-camera/studio" / (view + ".png") if row["accepted"] else old
        photo, photo_render = [plate(p)[0] for p in (src, new)]
        if photo.size != photo_render.size:
            raise ValueError("Wipe frame dimensions differ")
        if row["accepted"]:
            readback[view] = render_check(plate(old)[0], photo_render, row)
        result = photo_render.copy()
        x = row["divider_x"]
        result.paste(photo.crop((0, 0, x, photo.height)), (0, 0))
        split = folder / (view + "-split.png")
        result.save(split)
        overlay = Image.blend(photo, photo_render, 0.50)
        draw = ImageDraw.Draw(overlay)
        for tag, pts in row["points"].items():
            a, b = pts["photo"], pts["adjusted"]
            draw.line([tuple(a), tuple(b)], fill="white", width=1)
            for p, color in [(a, "cyan"), (b, "orange")]:
                draw.ellipse(
                    (p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3), outline=color, width=2
                )
        guide = folder / (view + "-overlay.png")
        overlay.save(guide)
        delta = folder / (view + "-diff-4x.png")
        ImageChops.difference(photo, photo_render).point(
            lambda p: min(255, 4 * p)
        ).save(delta)
        note = (
            "Two visible ear lobes give a position check. Scale is underconstrained."
            if not row["fitted"]
            else f"Independent check points had a median offset of {row['check_before_px']:.1f} px. "
            f"The trial camera at {row['trial_scale'] * 100:.1f}% gave {row['check_trial_px']:.1f} px. "
            + (
                "This wipe uses the refitted camera."
                if row["accepted"]
                else "This wipe uses the original camera."
            )
        )
        if view in readback and readback[view]["matched_checks"]:
            observed = readback[view]["observed_holdout_median_px"]
            note += f" Checking the actual rerender gave a median of {observed:.1f} px."
        slider = 100 * x / photo.width
        panels.append(f"""<section><h2>{html.escape(view)}</h2><p>{note}</p>
        <div class="wipe" style="--cut:{slider:.2f}%"><img src="{url(new)}" alt="Native rendered portrait"><img class="photo" src="{url(src)}" alt="Photograph"><span></span></div>
        <label>Wipe position <input aria-label="{view} wipe position" type="range" min="0" max="100" step=".1" value="{slider:.2f}" oninput="this.parentElement.previousElementSibling.style.setProperty('--cut',this.value+'%')"></label>
        <p><a href="{url(split)}">Native split</a> · <a href="{url(guide)}">Landmark overlay</a> · <a href="{url(delta)}">4× difference</a> · <a href="{url(old)}">Original camera render</a></p></section>""")
    packs.write(root / "camera-render-check.json", readback)
    header = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Veteran · split alignment</title>
    <style>body{max-width:1000px;margin:40px auto;padding:0 20px;background:#171a1d;color:#e4e6e7;font:16px/1.5 system-ui}a{color:#b9dfd0}.wipe{position:relative;background:#ccc}.wipe img{display:block;width:100%}.wipe .photo{position:absolute;inset:0;clip-path:inset(0 calc(100% - var(--cut)) 0 0)}.wipe span{position:absolute;top:0;bottom:0;left:var(--cut);border-left:1px solid white}input{width:min(70%,550px)}section{margin:3em 0}</style>
    <h1>Split alignment</h1><p>The photo is on the left. Drag the divider across the same anatomical feature. The overlays mark the photographed point in cyan and the rendered point in orange. Visible landmark picks are approximate.</p>
    <p>Each camera trial changes magnification and framing together. Wipes use the new camera only where both median and maximum held-out errors improve. The photographs and native renders retain their original pixels.</p>"""
    (root / "alignment.html").write_text(header + "".join(panels), encoding="utf8")
