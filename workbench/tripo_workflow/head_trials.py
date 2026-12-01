"""Compare independent native head reconstructions against an approved photographic pack."""

import argparse
import html
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .. import blender, workspace
from ..likeness_audit.features import Landmarks
from . import bakeoff, packs
from .landmarks import detect, matte


def photo_trial(project, case, name):
    request = packs.read(case / "case.json")
    if name not in request["candidates"] or Path(name).name != name:
        raise ValueError("Select a named candidate from the trial")
    pack = workspace.local(project, request["reference_pack"])
    release = packs.read(
        packs.workfile(pack, request.get("photo_release", "owner-release.json"))
    )
    references = {
        view: (pack / "candidate" / (view + ".png"), digest)
        for view, digest in release["upload_sha256"].items()
    }
    for path, digest in references.values():
        if packs.sha(path) != digest:
            raise ValueError(f"Changed approved reference {path}")
    area = case / name
    area.mkdir(exist_ok=True)
    source = workspace.local(project, request["candidates"][name])
    digest = packs.sha(source)
    record = {"source": workspace.relative(project, source), "sha256": digest}
    cache = case / "raw-photography"
    cache.mkdir(exist_ok=True)
    native_file = area / "native.json"
    if native_file.exists() and packs.read(native_file)["sha256"] == digest:
        record["native"] = packs.read(native_file)["native"]
    else:
        record["native"] = blender.run(
            {"tripo_raw": "inspect", "source": str(source), "output": str(area)},
            timeout=240,
        )
        packs.write(native_file, record)
    frame, reg = bakeoff.measure_head_frame(
        project, "head-clean", record, cache, references=references
    )
    packs.write(area / "registration.json", reg)
    camera = packs.read(workspace.local(project, request["portrait_cameras"]))
    angles = {
        v: [camera[v]["yaw_deg"], camera[v]["pitch_deg"]] for v in request["views"]
    }
    raw, receipt = bakeoff.raw_photo(
        project,
        record,
        frame,
        request["resolution"],
        request["samples"],
        cache,
        camera_angles=angles,
    )
    packs.write(
        area / "photographs.json",
        {"folder": workspace.relative(project, raw), "request": receipt["request"]},
    )
    return raw


def screen_frame(source, target):
    """Fit one isotropic scale and translation. No mirroring, roll or face warping."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    src, dst = source - source.mean(0), target - target.mean(0)
    norm = np.sum(src**2)
    if norm <= 0:
        raise ValueError("Coincident camera anchors")
    scale = float(np.sum(src * dst) / norm)
    if not 0.4 < scale < 2.5:
        raise ValueError("Implausible portrait framing")
    x, y = target.mean(0) - scale * source.mean(0)
    return np.array([[scale, 0, x], [0, scale, y]])


def registered_trial(project, case, name, detector):
    request = packs.read(case / "case.json")
    area = case / name
    raw = workspace.local(project, packs.read(area / "photographs.json")["folder"])
    pack = workspace.local(project, request["reference_pack"])
    observations = {}
    landmarks = packs.read(pack / "overlay-case.json")["views"]
    marks = (
        packs.read(area / "feature-marks.json")
        if request.get("anatomical_frame")
        else {}
    )
    for view in request["views"]:
        folder = area / view
        folder.mkdir(exist_ok=True)
        target = np.asarray(
            Image.open(pack / "candidate" / (view + ".png")).convert("RGB")
        )
        photo = np.asarray(
            Image.open(pack / "proof" / view / "source.png").convert("RGB")
        )
        if request.get("anatomical_frame"):
            photo = target
        if target.shape != photo.shape:
            raise ValueError("Reference plate dimensions differ")
        rendered, opacity = bakeoff.plate(raw / (view + "-overcast.png"))
        source = np.asarray(rendered)
        if view in ("left", "right"):
            # Profile cameras often see only one canthus. Use the clean cranial
            # height above the nasal tip for scale, and the nasal tip for origin.
            _, ref_mask = matte(target)
            src, dst = (
                detect(rgb, mask, view)
                for rgb, mask in (
                    (source, np.asarray(opacity) > 127),
                    (target, ref_mask),
                )
            )

            def profile_anchors(points):
                nose = points["nose_tip"]
                return [nose, [nose[0], points["crown"][1]]]

            if marks:
                pairs = np.asarray(marks[view]["fit"], float)
                affine = screen_frame(pairs[:, 1], pairs[:, 0])
                method = "visible iris, nasal tip and lip seal"
            else:
                affine = screen_frame(profile_anchors(src), profile_anchors(dst))
                method = "profile nasal tip and crown elevation"
        else:
            src, dst = detector(source), detector(target)
            if src is None or dst is None:
                raise ValueError(f"Missing visible face landmarks in {view}")
            indices = [468, 473, 2, 13] if marks else [33, 133, 362, 263, 168]
            affine = screen_frame(src[indices], dst[indices])
            method = (
                "both iris centers, nasal base and lip seal"
                if marks
                else "four canthi and nasal root"
            )
        seam = int(round(target.shape[1] / 2))
        if view.startswith("front"):
            seam = round(float(dst[168, 0]))

        def aligned(im):
            return cv2.warpAffine(
                np.asarray(im),
                affine,
                (target.shape[1], target.shape[0]),
                flags=cv2.INTER_LANCZOS4,
                borderValue=(204, 204, 204),
            )

        img = aligned(rendered)
        clay = aligned(bakeoff.plate(raw / (view + "-clay.png"))[0])
        for label, data in (("overcast", img), ("clay", clay)):
            Image.fromarray(data).save(folder / (label + ".png"))
            split = data.copy()
            split[:, :seam] = photo[:, :seam]
            Image.fromarray(split).save(folder / (label + "-split.png"))
        difference = cv2.absdiff(photo, img)
        Image.fromarray(np.minimum(4 * difference.astype("u2"), 255).astype("u1")).save(
            folder / "diff-4x.png"
        )
        clean_diff = cv2.absdiff(target, img)
        if marks:
            Image.fromarray(cv2.addWeighted(target, 0.5, img, 0.5, 0)).save(
                folder / "overlay.png"
            )
        if view in ("left", "right") and marks:
            # A same-row comparison beside the underside of a chin can jump to the neck.
            # Measure only traced stations on the actual photographed outline.
            ref_edges = cv2.morphologyEx(
                ref_mask.astype("u1"), cv2.MORPH_GRADIENT, np.ones((3, 3), "u1")
            )
            trial_mask = matte(img)[1].astype("u1")
            trial_edges = cv2.morphologyEx(
                trial_mask, cv2.MORPH_GRADIENT, np.ones((3, 3), "u1")
            )
            ry, rx = np.nonzero(ref_edges)
            distances = cv2.distanceTransform(
                1 - trial_edges, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )
            errors = {}
            for group in ("lip", "chin", "jaw"):
                observed = []
                for x, y in landmarks[view]["stations"][group]:
                    distance_squared = (rx - x) ** 2 + (ry - y) ** 2
                    k = distance_squared.argmin()
                    if distance_squared[k] <= 12**2:
                        observed.append(distances[ry[k], rx[k]])
                if observed:
                    errors[group + "_outline"] = float(np.mean(observed))
        elif view in ("left", "right"):
            silhouettes = []
            for mask in (ref_mask, matte(img)[1]):
                edge = (
                    mask.argmax(1)
                    if view == "left"
                    else mask.shape[1] - 1 - mask[:, ::-1].argmax(1)
                )
                silhouettes.append(edge)
            displacement = abs(silhouettes[0] - silhouettes[1])
            errors = {
                group: float(
                    np.mean(
                        [displacement[y] for _, y in landmarks[view]["stations"][group]]
                    )
                )
                for group in ("lip", "chin", "jaw")
            }
        else:
            held = detector(img)
            if held is None:
                raise ValueError(f"Missing landmarks after registration in {view}")
            groups = {
                "jaw": [172, 136, 150, 152, 379, 365, 397],
                "mouth": [61, 291, 0, 17],
                "eyes": [159, 145, 386, 374],
                "alar": [98, 327],
                "malar": [123, 352],
            }
            errors = {
                key: float(np.linalg.norm(dst[ids] - held[ids], axis=1).mean())
                for key, ids in groups.items()
            }
        if marks:
            scale, translation = affine[0, 0], affine[:, 2]
            # Manual observations include the ear lobe, which is outside the face mesh detector.
            for label, (reference_xy, raw_xy) in marks[view].get("checks", {}).items():
                delta = scale * np.asarray(raw_xy) + translation - reference_xy
                errors[label + "_dy"] = float(delta[1])
                errors[label + "_dx"] = float(delta[0])
            if view not in ("left", "right"):
                errors["chin_height_dy"] = float(held[152, 1] - dst[152, 1])
                errors["jaw_width_delta"] = float(
                    np.ptp(held[[172, 397], 0]) - np.ptp(dst[[172, 397], 0])
                )
                errors["upper_lid_height_dy"] = float(
                    np.mean(held[[159, 386], 1] - dst[[159, 386], 1])
                )
                errors["brow_height_dy"] = float(
                    np.mean(held[[70, 300, 107, 336], 1] - dst[[70, 300, 107, 336], 1])
                )

                def brow_angles(points):
                    line = points[[70, 300]] - points[[107, 336]]
                    return np.degrees(np.arctan2(line[:, 1], abs(line[:, 0])))

                brow_angle_delta = (brow_angles(held) - brow_angles(dst)).tolist()
        observations[view] = {
            "registration": method,
            "feature_error_px": errors,
            "matrix": affine.tolist(),
            "photo_split_x": seam,
            **(
                {"brow_angle_delta_deg": brow_angle_delta}
                if marks and view not in ("left", "right")
                else {}
            ),
            "clean_reference_mae_rgb_full_frame": float(clean_diff.mean()),
        }
    packs.write(area / "alignment.json", observations)


def review(project, case):
    request = packs.read(case / "case.json")
    pack = workspace.local(project, request["reference_pack"])
    detector = Landmarks()
    try:
        for name in request["candidates"]:
            registered_trial(project, case, name, detector)
    finally:
        detector.close()
    if request.get("anatomical_frame"):
        packs.write(
            case / "feature-residuals.json",
            {
                name: packs.read(case / name / "alignment.json")
                for name in request["candidates"]
            },
        )
    rows = []
    scale = 215
    names = list(request["candidates"])
    cols = 1 + 2 * len(names)
    grid = Image.new(
        "RGB", (cols * scale, len(request["views"]) * (scale + 26)), "#ecebe8"
    )
    draw = ImageDraw.Draw(grid)
    for i, view in enumerate(request["views"]):
        from os.path import relpath

        ref = (
            (pack / "candidate" / (view + ".png"))
            if request.get("anatomical_frame")
            else (pack / "proof" / view / "source.png")
        )
        files = [(f"Reference · {view}", ref)]
        for n in names:
            files += [
                (n + " · PBR", case / n / view / "overcast.png"),
                (n + " · clay", case / n / view / "clay.png"),
            ]
        links = []
        for j, (label, path) in enumerate(files):
            with Image.open(path) as im:
                grid.paste(
                    im.convert("RGB").resize((scale, scale), Image.Resampling.LANCZOS),
                    (j * scale, i * (scale + 26) + 25),
                )
            draw.text((j * scale + 4, i * (scale + 26) + 5), label, fill="#222")
            relative = Path(relpath(path, case)).as_posix()
            links.append(
                f'<figure><a href="{html.escape(relative)}"><img src="{html.escape(relative)}"></a><figcaption>{html.escape(label)}</figcaption></figure>'
            )
        detail = " · ".join(
            f'<a href="{n}/{view}/{key}.png">{n} {key}</a>'
            for n in names
            for key in (
                ("overcast-split", "clay-split", "diff-4x", "overlay")
                if request.get("anatomical_frame")
                else ("overcast-split", "clay-split", "diff-4x")
            )
        )
        rows.append(f"<h2>{view}</h2><div>{''.join(links)}</div><p>{detail}</p>")
    grid.save(case / "contact-sheet.jpg", quality=95)
    verdict = ""
    if (case / "selection.json").is_file():
        choice = packs.read(case / "selection.json")
        record = packs.read(case / choice["winner"] / "native.json")
        if choice["source_sha256"] != record["sha256"]:
            raise ValueError("Selection belongs to a different native mesh")
        verdict = f'<p><b>{html.escape(choice["winner"])}</b> {html.escape(choice["decision"])} <a href="selection.json">Selection receipt</a></p>'
    if request.get("anatomical_frame"):
        verdict += '<p><a href="feature-residuals.json">Five-view feature residuals</a>. Signed vertical errors are positive below the photographic feature. Manual profile and ear picks are approximate.</p>'
        for rel in request.get("provider_failures", []):
            error = packs.read(packs.workfile(case, rel))
            verdict += f'<p>{html.escape(Path(rel).parent.name)} · {html.escape(error["generator"])} returned HTTP {int(error["http_status"])} ({html.escape(error["error_type"])}). <a href="{html.escape(rel, quote=True)}">Provider receipt</a></p>'
    for name in names:
        verdict += f' <a href="{name}/alignment.json">{html.escape(name)} registration and residuals</a>'
    diff_note = (
        "The 4× RGB difference uses the approved bare photograph and includes lighting differences."
        if request.get("anatomical_frame")
        else "The 4× RGB difference includes lighting and removed hair."
    )
    (case / "review.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Native head trials</title><style>body{font:16px system-ui;margin:3%;background:#eee}div{display:flex}figure{margin:3px;flex:1;min-width:0}img{width:100%}</style><h1>Native head trials</h1>'
        + verdict
        + f"<p>Photographic source and Cycles renderings. Each view uses one isotropic scale and translation on both PBR and clay. {diff_note}</p>"
        + "".join(rows),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("case", type=Path)
    parser.add_argument("action", choices=["photo", "review"])
    parser.add_argument("candidate", nargs="?")
    args = parser.parse_args()
    if args.action == "photo":
        photo_trial(args.project, args.case, args.candidate)
    else:
        review(args.project, args.case)
