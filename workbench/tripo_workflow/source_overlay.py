"""Prepare and inspect native-resolution in-place edits before a multiview submission."""

import argparse
import html
import os
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image

from ..likeness_audit.features import similarity
from .landmarks import matte
from .packs import read, sha, write
from .qa import detail

FEATURES = ("nose", "brow-eye", "lip", "chin", "jaw", "ear")
FACE_VIEWS = ("front", "left", "right", "front-left", "front-right")


def polygon_weight(shape, polygons, feather):
    """Feather inward only. Pixels outside the inspected source regions stay excluded."""
    mask = np.zeros(shape[:2], np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [np.rint(polygon).astype("i4")], 1)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    t = np.minimum(distance / max(1, feather), 1)
    return t * t * (3 - 2 * t)


def locked_edit(reference, edit, polygons, feather=8):
    if reference.shape != edit.shape:
        raise ValueError("A pixel lock requires identical native canvases")
    weight = polygon_weight(edit.shape, polygons, feather)[..., None]
    return np.rint(edit + weight * (reference.astype(float) - edit)).astype("u1")


def correspond(reference, edit, stations, radius=11, search=16):
    """Native patch translations with a reverse match and an isolated correlation peak."""
    h, w = reference.shape[:2]
    if edit.shape != reference.shape:
        raise ValueError("Correspondence requires equal canvases")
    a, b = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (reference, edit)]

    def track(src, dst, x, y):
        n = radius + search
        if x < n or y < n or x + n >= w or y + n >= h:
            return None
        patch = src[y - radius : y + radius + 1, x - radius : x + radius + 1]
        identical = dst[y - radius : y + radius + 1, x - radius : x + radius + 1]
        if patch.std() >= 4 and np.array_equal(patch, identical):
            return np.zeros(2, dtype=int)
        if patch.std() < 4:
            return None
        area = dst[y - n : y + n + 1, x - n : x + n + 1]
        scores = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (ix, iy) = cv2.minMaxLoc(scores)
        if peak < 0.72 or min(ix, iy) == 0 or max(ix, iy) == 2 * search:
            return None
        competitors = scores.copy()
        competitors[max(iy - 2, 0) : iy + 3, max(ix - 2, 0) : ix + 3] = -1
        if peak - competitors.max() < 0.025:
            return None
        return np.array([ix, iy]) - search

    results = []
    for xy in stations:
        x, y = np.rint(xy).astype(int)
        delta = track(a, b, x, y)
        reverse = None if delta is None else track(b, a, x + delta[0], y + delta[1])
        verified = reverse is not None and np.linalg.norm(delta + reverse) <= 1
        results.append(
            {
                "source_px": [int(x), int(y)],
                "delta_px": delta.tolist() if verified else None,
                "distance_px": float(np.linalg.norm(delta)) if verified else None,
            }
        )
    return results


def overlay_images(source, image):
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (source, image)]
    a, b = [cv2.Canny(cv2.GaussianBlur(im, (5, 5), 1), 25, 65) for im in gray]
    return {
        "side-by-side": np.concatenate((source, image), axis=1),
        "overlay": cv2.addWeighted(source, 0.5, image, 0.5, 0),
        "contours": np.stack((a, b, b), axis=-1),
        "diff-4x": np.minimum(cv2.absdiff(source, image).astype(int) * 4, 255).astype(
            "u1"
        ),
    }


def profile_alignment(left, right, width, anchors):
    common = [k for k in left if k in right]
    a = {k: np.array([width - 1 - left[k][0], left[k][1]]) for k in common}
    matrix = similarity([a[k] for k in anchors], [right[k] for k in anchors])
    residuals = {
        k: float(np.linalg.norm(matrix[:, :2] @ v + matrix[:, 2] - right[k]))
        for k, v in a.items()
    }
    return matrix, residuals


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def prepare_case(root, spec):
    records = {}
    for view, entry in spec["views"].items():
        if view not in (*FACE_VIEWS, "back"):
            raise ValueError(f"Unexpected portrait view {view!r}")
        source_path, edit_path = [root / entry[k] for k in ("source", "edit")]
        if (
            sha(source_path) != entry["source_sha256"]
            or sha(edit_path) != entry["edit_sha256"]
        ):
            raise ValueError(f"Source or in-place edit changed for {view}")
        source, raw = rgb(source_path), rgb(edit_path)
        # Normalize only the generated backdrop before restoring the inspected pixels.
        cleaned, _ = matte(raw)
        reference = source
        if entry.get("normalize_source_background"):
            reference, _ = matte(source)
        result = locked_edit(reference, cleaned, entry["keep"])
        if "frame" in entry:
            frame = entry["frame"]
            m = np.asarray(frame["matrix"], float)

            ref_full, result = (
                cv2.warpAffine(
                    im,
                    m,
                    tuple(frame["size"]),
                    flags=cv2.INTER_LINEAR,
                    borderValue=(204, 204, 204),
                )
                for im in (reference, result)
            )
            if "neck" in frame:
                neck = rgb(root / frame["neck"])
                if sha(root / frame["neck"]) != frame["neck_sha256"]:
                    raise ValueError("Neck plate changed")
                if "neck_registration" in frame:
                    pairs = frame["neck_registration"]
                    neck = cv2.warpAffine(
                        neck,
                        similarity(pairs["source"], pairs["target"]),
                        tuple(frame["size"]),
                        borderValue=(204, 204, 204),
                    )
                # Use only a traced exposed neck below the chin and its surrounding backdrop.
                keep = polygon_weight(result.shape, frame["neck_area"], 8)[..., None]
                result = np.rint(result + keep * (neck.astype(float) - result)).astype(
                    "u1"
                )
        else:
            ref_full = reference

        folder = root / "proof" / view
        folder.mkdir(parents=True, exist_ok=True)
        target = root / "candidate"
        target.mkdir(exist_ok=True)
        Image.fromarray(result).save(target / (view + ".png"))
        Image.fromarray(ref_full).save(folder / "source.png")
        for key, im in overlay_images(ref_full, result).items():
            Image.fromarray(im).save(folder / (key + ".png"))
        regions = {}
        for key, pts in entry["stations"].items():
            if "frame" in entry:
                pts = np.atleast_2d(pts) @ m[:, :2].T + m[:, 2]
            regions[key] = correspond(ref_full, result, pts)
        missing = [
            k
            for k in (() if view == "back" else FEATURES)
            if not regions.get(k) or any(p["distance_px"] is None for p in regions[k])
        ]
        offsets = [
            p["distance_px"]
            for rows in regions.values()
            for p in rows
            if p["distance_px"] is not None
        ]
        texture = {}
        for key, rect in entry["skin_patches"].items():
            x, y, r, b = rect
            patch = result[y:b, x:r]
            texture[key] = dict(
                **detail(patch), median_rgb=np.median(patch, axis=(0, 1)).tolist()
            )
        records[view] = {
            "source_sha256": entry["source_sha256"],
            "edit_sha256": entry["edit_sha256"],
            "output_sha256": sha(target / (view + ".png")),
            "stations": regions,
            "unverified_features": missing,
            "largest_verified_offset_px": max(offsets, default=None),
            "skin_patches": texture,
        }
    return records


def release_checks(records, profiles):
    holds = []
    for view in FACE_VIEWS:
        if view not in records:
            holds.append(f"{view} missing")
            continue
        rec = records[view]
        holds.extend(f"{view} unresolved {name}" for name in rec["unverified_features"])
        for name, samples in rec["stations"].items():
            if any(
                s["distance_px"] is not None and s["distance_px"] >= 2 for s in samples
            ):
                holds.append(f"{view} {name} displacement reaches 2 px")
        if not rec["skin_patches"] or any(
            q["periodic_peak_energy"] > 0.115 for q in rec["skin_patches"].values()
        ):
            holds.append(f"{view} skin periodicity")
    if profiles is None or set(profiles["views"]) != {"left", "right"}:
        holds.append("Missing profile contours")
    else:
        for view, obs in profiles["views"].items():
            if obs["candidate_skin"]["max_px"] >= 2:
                holds.append(f"{view} chin exceeds the photographic trace tolerance")
    return {"native_measurement_passed": not holds, "measurement_holds": holds}


def publish(root, spec, records, symmetry=None):
    rows = []
    for view, rec in records.items():
        cells = []
        for key in ("side-by-side", "overlay", "contours", "diff-4x"):
            src = f"proof/{view}/{key}.png"
            cells.append(f'<a href="{src}"><img src="{src}" alt="{key}"></a>')
        metrics = []
        for name, samples in rec["stations"].items():
            measured = [
                s["distance_px"] for s in samples if s["distance_px"] is not None
            ]
            label = f"{max(measured):.2f} px maximum" if measured else "unresolved"
            metrics.append(
                f"{html.escape(name)} {label} ({len(measured)}/{len(samples)})"
            )
        rows.append(
            f"<h2>{html.escape(view)}</h2><div>{''.join(cells)}</div><p>{' · '.join(metrics)}</p>"
        )
    if symmetry is not None:
        residuals = symmetry["native_source_residual_px"]
        rows.insert(
            0,
            f"<h2>Photographed profile symmetry</h2><p>After reflection and similarity registration "
            f"on pupil, nose tip and lip seam, the held-out chin station differs by {residuals['chin']:.1f} px. "
            "Pose, hair coverage and true asymmetry all contribute to the image-plane difference.</p>"
            '<a href="proof/profile-symmetry/overlay.png">Mirrored source overlay</a> · '
            '<a href="profile-audit.json">Registration and chin measurements</a>',
        )
        for view, data in symmetry["views"].items():
            contour = data["candidate_skin"]
            rows.append(
                f'<p><a href="proof/{view}/chin-contours.png">{html.escape(view)} profile chin</a>'
                f" · {contour['median_px']:.2f} px median and {contour['max_px']:.2f} px maximum to the "
                "photographic trace. The skin boundary under dense whiskers is inferred.</p>"
            )
    if spec.get("source_views"):
        rows.insert(
            0,
            '<p><a href="source-consistency.json">Facial proportions in the five original views</a> · '
            '<a href="proof/front-authority/side-by-side.png">Original portrait and v2 frontal source</a></p>',
        )
    head = """<!doctype html><meta charset="utf-8"><title>Bare-head source review</title>
<style>body{background:#191a1c;color:#eee;font:16px system-ui;margin:2em}div{display:grid;grid-template-columns:2fr 1fr 1fr 1fr;gap:5px}img{width:100%;display:block}a{color:#9cf}</style>"""
    note = html.escape(spec.get("inspection", "Visual inspection pending."))
    reviews = [
        f'<a href="{quote(path)}">{html.escape(title)}</a>'
        for title, path in spec.get("related_reviews", {}).items()
        if (root / path).is_file()
    ]
    content = (
        "<h1>Bare-head source review</h1><p>"
        + note
        + "</p><p>" + " · ".join(reviews) + "</p><p>Source and candidate · 50% overlay · Source contours in red, candidate in cyan · 4× RGB difference. Open any image at native resolution.</p>"
        '<p><a href="overlay-audit.json">Native station measurements and skin patches</a> · '
        '<a href="gate.json">Pre-Tripo measurement gate</a></p>' + "".join(rows)
    )
    (root / "review.html").write_text(head + content, encoding="utf8")
    if "review_index" in spec:
        index = (root / spec["review_index"]).resolve()
        index.parent.mkdir(parents=True, exist_ok=True)
        relative = Path(os.path.relpath(root, index.parent)).as_posix()
        index.write_text(
            head + f'<base href="{quote(relative)}/">' + content, encoding="utf8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    args = parser.parse_args()
    root = args.case.resolve().parent
    spec = read(args.case)
    records = prepare_case(root, spec)
    write(root / "overlay-audit.json", records)
    symmetry = None
    if "profiles" in spec:
        from .profile_evidence import compare_profiles

        profiles = spec["profiles"]
        symmetry = compare_profiles(
            root, spec["views"], profiles["landmarks"], profiles["jaw_traces"]
        )
        write(root / "profile-audit.json", symmetry)
    if "source_views" in spec:
        from .profile_evidence import source_consistency

        write(
            root / "source-consistency.json",
            source_consistency(root, spec["source_views"]),
        )
    write(root / "gate.json", release_checks(records, symmetry))
    publish(root, spec, records, symmetry)


if __name__ == "__main__":
    main()
