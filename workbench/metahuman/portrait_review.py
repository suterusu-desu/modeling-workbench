"""Compare rendered likeness with the authored portraits in a fixed orthographic frame."""

import html
import json

import cv2
import numpy as np
from PIL import Image

from ..concept_lock import axes
from ..workspace import local
from .identity_review import rgb


def register(image, source_points, camera_points, size):
    """Frame by one scale and translation, preserving the authored silhouette."""
    source = np.asarray(source_points, dtype=float)
    camera = np.asarray(camera_points, dtype=float)
    if (
        source.ndim != 2
        or source.shape[1] != 2
        or source.shape != camera.shape
        or len(source) < 3
    ):
        raise ValueError("Provide corresponding registration landmarks")
    a = source - source.mean(0)
    b = camera - camera.mean(0)
    if np.square(a).sum() == 0:
        raise ValueError("Provide corresponding registration landmarks")
    scale = (a * b).sum() / np.square(a).sum()
    if scale <= 0:
        raise ValueError("Portrait axes must match the camera")
    transform = np.c_[scale * np.eye(2), camera.mean(0) - scale * source.mean(0)]
    return cv2.warpAffine(
        image, transform, (size, size), flags=cv2.INTER_AREA
    ), transform


def statistics(image, regions):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(float)
    high = gray - cv2.GaussianBlur(gray, (0, 0), 1.4)
    patches = {}
    for name, (x, y, radius) in regions.items():
        window = np.s_[y - radius : y + radius + 1, x - radius : x + radius + 1]
        patches[name] = {
            "median_rgb": np.median(image[window], axis=(0, 1)).tolist(),
            "detail_rms": float(np.std(high[window])),
        }
    return patches


def measure(project, root, previous, fit):
    """Measure both canonical versions against the same independently framed pictures."""
    from PIL import ImageDraw

    references = root / "references"
    references.mkdir(exist_ok=True)
    rows = {}
    for view, record in fit["views"].items():
        photo = rgb(local(project, record["source"]))
        source, transform = register(
            photo, record["source_points"], record["camera_points"], 512
        )
        Image.fromarray(source).save(root / (view + "-original.png"))
        for name, macro in record.get("macro_cameras", {}).items():
            frame = axes(macro["angle"])
            center = (
                np.asarray(macro["center_m"]) - macro["portrait_center_m"]
            ) @ frame[:2].T
            pivot = (center / macro["portrait_width_m"] + 0.5) * 512
            zoom = macro["portrait_width_m"] / macro["width_m"]
            crop = np.c_[zoom * np.eye(2), 256 - zoom * pivot]
            matrix = crop @ np.vstack((transform, [0, 0, 1]))
            matched = cv2.warpAffine(photo, matrix, (512, 512), flags=cv2.INTER_CUBIC)
            Image.fromarray(matched).save(references / (name + "-registered.png"))

        for label, box in record.get("native_crops", {}).items():
            Image.fromarray(photo).crop(tuple(box)).save(references / (label + ".png"))
        if view == "face":
            continue
        result = {"transform": transform.tolist()}
        if view in fit["regions"]:
            result["original"] = statistics(source, fit["regions"][view])
        for name, folder in [("previous", previous), ("candidate", root)]:
            path = folder / "portraits/B/neutral" / (view + ".png")
            if name == "previous":
                path = root / "meter-controls/previous" / (view + ".png")
            if not path.exists():
                if name == "candidate":
                    raise FileNotFoundError(path)
                continue
            current = rgb(path)
            if view in fit.get("silhouette_rows", {}):
                skin = np.ptp(source.astype(int), axis=2) > 23
                opaque = current.max(axis=2) > 26
                distances = {}
                for feature, spec in fit["silhouette_rows"][view].items():
                    errors = []
                    for y in spec["rows"]:
                        captured = np.flatnonzero(skin[y])
                        rendered = np.flatnonzero(opaque[y])
                        if len(captured) and len(rendered):
                            errors.extend(
                                abs(
                                    rendered[spec["sides"]] - captured[spec["sides"]]
                                ).tolist()
                            )
                    if errors:
                        distances[feature] = float(np.mean(errors))
                result[name + "_silhouette_mae_px"] = distances
            if view in fit["regions"]:
                result[name] = statistics(current, fit["regions"][view])
            # Retain cloth and backdrop exclusions in the image itself.
            support = (current.max(axis=2) > 28) & (
                np.ptp(source.astype(int), axis=2) > 21
            )
            absolute = np.abs(source.astype(float) - current)
            result[name + "_rgb_mae"] = float(absolute[support].mean())
            if name == "candidate":
                repeat = rgb(root / "meter-controls/repeat" / (view + ".png"))
                result["repeat_rgb_mae"] = float(
                    abs(current.astype(float) - repeat).mean()
                )
                error = np.clip(absolute.mean(2) * 3, 0, 255).astype("u1")
                heat = cv2.cvtColor(
                    cv2.applyColorMap(error, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB
                )
                heat[~support] = 0
                Image.fromarray(heat).save(root / (view + "-concept-diff.png"))
        rows[view] = result
    for view in ("front", "left-profile"):
        tiles = [
            (root / (view + "-original.png"), "Original bare concept"),
            (root / "portraits/source/neutral" / (view + ".png"), "Untouched 4K cage"),
            (root / "portraits/B/neutral" / (view + ".png"), "Updated canonical"),
        ]
        if view == "front":
            tiles.insert(0, (root / "face-original.png", "Original face concept"))
        sheet = Image.new("RGB", (512 * len(tiles), 540), (38, 38, 38))
        draw = ImageDraw.Draw(sheet)
        for i, (file, title) in enumerate(tiles):
            sheet.paste(Image.open(file).convert("RGB"), (i * 512, 0))
            draw.text((i * 512 + 10, 520), title, fill="white")
        sheet.save(root / (view + "-comparison.png"))
    if "iris_samples" in fit:
        front = rows["front"]
        for key, path in (
            ("original", root / "front-original.png"),
            ("previous", root / "meter-controls/previous/front.png"),
            ("candidate", root / "portraits/B/neutral/front.png"),
        ):
            image = rgb(path)
            regions = [
                image[y - 1 : y + 2, x - 1 : x + 2].reshape(-1, 3)
                for x, y in fit["iris_samples"]
            ]
            front[key + "_stroma_rgb"] = np.median(np.vstack(regions), axis=0).tolist()
    (root / "concept-comparison.json").write_text(json.dumps(rows, indent=2))
    return rows


def panels(root, gallery, url):
    results = json.loads((root / "concept-comparison.json").read_text())
    paths = root / "portraits"
    content = [
        "<h2>Original character concepts</h2><p>The photographs retain their authored light. A single scale and translation align each photograph using facial landmarks. Both 3D heads share the studio camera, illumination and color transform.</p>"
    ]
    for view in ("front", "left-profile"):
        source = root / (view + "-original.png")
        cage = paths / "source/neutral" / (view + ".png")
        canonical = paths / "B/neutral" / (view + ".png")
        strip = [
            (source, "Original bare concept"),
            (cage, "Untouched 4K cage"),
            (canonical, "Updated canonical"),
        ]
        if view == "front":
            strip.insert(0, (root / "face-original.png", "Original face concept"))
        content.append(gallery(view.title(), strip))
    content.append(
        gallery(
            "Difference from the original bare concepts",
            [
                (root / (v + "-concept-diff.png"), v)
                for v in ("front", "left-profile", "right-profile")
            ],
        )
    )
    content.append(
        gallery(
            "Native camera detail",
            [
                (paths / "B/neutral" / (key + ".png"), title)
                for key, title in [
                    ("eye-front", "Hood and iris"),
                    ("brow-three-quarter", "Brow shafts"),
                    ("cheek-freckles", "Cheek pores and sunspots"),
                    ("beard-three-quarter", "Jaw and moustache"),
                ]
            ],
        )
    )
    for name in ("eye-front", "eye-right", "eye-profile"):
        image = root / "references" / (name + "-registered.png")
        if image.is_file():
            content.append(
                gallery(
                    name.replace("-", " ").title(),
                    [
                        (image, "Original capture resampled to the macro camera"),
                        (paths / "B/neutral" / (name + ".png"), "Native render"),
                    ],
                )
            )
    reference = root / "references"
    content.append(
        gallery(
            "Original capture at native pixel size",
            [
                (reference / (n + ".png"), label)
                for n, label in (
                    ("concept-eye-brow", "Bare front · eye and brow"),
                    ("concept-cheek", "Bare front · weathering"),
                    ("concept-beard", "Bare left · beard and sideburn"),
                )
            ],
        )
    )
    content.append(
        '<p><a href="'
        + url(root / "front-comparison.png")
        + '">Full front strip</a> · <a href="'
        + url(root / "left-profile-comparison.png")
        + '">Full profile strip</a></p>'
    )
    front = results["front"]
    content.append(
        "<table><tr><th>Front portrait, 512 px</th><th>Concept</th><th>Previous</th><th>Candidate</th></tr>"
    )
    for key in front["original"]:
        values = [front[arm][key] for arm in ("original", "previous", "candidate")]
        content.append(
            "<tr><th>"
            + html.escape(key)
            + "</th>"
            + "".join(
                "<td>"
                + ", ".join(f"{c:.0f}" for c in entry["median_rgb"])
                + f" RGB · {entry['detail_rms']:.1f} detail RMS</td>"
                for entry in values
            )
            + "</tr>"
        )
    if "candidate_stroma_rgb" in front:
        content.append(
            "<tr><th>Iris stroma, median RGB</th>"
            + "".join(
                "<td>"
                + ", ".join(f"{v:.1f}" for v in front[key + "_stroma_rgb"])
                + "</td>"
                for key in ("original", "previous", "candidate")
            )
            + "</tr>"
        )
    for view, data in results.items():
        content.append(
            f"<tr><th>{html.escape(view)} RGB mean absolute error</th><td>0</td>"
            f"<td>{data['previous_rgb_mae']:.2f}</td><td>{data['candidate_rgb_mae']:.2f}</td></tr>"
        )
    previous = json.loads((root / "previous-aperture.json").read_text())
    measured = json.loads((root / "candidate-aperture.json").read_text())
    for name, row in measured.items():
        source = np.diff(row["source_edges_px"])[0]
        content.append(
            f"<tr><th>{html.escape(name)} globe opening (px)</th><td>{source:.2f}</td><td>{previous[name]['height_px']:.2f}</td><td>{row['height_px']:.2f}</td></tr>"
        )
    for view in ("front", "left-profile"):
        row = results[view]
        for feature, error in row.get("candidate_silhouette_mae_px", {}).items():
            prior = row["previous_silhouette_mae_px"][feature]
            content.append(
                f"<tr><th>{html.escape(view + ' ' + feature)} contour MAE (px)</th><td>0</td><td>{prior:.2f}</td><td>{error:.2f}</td></tr>"
            )
    content.append(
        '</table><p><a href="'
        + url(root / "concept-comparison.json")
        + '">Registered portrait measurements</a> · <a href="'
        + url(root / "appearance/generation-requests.json")
        + '">Image conditioning sources and hashes</a></p>'
    )
    content.append(
        "<p>Aperture heights use rays through the reopened neutral skin and globe. Original upper and lower rims were marked on the 1254 px captures. Results use the registered 512 px portrait scale. These marks guided the fit. Individual rim positions and arc errors are in the aperture receipt.</p>"
    )
    content.append(
        '<p><a href="'
        + url(root / "candidate-aperture.json")
        + '">Reopened aperture measurements</a> · <a href="'
        + url(root / "orbital-visibility.json")
        + '">Blink surface contacts</a></p>'
    )
    content.append(
        '<p><a href="'
        + url(root / "performance-comparison.json")
        + '">Previous and candidate standalone output comparison</a> · <a href="'
        + url(root / "appearance/render-calibration.json")
        + '">Diffuse calibration from rendered skin</a></p>'
    )
    noise = max(v["repeat_rgb_mae"] for v in results.values())
    content.append(
        f"<p>The previous head was rerendered in the candidate studio for the numerical comparison. The largest same-condition repeat difference was {noise:.5f} RGB levels per channel.</p>"
    )
    strands = root / "appearance/strand-verification.json"
    content.append(
        '<p><a href="'
        + url(strands)
        + '">LOD0 strand attachment at rest, speech and recoil</a></p>'
    )
    return content
