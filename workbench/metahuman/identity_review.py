"""Measure matched-camera lid margins and portrait color on the rendered evidence."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def margins(pixels, x, bands, profile=False):
    """Localize the skin/eye contrast edge inside annotated anatomical search windows."""
    smooth = cv2.GaussianBlur(pixels.astype(float), (0, 0), 1.5)
    signal = (
        smooth[:, :, 0] - smooth[:, :, 2]
        if profile
        else smooth @ [0.2126, 0.7152, 0.0722]
    )
    derivative = np.gradient(signal, axis=0)
    rows = []
    for start, stop, sign in bands:
        samples = []
        for col in range(x - 3, x + 4):
            g = sign * derivative[:, col]
            i = start + int(np.argmax(g[start:stop]))
            curvature = 2 * (2 * g[i] - g[i - 1] - g[i + 1])
            offset = (g[i + 1] - g[i - 1]) / curvature if curvature > 1e-9 else 0.0
            samples.append(i + np.clip(offset, -0.5, 0.5))
        rows.append(float(np.median(samples)))
    return rows


def limbus_circle(pixels, seed):
    """Recover the projected iris from both visible limbus arcs, below the lid."""
    from scipy.optimize import least_squares

    luminance = pixels.astype(float) @ [0.2126, 0.7152, 0.0722]
    slope = np.gradient(cv2.GaussianBlur(luminance, (0, 0), 1.4), axis=1)
    cx, cy, radius = seed
    points = []
    for y in range(round(cy + 0.04 * radius), round(cy + 0.76 * radius), 2):
        dx = np.sqrt(radius**2 - (y - cy) ** 2)
        for side in (-1, 1):
            x = round(cx + side * dx)
            region = np.arange(max(0, x - 9), min(pixels.shape[1], x + 10))
            points.append((region[np.argmax(side * slope[y, region])], y))
    samples = np.asarray(points)
    fit = least_squares(
        lambda q: np.linalg.norm(samples - q[:2], axis=1) - q[2],
        seed,
        loss="soft_l1",
        f_scale=1,
    )
    return fit.x.tolist()


def stroma(pixels, circle):
    cx, cy, radius = circle
    y, x = np.indices(pixels.shape[:2])
    r = np.hypot(x - cx, y - cy) / radius
    keep = (r > 0.51) & (r < 0.8) & (y - cy > 0.17 * radius)
    return pixels[keep].mean(0).tolist()


def portrait_iris(image, eye_center, circle, margin):
    """Project the measured macro stroma footprint into the full studio portrait."""
    height, width = image.shape[:2]
    y, x = np.indices((height, width))
    xx = 255.5 + ((x + 0.5 - width / 2) * 0.275 / width - eye_center[1]) * 512 / 0.046
    yy = (
        255.5
        + ((y + 0.5 - height / 2) * 0.275 / height + eye_center[2] - 0.113)
        * 512
        / 0.046
    )
    cx, cy, radius = circle
    rho = np.hypot(xx - cx, yy - cy) / radius
    valid = (
        (rho > 0.44)
        & (rho < 0.88)
        & (yy > margin["upper"] + 4)
        & (yy < margin["lower"] - 3)
        & (image.max(2) < 170)
    )
    if valid.sum() < 40:
        raise ValueError("Insufficient resolved iris pigment in the full portrait")
    return {"pixels": int(valid.sum()), "rgb": image[valid].mean(0).tolist()}


def complexion(pixels, regions):
    lab = cv2.cvtColor(pixels.astype("f4") / 255, cv2.COLOR_RGB2LAB)
    result = {}
    for name, (x, y, w, h) in regions.items():
        roi = lab[y : y + h, x : x + w]
        l, a, b = roi.mean((0, 1))
        result[name] = dict(
            L=float(l),
            C=float(np.hypot(a, b)),
            rgb=pixels[y : y + h, x : x + w].mean((0, 1)).tolist(),
        )
    return result


def measure(root, baseline, concept, config):
    root, baseline = Path(root), Path(baseline)
    record = {
        "baseline_folder": baseline.name,
        "macro_width_mm": 46,
        "macro_pixels": 512,
        "aperture": {},
        "iris": {},
        "skin": {},
    }
    paths = dict(
        cage=root / "portraits/source/neutral",
        previous=baseline / "portraits/B/neutral",
        current=root / "portraits/B/neutral",
    )
    with np.load(root.parent / "poses/neutral.npz") as pose:
        eye_centers = {
            key: pose[role].mean(0)
            for key, role in (("eye-front", "eyeLeft"), ("eye-right", "eyeRight"))
        }
    for label, folder in paths.items():
        record["aperture"][label] = {}
        for view, recipe in config["margins"].items():
            im = rgb(folder / (view + ".png"))
            if im.shape[:2] != (512, 512):
                raise ValueError(
                    "Margin calibration requires the native 512 square macro"
                )
            x = recipe["x"]
            rows = margins(
                im,
                x,
                recipe["bands"].get(label, recipe["bands"]["default"]),
                view == "eye-profile",
            )
            record["aperture"][label][view] = dict(
                upper=rows[0], lower=rows[1], height=rows[1] - rows[0]
            )
            overlay = Image.fromarray(im)
            draw = ImageDraw.Draw(overlay)
            for y in rows:
                draw.line((x - 10, round(y), x + 10, round(y)), fill=(50, 230, 160))
            dest = root / "identity-measures" / label / (view + ".png")
            dest.parent.mkdir(exist_ok=True, parents=True)
            overlay.save(dest)
        circles = {
            key: limbus_circle(rgb(folder / (key + ".png")), seed)
            for key, seed in config["iris"][label].items()
        }
        record.setdefault("image_limbus_circles", {})[label] = circles
        record["iris"][label] = {
            k: stroma(rgb(folder / (k + ".png")), circle)
            for k, circle in circles.items()
        }
        record.setdefault("image_iris_coverage", {})[label] = {}
        for key, (_, cy, radius) in circles.items():
            upper = record["aperture"][label][key]["upper"]
            record["image_iris_coverage"][label][key] = (upper - cy + radius) / (
                2 * radius
            )
        portrait = rgb(folder / "front.png")
        record.setdefault("portrait_iris", {})[label] = {
            key: portrait_iris(
                portrait, eye_centers[key], circle, record["aperture"][label][key]
            )
            for key, circle in circles.items()
        }
        outline = {}
        for y in config.get("jaw_rows", []):
            # Ignore isolated black-background noise beyond the head.
            cols = np.flatnonzero(portrait[y].max(1) > 30)
            outline[str(y)] = int(cols[-1] - cols[0] + 1)
        record.setdefault("jaw_width_px", {})[label] = outline
        record["skin"][label] = complexion(rgb(folder / "front.png"), config["skin"])
    record["skin"]["concept"] = complexion(rgb(concept), config["concept_skin"])
    delta = {
        k: abs(row["height"] - record["aperture"]["cage"][k]["height"])
        for k, row in record["aperture"]["current"].items()
    }
    iris_error = {
        k: np.abs(np.array(v) - record["iris"]["cage"][k]).tolist()
        for k, v in record["iris"]["current"].items()
    }
    curve = config.get("upper_curve", [])
    if curve:
        traces = {}
        for label, folder in paths.items():
            pixels = rgb(folder / "eye-front.png")
            traces[label] = [
                margins(pixels, x, [(y - 22, y + 22, -1)])[0] for x, y in curve
            ]
        record["upper_lid_curve"] = dict(
            x=[p[0] for p in curve],
            rows=traces,
            mean_abs_error_px={
                k: float(np.abs(np.asarray(traces[k]) - traces["cage"]).mean())
                for k in ("previous", "current")
            },
        )
    record["source_repeat"] = {}
    for view in ("front", "eye-front", "eye-profile", "eye-right"):
        first = rgb(baseline / "portraits/source/neutral" / (view + ".png")).astype(int)
        second = rgb(paths["cage"] / (view + ".png")).astype(int)
        diff = np.abs(first - second)
        record["source_repeat"][view] = dict(
            mean_rgb_error=float(diff.mean()), max_rgb_error=int(diff.max())
        )
    portrait_error = {
        key: np.abs(
            np.asarray(v["rgb"]) - record["portrait_iris"]["cage"][key]["rgb"]
        ).tolist()
        for key, v in record["portrait_iris"]["current"].items()
    }
    record["portrait_iris_error_rgb"] = portrait_error
    record.update(
        aperture_error_px=delta,
        iris_error_rgb=iris_error,
        aperture_pass=max(delta.values()) <= 1,
        iris_pass=bool(
            max(
                np.max(list(iris_error.values())), np.max(list(portrait_error.values()))
            )
            <= 10
        ),
    )
    (root / "identity-measures.json").write_text(json.dumps(record, indent=2))
    return record


def panels(root, gallery, url):
    r = json.loads((root / "identity-measures.json").read_text())
    result = [
        gallery(
            "Identity comparison",
            [
                (root / "portraits/source/neutral/front.png", "Untouched 4K cage"),
                (root / "references/front.png", "Original concept"),
                (root / "portraits/B/neutral/front.png", "Updated MetaHuman"),
            ],
        ),
        "<p>The two renders share the studio, orthographic camera and AgX transform. The original concept retains its authored lighting and framing.</p>",
    ]
    state = "Pass" if r["aperture_pass"] and r["iris_pass"] else "Hold"
    result.append(
        f"<p><strong>{state} on measured aperture and iris color.</strong> Native macro limit 1.0 px. Mean stroma limit 10 display RGB levels per channel. Visual identity awaits owner review.</p>"
    )
    previous = root.parent / r["baseline_folder"] / "portraits/B/neutral"
    result.append(
        gallery(
            "Canonical before and after",
            [
                (previous / "front.png", "Previous canonical"),
                (root / "portraits/B/neutral/front.png", "Updated canonical"),
            ],
        )
    )
    result.append(
        "<table><tr><th>Native eye macro</th><th>Cage aperture</th><th>Previous</th><th>Updated</th><th>Absolute error</th></tr>"
    )
    for k, delta in r["aperture_error_px"].items():
        result.append(
            "<tr><td>"
            + k
            + "</td>"
            + "".join(
                f"<td>{r['aperture'][v][k]['height']:.2f} px</td>"
                for v in ("cage", "previous", "current")
            )
            + f"<td>{delta:.2f} px</td></tr>"
        )
    result.append(
        "</table><p>Heights are measured along seven central columns at 512 px across 46 mm. Front uses luminance edges. Profile uses the transition in red minus blue at the exposed sclera. The source texture has a soft lid margin.</p>"
    )
    if "upper_lid_curve" in r:
        curve = r["upper_lid_curve"]["mean_abs_error_px"]
        result.append(
            f"<p>Across nine samples of the left upper-lid arch, mean vertical deviation fell from {curve['previous']:.2f} to {curve['current']:.2f} macro pixels. This contour check includes the medial slope as well as the central lid.</p>"
        )
    noise = max(v["max_rgb_error"] for v in r["source_repeat"].values())
    result.append(
        f"<p>The repeated cage front and three eye macros differ by at most {noise} display RGB level across the two production runs.</p>"
    )
    for k in r["iris"]["cage"]:
        colors = [
            " / ".join(str(round(a)) for a in r["iris"][v][k])
            for v in ("cage", "previous", "current")
        ]
        result.append(
            f"<p>{k} lower iris stroma, mean display RGB · cage {colors[0]} · previous {colors[1]} · updated {colors[2]}.</p>"
        )
    for key, row in r["portrait_iris"]["current"].items():
        src = r["portrait_iris"]["cage"][key]
        fmt = lambda values: " / ".join(f"{v:.1f}" for v in values)
        result.append(
            f"<p>Full front portrait, {key}: cage {fmt(src['rgb'])}, updated {fmt(row['rgb'])}. The means use {src['pixels']} and {row['pixels']} iris pixels, excluding the pupil, limbus and catchlight.</p>"
        )
    for key in r["image_iris_coverage"]["cage"]:
        source = r["image_iris_coverage"]["cage"][key]
        candidate = r["image_iris_coverage"]["current"][key]
        result.append(
            f"<p>{key} image-based iris coverage, estimated from the visible limbus circle and skin-margin edge: cage {100 * source:.1f}%, updated {100 * candidate:.1f}%. The independent DNA ray test below uses the native iris UV ring.</p>"
        )
    result.append(
        "<table><tr><th>Portrait patch</th><th>Cage L* / C*</th><th>Concept</th><th>Previous</th><th>Updated</th></tr>"
    )
    for k in r["skin"]["cage"]:
        result.append(
            "<tr><td>"
            + k
            + "</td>"
            + "".join(
                f"<td>{r['skin'][v][k]['L']:.1f} / {r['skin'][v][k]['C']:.1f}</td>"
                for v in ("cage", "concept", "previous", "current")
            )
            + "</tr>"
        )
    result.append("</table>")
    if r.get("jaw_width_px", {}).get("cage"):
        result.append(
            "<table><tr><th>Lower jaw image row</th><th>Cage width</th><th>Previous</th><th>Updated</th></tr>"
        )
        for y in r["jaw_width_px"]["cage"]:
            result.append(
                "<tr><td>"
                + y
                + "</td>"
                + "".join(
                    f"<td>{r['jaw_width_px'][v][y]} px</td>"
                    for v in ("cage", "previous", "current")
                )
                + "</tr>"
            )
        result.append("</table>")
    for v in ("eye-front", "eye-profile", "eye-right"):
        result.append(
            gallery(
                v + " measurement",
                [
                    (root / "identity-measures" / k / (v + ".png"), k.title())
                    for k in ("cage", "previous", "current")
                ],
            )
        )
    for view in (
        "brow-front",
        "brow-three-quarter",
        "beard-front",
        "beard-three-quarter",
    ):
        result.append(
            gallery(
                view.replace("-", " ").title(),
                [
                    (
                        root / "portraits/without-fibers/neutral" / (view + ".png"),
                        "Material only",
                    ),
                    (
                        root / "portraits/B/neutral" / (view + ".png"),
                        "Triangle-bound fibers",
                    ),
                ],
            )
        )
    result.append(
        gallery(
            "Brow under speech and recoil",
            [
                (root / "portraits/B" / pose / "brow.png", pose.title())
                for pose in ("speech", "wince")
            ],
        )
    )
    result.append(
        gallery(
            "Profile and scalp",
            [
                (root / "portraits/source/neutral/left-profile.png", "4K cage"),
                (root / "references/left.png", "Original concept"),
                (root / "portraits/B/neutral/left-profile.png", "Updated MetaHuman"),
            ],
        )
    )
    result.append(
        f'<p><a href="{url(root / "identity-measures.json")}">Full color and aperture measurements</a></p>'
    )
    visibility = json.loads((root / "orbital-visibility.json").read_text())
    result.append(
        "<h3>Orbital contact visibility</h3><p>Each cell counts intersecting skin-triangle pairs whose contact segment reaches the first skin hit within 0.02 mm. The check omits lashes, tearline and eyeballs as occluders. Each cell gives previous → updated.</p>"
    )
    result.append(
        "<table><tr><th>Pose</th><th>All pairs</th><th>Front</th><th>Three-quarter</th><th>Left profile</th><th>Right profile</th></tr>"
    )
    for key, label in (("neutral", "Neutral"), ("32", "Mid-blink"), ("40", "Closed")):
        previous, current = [visibility[v][key] for v in ("baseline", "current")]
        cells = [(previous["orbital_pairs"], current["orbital_pairs"])] + [
            (previous["visible_skin_pairs"][v], current["visible_skin_pairs"][v])
            for v in ("front", "three-quarter", "left-profile", "right-profile")
        ]
        result.append(
            "<tr><td>"
            + label
            + "</td>"
            + "".join(f"<td>{a} → {b}</td>" for a, b in cells)
            + "</tr>"
        )
    result.append("</table>")
    for file, label in (
        ("orbital-visibility.json", "Orbital contact visibility"),
        ("sculpt-ue.json", "Unreal sculpt"),
        ("rig-ue.json", "Full auto-rig"),
        ("export-ue.json", "DCC export"),
        ("identity-fit.json", "Source-to-replay aperture fit"),
        ("appearance/material.json", "Optical and skin material settings"),
    ):
        result.append(f'<a class="receipt" href="{url(root / file)}">{label}</a> ')
    return result
