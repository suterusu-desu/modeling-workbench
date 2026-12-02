"""Slice a photographed 3-by-2 turnaround with one similarity framing per cell."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .landmarks import extent, matte
from .packs import sha, write

VIEWS = ("front", "left", "right", "back", "front-left", "front-right")
STATIONS = (
    "crown",
    "brow",
    "pupils",
    "ear_top",
    "nose_tip",
    "nose_base",
    "ear_bottom",
    "lip_seam",
    "chin",
    "neck_cut",
)
COLORS = (
    "#dcb923",
    "#267d70",
    "#1882bc",
    "#9b55aa",
    "#e35b36",
    "#386dab",
    "#90532c",
    "#b33965",
    "#267e48",
    "#5a5a5a",
)


def frame_cells(points, centers, side):
    """Register visible eyes and chin. Register the back from crown and visible ears."""

    def y(view, name):
        return points[view][name][1]

    spans = {v: y(v, "chin") - y(v, "pupils") for v in VIEWS if v != "back"}
    span = min(spans.values())
    if span <= 0:
        raise ValueError("Chin must be below the pupil line")
    scales = {v: span / length for v, length in spans.items()}
    anchor = {v: y(v, "pupils") for v in spans}
    ears = {
        v: (y(v, "ear_top") + y(v, "ear_bottom")) / 2 - y(v, "crown")
        for v in ("back", "front")
    }
    scales["back"] = scales["front"] * ears["front"] / ears["back"]
    crown_relative = (y("front", "crown") - anchor["front"]) * scales["front"]
    anchor["back"] = y("back", "crown") - crown_relative / scales["back"]
    # Cut through real neck pixels above each authored lower edge. No padding or extension.
    cut = min(
        span * 1.26, min((y(v, "neck_cut") - anchor[v]) * scales[v] - 2 for v in VIEWS)
    )
    desired_length = (span - crown_relative) / 0.78
    size = int(
        np.floor(
            min(
                desired_length,
                *(side * scales[v] for v in VIEWS),
                *(cut + anchor[v] * scales[v] for v in VIEWS),
            )
        )
    )
    if size < 2 or cut < span:
        raise ValueError("Insufficient common canvas below the chin")
    crops = {}
    for v in VIEWS:
        width = size / scales[v]
        bottom = anchor[v] + cut / scales[v]
        left = float(np.clip(centers[v] - width / 2, 0, side - width))
        crops[v] = (left, bottom - width, left + width, bottom)
        if min(crops[v]) < -0.0001 or max(crops[v]) > side + 0.0001:
            raise ValueError("Crop leaves the submitted cell")
    return size, crops


def _rulers(folder, size, rows):
    margin, top = 109, 34
    chart = Image.new("RGB", (margin + len(VIEWS) * size, top + size + 29), "#22262b")
    draw = ImageDraw.Draw(chart)
    for i, v in enumerate(VIEWS):
        x = margin + i * size
        with Image.open(folder / (v + ".png")) as cell:
            chart.paste(cell, (x, top))
        draw.text((x + 8, 11), v, fill="white")
    last_label = 0
    by_height = sorted(
        zip(STATIONS, COLORS, strict=True),
        key=lambda kv: rows["front"]["normalized_xy"][kv[0]][1],
    )
    for k, color in by_height:
        y = top + round(rows["front"]["normalized_xy"][k][1])
        label_y = max(y, last_label + 14)
        draw.text((5, label_y - 6), k.replace("_", " "), fill="white")
        draw.line((78, label_y, margin - 1, y), fill=color)
        last_label = label_y
        for x in range(margin, chart.width, 10):
            draw.line((x, y, min(x + 5, chart.width - 1), y), fill=color)
        for i, v in enumerate(VIEWS):
            point = rows[v]["normalized_xy"].get(k)
            if point is not None:
                x = round(margin + i * size + point[0])
                py = top + round(point[1])
                draw.ellipse(
                    (x - 2, py - 2, x + 2, py + 2), fill=color, outline="#111111"
                )
    draw.text(
        (margin, top + size + 7),
        "Dashed lines follow the front. Dots mark visible stations. Two-sided landmarks use the midpoint.",
        fill="white",
    )
    chart.save(folder / "epipolar-ruler.png")


def publish(sheet, points, folder):
    sheet, folder = Path(sheet), Path(folder)
    with Image.open(sheet) as raw:
        raw.load()
        if raw.width % 3 or raw.height % 2 or raw.width // 3 != raw.height // 2:
            raise ValueError("Expected a three-column, two-row sheet of square cells")
        side = raw.width // 3
        cells = {
            v: raw.crop(
                (i % 3 * side, i // 3 * side, (i % 3 + 1) * side, (i // 3 + 1) * side)
            )
            for i, v in enumerate(VIEWS)
        }
    centers = {}
    for v, im in cells.items():
        mask = matte(np.array(im.convert("RGB")))[1]  # Measurement only.
        x0, _, x1, _ = extent(mask)
        centers[v] = (x0 + x1) / 2
    size, crops = frame_cells(points, centers, side)
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    for v, cell in cells.items():
        box = crops[v]
        scale = size / (box[2] - box[0])
        im = cell.resize((size, size), resample=Image.Resampling.LANCZOS, box=box)
        filename = folder / (v + ".png")
        im.save(filename)
        # Pixel-center coordinates in Pillow's pixel-edge crop convention.
        normal = {
            k: ((np.array(xy) + 0.5 - np.array(box[:2])) * scale - 0.5).tolist()
            for k, xy in points[v].items()
        }
        normal["neck_cut"] = [(size - 1) / 2, size - 1]
        rows[v] = {
            "native_cell_xy": points[v],
            "normalized_xy": normal,
            "crop_box_ltrb": list(box),
            "uniform_scale": scale,
            "absent_landmarks": sorted(set(STATIONS) - normal.keys()),
            "sha256": sha(filename),
        }
    for v in VIEWS:
        for k in ("native_cell_xy", "normalized_xy"):
            loc = rows[v][k]
            rows[v][k + "_dy_vs_front"] = {
                n: p[1] - rows["front"][k][n][1] for n, p in loc.items()
            }
    mirror = {}
    for station in STATIONS:
        a = rows["left"]["normalized_xy"][station]
        b = rows["right"]["normalized_xy"][station]
        mirror[station] = {"dy_px": b[1] - a[1]}
        if station != "neck_cut":
            mirror[station]["dx_after_reflection_px"] = b[0] - (size - 1 - a[0])
    front = rows["front"]["normalized_xy"]
    ratio = (front["pupils"][1] - front["crown"][1]) / (
        front["chin"][1] - front["pupils"][1]
    )
    worst = max(
        (abs(d), v, k)
        for v in VIEWS
        for k, d in rows[v]["normalized_xy_dy_vs_front"].items()
    )
    report = {
        "source_sheet": str(sheet),
        "source_sha256": sha(sheet),
        "cell_side_px": side,
        "output_side_px": size,
        "resampling": "Single uniform resize and translation from a native sheet cell; PNG, no pixel compositing or recoloring.",
        "measurement": "Visible landmarks inspected on native cells. Pupil and chin define frontal/side registrations. Back uses crown and mean pinna height. Occluded landmarks omitted. Manual points are approximate to 1–3 native pixels.",
        "neck_cut": "Common output crop edge; raw neck cut is the last visible native row. Its zero output residual is by construction.",
        "front_eye_to_crown_over_eye_to_chin": ratio,
        "front_crown_to_chin_fraction_of_cell": (front["chin"][1] - front["crown"][1])
        / size,
        "common_visible_eye_to_chin_px": front["chin"][1] - front["pupils"][1],
        "largest_abs_station_residual": {
            "view": worst[1],
            "station": worst[2],
            "native_output_px": worst[0],
            "at_1254_px": worst[0] * 1254 / size,
        },
        "mirror_profile_right_minus_left": mirror,
        "max_abs_profile_y_px": max(abs(p["dy_px"]) for p in mirror.values()),
        "views": rows,
        "status": "visual review; no 3D release",
    }
    _rulers(folder, size, rows)
    write(folder / "epipolar-audit.json", report)
    return report
