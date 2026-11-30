"""Mount native wardrobe plates and compare underlayers at a common photograph height."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matte(image):
    """Identify the border-connected studio background, including soft hair edges."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = pixels.shape[:2]
    rim = max(3, w // 250)
    side = np.concatenate((pixels[:, :rim], pixels[:, -rim:]), axis=1)
    background = ndimage.median_filter(np.median(side, axis=1), size=(15, 1))
    delta = np.abs(pixels - background[:, None]).max(axis=2)
    seeds = np.zeros((h, w), bool)
    seeds[[0, -1]] = True
    seeds[:, [0, -1]] = True
    exterior = ndimage.binary_propagation(seeds & (delta < 36), mask=delta < 36)
    return pixels, background, delta, exterior


def bounds(mask):
    """Largest connected person in a cell, exclusive of shadows and other figures."""
    labels, count = ndimage.label(mask)
    if not count:
        raise ValueError("Wardrobe view contains no foreground")
    areas = np.bincount(labels.ravel())
    component = np.argmax(areas[1:]) + 1
    ys, xs = ndimage.find_objects(labels, max_label=count)[component - 1]
    return (xs.start, ys.start, xs.stop, ys.stop)


def _studio_pixels(p, bg, delta, exterior):
    # Photographed edge pixels retain their antialiasing. Only the connected
    # studio surround changes; enclosed highlights and sharp clothing stay intact.
    u = np.clip((delta - 7) / 29, 0, 1)
    change = (1 - u * u * (3 - 2 * u)) * exterior
    replaced = np.clip(
        np.rint(p + change[:, :, None] * (200 - bg[:, None])), 0, 255
    ).astype("u1")
    replaced[exterior & (delta <= 7)] = 200
    figure_pixels = ~exterior
    if np.any(replaced[figure_pixels] != p[figure_pixels]):
        raise ValueError("A protected figure pixel changed")
    return replaced


def mount_sheet(native, destination):
    """Place intact native figure pixels on #C8C8C8 and pad to exactly 16:9."""
    with Image.open(native) as original:
        if (
            original.format != "PNG"
            or abs(original.width / original.height - 16 / 9) > 0.025
        ):
            raise ValueError("Expected a native widescreen PNG")
        size = original.size
        p, bg, delta, exterior = matte(original)
    replaced = _studio_pixels(p, bg, delta, exterior)
    view_boxes = []
    for i in range(3):
        start, end = size[0] * i // 3, size[0] * (i + 1) // 3
        x, y, X, Y = bounds(delta[:, start:end] > 45)
        if min(y, size[1] - Y, x, end - start - X) < 2:
            raise ValueError(f"Figure {i + 1} touches its capture boundary")
        view_boxes.append((x + start, y, X + start, Y))
    heights = [r[3] - r[1] for r in view_boxes]
    scale_drift = (max(heights) - min(heights)) / np.mean(heights)
    unit = max((size[0] + 15) // 16, (size[1] + 8) // 9)
    out = Image.new("RGB", (unit * 16, unit * 9), (200, 200, 200))
    offset = tuple((a - b) // 2 for a, b in zip(out.size, size))
    out.paste(Image.fromarray(replaced), offset)
    out.save(destination)
    return {
        "native": list(size),
        "mounted": list(out.size),
        "offset_px": list(offset),
        "native_sha256": digest(native),
        "sha256": digest(destination),
        "figure_boxes_native": [list(r) for r in view_boxes],
        "figure_height_drift_percent": round(float(scale_drift) * 100, 2),
        "protected_figure_pixels_changed": 0,
        "resampled_figure_pixels": 0,
        "background_rgb": [200, 200, 200],
    }


def font(size, bold=False):
    for name in (
        ("segoeuib.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("segoeui.ttf", "DejaVuSans.ttf")
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def overview(destination, options, original_body, original_garment):
    """Create a 2×2 design board and a consistent-height base-fit comparison strip."""
    paper, ink, muted = "#F1F0EB", "#212323", "#515656"
    edge, gap = 44, 30
    tile_width, tile_height = 1536, 864
    width = 2 * tile_width + 2 * edge + gap
    title_height, option_title, spacer, comparison_height = 115, 73, 20, 390
    gallery_height = 2 * (tile_height + option_title + spacer)
    out = Image.new(
        "RGB", (width, title_height + gallery_height + comparison_height + edge), paper
    )
    draw = ImageDraw.Draw(out)
    draw.text(
        (edge, 24), "Veteran  /  Storm poncho studies", font=font(48, True), fill=ink
    )
    draw.text(
        (width - edge, 50), "V2  /  WARDROBE", font=font(22), fill=muted, anchor="ra"
    )
    centers = []
    for i, (name, filename) in enumerate(options):
        x = edge + (i % 2) * (tile_width + gap)
        y = title_height + (i // 2) * (tile_height + option_title + spacer)
        draw.line((x, y, x + tile_width, y), fill="#ADB2AD", width=2)
        draw.text((x, y + 12), name, font=font(32, True), fill=ink)
        with Image.open(filename) as raw:
            image = raw.convert("RGB")
            out.paste(
                image.resize((tile_width, tile_height), Image.Resampling.LANCZOS),
                (x, y + option_title),
            )
            central = image.crop(
                (image.width // 3, 0, 2 * image.width // 3, image.height)
            )
            _, _, d, _ = matte(central)
            centers.append(central.crop(bounds(d > 45)))
    base = title_height + gallery_height
    draw.line((edge, base, width - edge, base), fill="#737B77", width=2)
    draw.text(
        (edge, base + 14), "Underlayer proportions", font=font(31, True), fill=ink
    )
    draw.text(
        (width - edge - 960, base + 14),
        "V1  /  Original garment turnaround",
        font=font(31, True),
        fill=ink,
    )
    with Image.open(original_body) as raw:
        image = raw.convert("RGB")
        _, _, d, _ = matte(image)
        original = image.crop(bounds(d > 45))
    # Match crown-to-sole height for the original body and the four alternatives.
    band_w = width - 3 * edge - 960
    columns = [("V1", original), *[(chr(65 + i), im) for i, im in enumerate(centers)]]
    h = 264
    for i, (label, img) in enumerate(columns):
        mid = round(edge + (i + 0.5) * band_w / len(columns))
        w = round(img.width * h / img.height)
        out.paste(
            img.resize((w, h), Image.Resampling.LANCZOS), (mid - w // 2, base + 71)
        )
        draw.text((mid, base + 343), label, font=font(24, True), fill=ink, anchor="ma")
    with Image.open(original_garment) as raw:
        im = raw.convert("RGB")
        im.thumbnail((960, 290), Image.Resampling.LANCZOS)
        out.paste(im, (width - edge - 960, base + 73))
    out.save(destination, optimize=True)
    return {
        "size": list(out.size),
        "sha256": digest(destination),
        "comparison_crown_to_sole_px": h,
    }


def body_observations(source, cell, landmarks):
    """Measure an upright subject using visible points on the native photograph.

    Cell is a horizontal [left, right) range. Width stations are points inside
    silhouette runs in original image coordinates. Widths include the clothes.
    """
    with Image.open(source) as raw:
        region = raw.convert("RGB").crop((cell[0], 0, cell[1], raw.height))
    _, _, difference, _ = matte(region)
    x0, crown, x1, sole = bounds(difference > 45)
    chin = landmarks["chin_y"]
    inseam = landmarks["inseam_y"]
    trap = landmarks["neck_to_trap_y"]
    if not crown + 2 < chin <= trap < inseam < sole:
        raise ValueError("Unordered body landmarks")
    height = sole - crown
    head = chin - crown
    widths = {}
    for label, (x, y) in landmarks["stations"].items():
        if not (crown <= y < sole and cell[0] <= x < cell[1]):
            raise ValueError(f"{label} is outside the figure")
        inside = ndimage.binary_closing(difference[y] > 24, structure=np.ones(5))
        spans = np.flatnonzero(np.diff(np.r_[False, inside, False])).reshape(-1, 2)
        span = next(((int(a), int(b)) for a, b in spans if a <= x - cell[0] < b), None)
        if span is None:
            raise ValueError(f"{label} does not cross a measured silhouette")
        width = span[1] - span[0]
        widths[label] = {
            "x": [span[0] + cell[0], span[1] + cell[0]],
            "y": y,
            "width_px": width,
            "fraction_of_height": round(width / height, 6),
        }
    return {
        "image": str(source),
        "sha256": digest(source),
        "cell": list(cell),
        "bbox": [cell[0] + x0, crown, cell[0] + x1, sole],
        "landmarks": landmarks,
        "standing_px": height,
        "head_px": head,
        "heads": round(height / head, 3),
        "heads_chin_tolerance_2px": [
            round(height / (head + 2), 3),
            round(height / (head - 2), 3),
        ],
        "inseam_fraction": round((sole - inseam) / height, 6),
        "neck_to_trap_fraction_of_head": round((trap - chin) / head, 4),
        "widths": widths,
    }


def proportion_strip(
    destination, entries, standing_height=880, *, title="Underlayer proportions"
):
    """Mount intact underlayers with equal crown-to-sole height and isotropic scaling."""
    if len(entries) < 2 or standing_height < 1:
        raise ValueError("At least two figures and a positive height are required")
    views = []
    for name, record in entries:
        with Image.open(record["image"]) as source:
            x0, x1 = record["cell"]
            region = source.convert("RGB").crop((x0, 0, x1, source.height))
            level = Image.fromarray(_studio_pixels(*matte(region)))
            l, t, r, b = record["bbox"]
            crop = level.crop((l - x0, t, r - x0, b))
        width = round(crop.width * standing_height / crop.height)
        views.append(
            (
                name,
                record,
                crop.resize((width, standing_height), Image.Resampling.LANCZOS),
            )
        )
    column = max(im.width for _, _, im in views) + 58
    margin, top, footer = 35, 109, 92
    out = Image.new(
        "RGB",
        (2 * margin + column * len(views), top + standing_height + footer),
        "#EBEAE6",
    )
    draw = ImageDraw.Draw(out)
    draw.text((margin, 14), title, font=font(33, True), fill="#202323")
    for i, (label, record, im) in enumerate(views):
        x = margin + i * column
        draw.text((x, 69), label, font=font(23, True), fill="#282A29")
        draw.rectangle(
            (x, top - 4, x + column - 10, top + standing_height + 3), fill="#C8C8C8"
        )
        out.paste(im, (x + (column - 10 - im.width) // 2, top))
        draw.text(
            (x, top + standing_height + 15),
            f"{record['heads']:.2f} head lengths",
            font=font(22, True),
            fill="#252726",
        )
    draw.text(
        (margin, top + standing_height + 52),
        f"All figures aligned to {standing_height} px from hair crown to boot sole.",
        font=font(18),
        fill="#545852",
    )
    out.save(destination)
    return {
        "sha256": digest(destination),
        "size": list(out.size),
        "standing_height_px": standing_height,
    }
