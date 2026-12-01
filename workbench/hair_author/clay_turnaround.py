"""Measure a clay hair turnaround on its photographic frame before Studio submission."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw

from ..tripo_workflow import packs


def detailed_hair(image):
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY).astype("f4")
    high = abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.7))
    # Clay ridges and flyaways have high local contrast against the smooth mannequin.
    detail = cv2.blur(high, (7, 7))
    mask = ((detail > 2.45) & (gray < 184)) | (gray < 107)
    return cv2.morphologyEx(mask.astype("u1"), cv2.MORPH_CLOSE, np.ones((7, 7), "u1"))


def frame_offsets(source, clay):
    """Median signed silhouette offsets on left, right and crown stations in native pixels."""
    h, w = source.shape

    def spans(a):
        supported = a.sum(1) > 28
        lo, hi = np.argmax(a, axis=1), w - 1 - np.argmax(a[:, ::-1], axis=1)
        top = a.argmax(0)
        return supported, lo, hi, top

    source_present, left, right, top = spans(source)
    clay_present, clay_left, clay_right, clay_top = spans(clay)
    y = np.arange(h)
    good = source_present & clay_present & (y > h * 0.20) & (y < h * 0.60)
    cols = (np.arange(w) > w * 0.3) & (np.arange(w) < w * 0.70)
    cols &= np.any(source, axis=0) & np.any(clay, axis=0)
    if not good.any() or not cols.any():
        raise ValueError("No common silhouette stations on the native frame")
    return {
        "left_px": float(np.median((clay_left - left)[good])),
        "right_px": float(np.median((clay_right - right)[good])),
        "crown_px": float(np.median((clay_top - top)[cols])),
    }


def audit(root, masks):
    root, masks = Path(root), Path(masks)
    receipt = packs.read(root / "inputs.json")
    if receipt["source_origin"] != "original-art":
        raise ValueError("Clay turnaround requires original photographic art")
    qa = root / "qa"
    qa.mkdir(exist_ok=True)
    rows = []
    for name, entry in receipt["views"].items():
        photo_path = Path(entry["photo"])
        clay_path = root / "generated" / (name + ".png")
        if (
            packs.sha(photo_path) != entry["photo_sha256"]
            or packs.sha(clay_path) != entry["clay_sha256"]
        ):
            raise ValueError("Unexpected input pixels in " + name)
        photo, clay = [Image.open(p).convert("RGB") for p in (photo_path, clay_path)]
        if photo.size != clay.size:
            raise ValueError("Native photographic size changed")
        source = (
            np.array(Image.open(masks / (name + "_mask.png")).convert("L")) > 127
        ).astype("u1")
        observed = detailed_hair(clay)
        rgb = np.asarray(photo).astype(int)
        photo_strands = (rgb.mean(2) < 175) & (np.ptp(rgb, axis=2) < 48)
        # The coarse historical mask omits flyaways. Measure the outside envelope on photographic pixels.
        framing = frame_offsets(photo_strands, observed)
        if source.shape != observed.shape:
            raise ValueError("Source matte dimensions changed")
        colors = np.asarray(clay).copy()
        for mask, color in [(source, [19, 128, 244]), (observed, [246, 94, 34])]:
            edge = cv2.morphologyEx(
                cv2.medianBlur(mask, 5), cv2.MORPH_GRADIENT, np.ones((3, 3), "u1")
            )
            colors[edge > 0] = color
        overlay = Image.fromarray(colors)
        overlay.save(qa / (name + "-edges.png"))
        Image.blend(photo, clay, 0.50).save(qa / (name + "-overlay.png"))
        ImageChops.difference(photo, clay).save(qa / (name + "-diff.png"))
        rows.append(
            (
                name,
                photo,
                clay,
                overlay,
                {
                    "native_size": photo.size,
                    "identity_camera": True,
                    "translation_applied_px": [0, 0],
                    "scale_applied": 1.0,
                    "estimated_edges": framing,
                    "coarse_matte_edges": frame_offsets(source, observed),
                    "silhouette_iou": float(
                        np.sum(source & observed) / np.sum(source | observed)
                    ),
                },
            )
        )
    sheet = Image.new("RGB", (900, len(rows) * 318), "#202326")
    labels = ImageDraw.Draw(sheet)
    for i, (name, *items) in enumerate(rows):
        for j, im in enumerate(items[:3]):
            sheet.paste(
                im.resize((300, 300), Image.Resampling.LANCZOS), (j * 300, i * 318)
            )
        labels.text((6, i * 318 + 300), name, fill="white")
    sheet.save(qa / "contact-sheet.jpg", quality=94)
    packs.write(qa / "measurements.json", {row[0]: row[-1] for row in rows})
