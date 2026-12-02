"""Place one untouched haired sheet in the previously locked clean upper-face cameras."""

from pathlib import Path
import numpy as np
from PIL import Image
from . import packs
from .sheet_turnaround import VIEWS, _rulers
from ..likeness_audit.features import Landmarks, rgb
from ..metahuman.upper_face_camera import RIGID


def scale_shift(src, dst):
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    a, b = src - src.mean(0), dst - dst.mean(0)
    scale = np.sum(a * b) / np.sum(a * a)
    if scale <= 0:
        raise ValueError("View handedness or anchor order differs")
    return scale, dst.mean(0) - scale * src.mean(0)


def publish(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    clean, folder, scan = map(Path, (cfg["clean"], cfg["haired"], cfg["scan"]))
    raw = Image.open(folder / cfg["winner"]).convert("RGB")
    side = raw.width // 3
    if raw.size != (3 * side, 2 * side):
        raise ValueError("Expected square cells on a 3 by 2 grid")
    anchors = packs.read(folder / "native-marks.json")
    audit = packs.read(clean / "epipolar-audit.json")
    cams = packs.read(scan / "studio-cameras.json")
    size = audit["output_side_px"]
    dest = int(np.ceil(size * 1.35 / 8) * 8)
    margin = np.array([(dest - size) // 2, dest - size])
    eyes = Landmarks()
    rows = {}
    try:
        for name in ("front", "left", "right", "front-left", "front-right", "back"):
            i = VIEWS.index(name)
            x, y = (i % 3) * side, (i // 3) * side
            cell = raw.crop((x, y, x + side, y + side))
            marks = anchors[name].copy()
            if name in ("left", "right"):
                src = marks.pop("rigid")
                dst = packs.read(scan / "profile-anchors.json")[name]["photo"]
            elif name != "back":
                ha, bare = eyes(np.array(cell)), eyes(rgb(clean / (name + ".png")))
                if ha is None or bare is None:
                    raise ValueError(f"No paired upper-face detections in {name}")
                ids = sorted(RIGID)
                src, dst = ha[ids], bare[ids]
                marks.update(
                    brow=ha[[105, 334]].mean(0),
                    pupils=ha[[468, 473]].mean(0),
                    nose_tip=ha[1],
                    nose_base=ha[2],
                    lip_seam=ha[[13, 14]].mean(0),
                    chin=ha[152],
                )
            if name == "back":
                scale = rows["front"]["uniform_scale"]
                shift = np.array(
                    audit["views"][name]["normalized_xy"]["ear_bottom"]
                ) - scale * np.array(marks["ear_bottom"])
                err = None
            else:
                scale, shift = scale_shift(src, dst)
                err = np.linalg.norm(
                    scale * np.array(src) + shift - dst, axis=1
                ).tolist()
            shift += margin
            # The expanded film records extra hair headroom at the original clean pixel scale.
            inv = (1 / scale, 0, -shift[0] / scale, 0, 1 / scale, -shift[1] / scale)
            bg = tuple(np.median(np.array(cell)[:4, :12], axis=(0, 1)).astype(int))
            cell.transform(
                (dest, dest),
                Image.Transform.AFFINE,
                inv,
                Image.Resampling.BICUBIC,
                fillcolor=bg,
            ).save(folder / (name + ".png"))
            norm = {k: (np.array(v) * scale + shift).tolist() for k, v in marks.items()}
            cam = cams[name]
            mat = np.array(cam["projection"])
            mat[:, 3] += margin
            cams[name] = {**cam, "projection": mat.tolist(), "size": [dest, dest]}
            rows[name] = dict(
                uniform_scale=float(scale),
                translation_xy=shift.tolist(),
                normalized_xy=norm,
                upper_face_residual_px=err,
                sha256=packs.sha(folder / (name + ".png")),
                dy_from_clean_px={
                    k: float(
                        xy[1] - margin[1] - audit["views"][name]["normalized_xy"][k][1]
                    )
                    for k, xy in norm.items()
                    if k in audit["views"][name]["normalized_xy"]
                },
            )
    finally:
        eyes.close()
    _rulers(folder, dest, rows)
    packs.write(root / "studio-cameras.json", cams)
    packs.write(
        folder / "epipolar-audit.json",
        dict(
            source_sheet=str(folder / cfg["winner"]),
            source_sha256=packs.sha(folder / cfg["winner"]),
            source_inputs={
                str(f): packs.sha(f)
                for f in (Path(cfg["original"]), Path(audit["source_sheet"]))
            },
            clean_camera_sha256=packs.sha(scan / "studio-cameras.json"),
            clean_origin_px=margin.tolist(),
            output_side_px=dest,
            method="Uniform scale and translation on iris and nose observations. Rear inherits front scale and uses visible lobes. Crown marks the top of hair. Lips and chin are checks only.",
            views=rows,
        ),
    )
