"""Render the living blink at native eye scale, using the same strand portrait renderer."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from .performance import FPS


def read(path):
    return json.loads(path.read_text())


def render(root, start, stop):
    from ..hair_author.finalist_studio import render as portrait
    from .calibration import NativePerformer
    from .performance import performance

    root = Path(root)
    case = read(root / "case.json")
    floor = Path(case["floor"])
    player = NativePerformer(
        read(floor / "pass.json")["bindings"], floor / "veteran_head.dna", floor
    )
    speech = read(floor / "speech.json")
    marks = read(Path(case["pack"]) / "normalization.json")["views"]["front"]["after"]
    x, y = np.rint(marks["pupils"]).astype(int)
    box = [int(v) for v in (x - 246, y - 92, x + 246, y + 72)]
    for i in range(start, stop):
        pose = f"living-blink-{i:04d}"
        geom, out, _ = player.evaluate(*performance(i / FPS, FPS, speech))
        np.savez(floor / "poses" / (pose + ".npz"), **geom, weights=out[3])
        portrait(
            root, ["front"], stage="ridge", pose=pose, destination="blink", crop=box
        )
        print("Rendered", pose, flush=True)


def publish(root, start, stop):
    from PIL import Image, ImageDraw
    from .movies import encode
    from ..tripo_workflow import packs

    root = Path(root)
    out = root / "blink"
    paths = [out / f"living-blink-{i:04d}" / "front.png" for i in range(start, stop)]
    frames = []
    for path in paths:
        with Image.open(path) as im:
            frames.append(im.convert("RGB"))
    width, height = frames[0].size
    # Integer render borders can round down a pixel. H.264 requires even dimensions.
    frames = [im.crop((0, 0, width - width % 2, height - height % 2)) for im in frames]
    encode(out / "quarter-speed.mp4", frames, Fraction(FPS, 4))
    chosen = list(range(0, len(frames), 2))
    sheet = Image.new(
        "RGB", (2 * width, ((len(chosen) + 1) // 2) * (height + 22)), "#202529"
    )
    draw = ImageDraw.Draw(sheet)
    for j, i in enumerate(chosen):
        x, y = j % 2 * width, j // 2 * (height + 22)
        sheet.paste(frames[i], (x, y))
        draw.text(
            (x + 5, y + height + 2),
            f"Frame {start + i}  /  {(start + i) / FPS:.2f} s",
            fill="white",
        )
    sheet.save(out / "blink-frames.jpg", quality=96)
    packs.write(
        out / "timing.json",
        dict(
            source_fps=FPS,
            first=start,
            last=stop - 1,
            playback_fps=FPS / 4,
            frames=len(frames),
        ),
    )
