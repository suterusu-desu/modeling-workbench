"""Resolve subpixel fibres on a doubled Cycles grid, then compare at the native photo size."""

from pathlib import Path
from PIL import Image

from ..likeness_audit.audit import VIEWS, digest, read, save
from ..metahuman.photo_pass import render
from .photography import MACROS


def capture(case, folder, stage, *, labels=None):
    case = read(case)
    out = Path(folder)
    face = Path(case["neutral"]).parent.parent
    floor = Path(case["floor"])
    base = Path(case["baseline_hair"])
    native = Image.open(Path(case["pack"]) / "normalized/front.png").size
    if native[0] != native[1]:
        raise ValueError("Registered scalp portraits require a square image")
    poses = ("head-turn-35", "speech", "blink")
    names = list(VIEWS.values())
    control = stage == "control"
    light = "raking" if stage == "raking" else "overcast"
    if stage == "detail":
        names = [*MACROS, "macro-forelock", *poses]
    if labels is not None:
        if not labels or not set(labels) <= set(names):
            raise ValueError("Unknown camera for the sampling stage")
        names = list(labels)
    dst = out / "registered-floor" if control else out
    receipt = dst / (
        "sampling-" + stage + ("-" + "-".join(names) if labels else "") + ".json"
    )
    # A failed or partial retry must not leave a valid-looking full capture.
    receipt.unlink(missing_ok=True)
    if labels:
        (dst / ("sampling-" + stage + ".json")).unlink(missing_ok=True)
    captured = {}
    high = dst / "cycles-2x"
    high.mkdir(parents=True, exist_ok=True)
    opts = dict(
        samples=192, resolution=2 * native[0], light=light, cameras=str(case["cameras"])
    )
    if control:
        opts["appearance"] = str(floor / "lookdev")
    for i in range(0, len(names), 4):
        batch = names[i : i + 4]
        render(
            floor if control else face,
            base if control else out,
            high,
            dict(opts, labels=batch),
        )
        path = dst / light
        path.mkdir(exist_ok=True)
        for name in batch:
            for suffix in (".png",) if name in poses else (".png", "-alpha.png"):
                key = name + suffix
                with Image.open(high / light / key) as im:
                    if im.size != tuple(2 * x for x in native):
                        raise ValueError("Raw Cycles grid differs")
                    filter = (
                        Image.Resampling.BOX
                        if suffix == "-alpha.png"
                        else Image.Resampling.LANCZOS
                    )
                    im.resize(native, filter).save(path / key)
                captured[key] = digest(path / key)
    save(
        receipt,
        dict(
            native_grid=list(native),
            cycles_grid=[2 * native[0], 2 * native[1]],
            samples=192,
            views=names,
            native_sha256=captured,
            beauty_filter="Lanczos on premultiplied RGBA",
            coverage_filter="box area",
            lighting=light,
        ),
    )
