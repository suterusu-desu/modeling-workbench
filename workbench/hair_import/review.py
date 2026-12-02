"""Private 1:1 review of approved cameras, native cards and strands."""

from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

from .studio import VIEWS


def opaque(path, background=(202, 202, 204)):
    im = Image.open(path).convert("RGBA")
    flat = Image.new("RGBA", im.size, background + (255,))
    flat.alpha_composite(im)
    return flat.convert("RGB")


def row(images, labels):
    width, height = images[0].size
    out = Image.new("RGB", (width * len(images), height + 35), (30, 30, 32))
    draw = ImageDraw.Draw(out)
    for col, (im, label) in enumerate(zip(images, labels, strict=True)):
        if im.size != (width, height):
            raise ValueError("Mismatched review camera resolution")
        out.paste(im, (width * col, 35))
        draw.text((col * width + 14, 11), label)
    return out


def gallery(root, reference, styles):
    root, reference = Path(root), Path(reference)
    out = root / "plates"
    out.mkdir(exist_ok=True)
    for name in styles:
        for view in VIEWS:
            ref = opaque(reference / (view + ".png"))
            images = [ref] + [
                opaque(root / name / rep / (view + ".png"))
                for rep in ("cards", "strands")
            ]
            path = name + "-" + view + ".png"
            row(images, ["Roll-02", "UE cards", "UE strands"]).save(out / path)
            diff_path = name + "-" + view + "-diff.png"
            diffs = [ImageChops.difference(ref, image) for image in images[1:]]
            row(
                diffs,
                ["Absolute RGB difference, cards", "Absolute RGB difference, strands"],
            ).save(out / diff_path)
