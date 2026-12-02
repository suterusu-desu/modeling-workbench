"""Contact sheet of native UE wardrobe previews and on-head candidate fronts."""

import json
from pathlib import Path

from PIL import Image, ImageDraw

from .review import opaque


def sheet(root):
    root = Path(root)
    folder = root / "wardrobe"
    records = json.loads((folder / "styles.json").read_text())
    width, height = 192, 190
    count = (len(records) + 5) // 6
    board = Image.new("RGB", (6 * width, count * height), (39, 40, 42))
    draw = ImageDraw.Draw(board)
    for index, row in enumerate(records):
        left = index % 6 * width
        top = index // 6 * height
        photo = folder / (row["thumbnail"] or "_missing")
        fitted = root / row["name"] / "strands/front.png"
        if photo.is_file() or fitted.is_file():
            im = opaque(photo if photo.is_file() else fitted)
            im.thumbnail((width - 4, height - 28))
            board.paste(im, (left + (width - im.width) // 2, top))
        else:
            draw.text((left + 12, top + 70), "Installed groom", fill="white")
        draw.text(
            (left + 4, top + height - 23),
            row["name"].removeprefix("Hair_"),
            fill=(235, 235, 235),
        )
    board.save(folder / "installed.jpg", quality=94)
