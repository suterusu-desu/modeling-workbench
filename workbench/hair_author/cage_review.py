"""Publish matched photographic scalp trials and retain incomplete arms explicitly."""

import html
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from ..tripo_workflow import bakeoff, packs

ARMS = {
    "reference": "Photograph",
    "cage": "1 · Tripo cage",
    "cards": "2 · Layered cards",
    "geom-hair": "3 · GeomHair",
    "artist": "4 · Artist groom",
}
VIEWS = ("front", "left", "right", "front-left", "back")


def publish(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    pack = Path(cfg["pack"])
    marks = packs.read(pack / "normalization.json")["views"]
    blocked = packs.read(root / "geom-hair/admission.json")
    neural_blocked = blocked["status"] == "blocked"
    rendered = [
        arm
        for arm in ARMS
        if arm != "reference" and (arm != "geom-hair" or not neural_blocked)
    ]
    font = ImageFont.truetype("segoeui.ttf", 16)
    thumb = 258
    grid = Image.new("RGB", (5 * thumb, 5 * (thumb + 25)), "#202224")
    draw = ImageDraw.Draw(grid)
    plates = root / "plates"
    plates.mkdir(exist_ok=True)

    def local(path):
        return html.escape(Path(os.path.relpath(path, root)).as_posix(), quote=True)

    def file(view, arm):
        return (
            pack / "normalized" / (view + ".png")
            if arm == "reference"
            else root / arm / "studio" / (view + ".png")
        )

    def absent(size):
        im = Image.new("RGB", size, "#2b2e32")
        d = ImageDraw.Draw(im)
        d.multiline_text(
            (12, size[1] * 0.44),
            "No strand result\nCUDA extension build blocked",
            font=font,
            fill="#d1d2d4",
            spacing=5,
        )
        return im

    def fig(path, label):
        url = local(path)
        return f'<figure><a href="{url}"><img loading="lazy" src="{url}" alt="{html.escape(label)}"></a><figcaption>{html.escape(label)}</figcaption></figure>'

    rows = []
    stats = {}
    for y, view in enumerate(VIEWS):
        source = bakeoff.plate(file(view, "reference"))[0]
        target = (
            np.asarray(
                Image.open(root / "cage/carved/refs" / (view + "_mask.png")).convert(
                    "L"
                )
            )
            > 127
        )
        cells = []
        statistics = {}
        for x, (arm, label) in enumerate(ARMS.items()):
            if arm == "geom-hair" and neural_blocked:
                im = absent((thumb, thumb))
                cells.append(
                    '<div class="blocked">GeomHair<br><a href="geom-hair/build.log">Build diagnostic</a></div>'
                )
            else:
                path = file(view, arm)
                im = bakeoff.plate(path)[0]
                if im.size != source.size:
                    raise ValueError("Photo and render dimensions differ")
                cells.append(fig(path, label))
                if arm != "reference":
                    diff = ImageChops.difference(im, source)
                    hair = (
                        np.array(
                            Image.open(
                                root / arm / "studio" / (view + "-matte.png")
                            ).getchannel("A")
                        )
                        >= 128
                    )
                    union = hair | target
                    common = hair & target
                    statistics[arm] = {
                        "hair_mask_iou": float(common.sum() / union.sum()),
                        "mean_rgb_absolute_error_on_common_hair": float(
                            np.asarray(diff)[common].mean()
                        )
                        if common.any()
                        else None,
                    }
                    diff.point(lambda v: min(255, 4 * v)).save(
                        plates / (view + "-" + arm + "-diff.png")
                    )
            draw.text(
                (x * thumb + 5, y * (thumb + 25) + 3),
                view + " · " + label,
                fill="white",
                font=font,
            )
            grid.paste(
                im.resize((thumb, thumb), Image.Resampling.LANCZOS),
                (x * thumb, y * (thumb + 25) + 25),
            )
        stats[view] = statistics
        links = " · ".join(
            f'<a href="plates/{view}-{arm}-diff.png">{ARMS[arm]} 4× diff</a>'
            for arm in rendered
        )
        rows.append(
            f'<h2>{view}</h2><div class="row">{"".join(cells)}</div><p><a href="clay/studio/{view}.png">Native cage clay</a> · {links}</p>'
        )
    grid.save(root / "bakeoff-grid.png")
    macro_centers = {
        "part": (
            "front",
            np.array(marks["front"]["after"]["crown"]) * 0.65
            + np.array(marks["front"]["after"]["pupils"]) * 0.35,
        ),
        "forelock": (
            "front-left",
            (
                np.array(marks["front-left"]["after"]["pupils"])
                + marks["front-left"]["after"]["crown"]
            )
            / 2,
        ),
        "ear-curtain": (
            "left",
            (
                np.array(marks["left"]["after"]["ear_top"])
                + marks["left"]["after"]["ear_bottom"]
            )
            / 2,
        ),
        "crown": ("back", np.array(marks["back"]["after"]["crown"]) + [0, 220]),
        "nape": (
            "back",
            (
                np.array(marks["back"]["after"]["ear_bottom"])
                + marks["back"]["after"]["neck_cut"]
            )
            / 2,
        ),
    }
    for macro, (view, center) in macro_centers.items():
        cells = []
        size = np.array(Image.open(file(view, "reference")).size)
        start = np.rint(center - 256).astype(int).clip(0, size - 512)
        box = (*start, *(start + 512))
        for arm, label in ARMS.items():
            if arm == "geom-hair" and neural_blocked:
                cells.append('<div class="blocked">No neural render</div>')
                continue
            dst = plates / (macro + "-" + arm + ".png")
            bakeoff.plate(file(view, arm))[0].crop(box).save(dst)
            cells.append(fig(dst, label))
        rows.append(
            f'<h2>{macro} · native 512 px crop</h2><div class="row">{"".join(cells)}</div>'
        )
    packs.write(root / "metrics.json", stats)
    inspection = root / "inspection.json"
    finding = (
        html.escape(packs.read(inspection)["assessment"]) if inspection.exists() else ""
    )
    opt = root / "cage/retopology.json"
    retopo = (
        html.escape(packs.read(opt)["status_text"])
        + ' <a href="cage/retopology.json">Studio receipt</a>'
        if opt.exists()
        else ""
    )
    texture_note = ""
    supplement = root / "textured/studio/front.png"
    if supplement.exists():
        texture_note = (
            '<h2>Returned Tripo texture</h2><div class="row">'
            + "".join(fig(root / "textured/studio" / (v + ".png"), v) for v in VIEWS)
            + "</div>"
        )
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Veteran scalp bake-off</title>
<style>body{{background:#17191c;color:#eee;font:16px system-ui;margin:2.5vw}}a{{color:#a4d9ee}}.row{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px}}figure{{margin:0}}img{{display:block;width:100%;background:#ccc}}.blocked{{display:grid;place-content:center;text-align:center;background:#292c30;color:#c6c9cf}}h2{{margin:2rem 0 .6rem}}figcaption{{padding:4px 0}}@media(max-width:760px){{.row{{grid-template-columns:repeat(2,1fr)}}}}</style>
<h1>Veteran v3 scalp comparison</h1><p>{finding}</p><p><a href="bakeoff-grid.png">Five-view comparison grid</a> · <a href="{local(Path(cfg["floor"]) / "review.html")}">Conformed v3 face and eye audit</a> · <a href="{html.escape(cfg["bare_review"])}">Bare-head candidates</a> · <a href="../../turnaround/tripo-v3/head-clean/review.html">Original overlays</a></p>
<p>Each arm shares the bare head, camera, stationary overhead key, fill and exposure. The reference retains its original photographic lighting. The cage control uses a uniform dark material to reveal the native surface relief. Each macro opens at one image pixel per rendered pixel.</p>
<p><a href="cage/carved/carve.json">Carve</a> · <a href="cards/cards.json">Ribbon layers</a> · <a href="artist/fit.json">Artist cage deformation</a> · <a href="artist/clearance.json">Neutral strand clearance</a> · <a href="geom-hair/admission.json">GeomHair admission</a> · <a href="metrics.json">Hair mask and RGB measurements</a></p><p>{retopo}</p>'''
    table = (
        "<h2>Photographic hair silhouette</h2><table><thead><tr><th>View</th>"
        + "".join(f"<th>{ARMS[a]}</th>" for a in rendered)
        + "</tr></thead><tbody>"
    )
    for view in VIEWS:
        table += (
            "<tr><th>"
            + view
            + "</th>"
            + "".join(
                f"<td>{stats[view][a]['hair_mask_iou']:.3f}</td>" for a in rendered
            )
            + "</tr>"
        )
    table += "</tbody></table><p>Intersection over union of the rendered hair matte and the photograph’s hair mask. The five portrait comparisons also show differences in the photographed face, lighting and background.</p>"
    floor = Path(cfg["floor"])
    upstream = root / cfg["bare_review"]
    original = root / "../../turnaround/tripo-v3/head-clean/proof"
    witnesses = []
    for view in ("front", "left", "right", "front-left", "front-right"):
        face = {"left": "left-profile", "right": "right-profile"}.get(view, view)
        witnesses.append(
            "<h3>"
            + view
            + '</h3><div class="row">'
            + "".join(
                fig(path, caption)
                for path, caption in (
                    (original / view / "overlay.png", "Bare and haired photo overlay"),
                    (
                        upstream.parent / "candidate-a" / view / "overcast-split.png",
                        "Candidate A center split",
                    ),
                    (
                        upstream.parent / "candidate-b" / view / "overcast-split.png",
                        "Candidate B center split",
                    ),
                    (
                        floor / "renders/full/overcast/neutral" / (face + ".png"),
                        "Conformed head",
                    ),
                    (
                        floor / "review-plates" / (face + "-diff-4x.png"),
                        "Face difference ×4",
                    ),
                )
            )
            + "</div>"
        )
    (root / "review.html").write_text(
        page
        + "".join(rows)
        + table
        + texture_note
        + "<h2>Head selection and conformance</h2>"
        + "".join(witnesses)
        + "</html>",
        encoding="utf8",
    )
