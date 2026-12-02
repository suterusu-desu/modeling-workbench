"""Publish a private, relocatable, native-resolution hairstyle comparison."""

import html
import json
import shutil
from pathlib import Path

from .adapt_fit import mask, reference_score
from .review import gallery, opaque, row
from .studio import VIEWS
from .wardrobe import sheet


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rendered_plate(path, images, labels):
    row(images, labels).save(path)


def publish(root, reference, styles, winner, box):
    root, reference = Path(root), Path(reference)
    gallery(root, reference, styles)
    sheet(root)
    edit = root / winner / "roll-02-edit"
    plates = root / "plates"
    controls = read(root / "visual-review.json")
    refs = root / "references"
    refs.mkdir(exist_ok=True)
    data = {}
    facts = {}
    stock_scores = {name: {} for name in styles}

    def groups(directory):
        return sum(
            g["curves"] for g in read(directory / "archive-reopen.json")["groups"]
        )

    for name in styles:
        linkbase = root / name
        facts[name] = {
            "strands": groups(linkbase / "strands"),
            "guides": groups(linkbase / "guides"),
            "triangles": sum(
                g["triangles"]
                for g in read(linkbase / "cards/reopen/binding.json")["objects"]
            ),
        }
    for v in VIEWS:
        shutil.copy2(reference / (v + ".png"), refs / (v + ".png"))
        target = mask(root / "reference-mattes" / (v + ".png"))
        data[v] = {}
        for rep in ("cards", "strands"):
            ref = opaque(refs / (v + ".png"))
            stock = opaque(root / winner / rep / (v + ".png"))
            changed = opaque(edit / rep / (v + ".png"))
            rendered_plate(
                plates / f"winner-{rep}-{v}.png",
                [ref, stock, changed],
                ["Roll-02", "As imported", "Gentle edit"],
            )
        for name in styles:
            native = mask(root / name / "strands/matte" / (v + ".png"), True)
            stock_scores[name][v] = reference_score(native, target)
        new = mask(edit / "strands/matte" / (v + ".png"), True)
        data[v].update(
            stock=stock_scores[winner][v], edited=reference_score(new, target)
        )
    part = opaque(refs / "front.png").crop(box)
    for rep in ("strands", "cards"):
        rendered_plate(
            plates / f"winner-{rep}-part-and-fringe.png",
            [
                part,
                opaque(root / winner / rep / "part-and-fringe.png"),
                opaque(edit / rep / "part-and-fringe.png"),
            ],
            ["Roll-02 native crop", "As imported", "Gentle edit"],
        )
    for name in styles:
        rendered_plate(
            plates / f"{name}-part-and-fringe.png",
            [
                part,
                opaque(root / name / "cards/part-and-fringe.png"),
                opaque(root / name / "strands/part-and-fringe.png"),
            ],
            ["Roll-02 native crop", "UE cards", "UE strands"],
        )
    (root / "silhouette-comparison.json").write_text(json.dumps(data, indent=2))
    (root / "stock-silhouettes.json").write_text(json.dumps(stock_scores, indent=2))
    views = [*VIEWS, "part-and-fringe"]

    def figure(path, label):
        url = html.escape(path, quote=True)
        return f'<figure><a href="{url}"><img src="{url}" alt="{html.escape(label)}" loading="lazy"></a><figcaption>{html.escape(label)}</figcaption></figure>'

    def chooser(key):
        return (
            f"<label>View <select onchange=\"showView('{key}',this.value)\">"
            + "".join(f'<option value="{v}">{v}</option>' for v in views)
            + "</select></label>"
        )

    def section(key, items):
        return chooser(key) + "".join(
            f'<div data-set="{key}" data-view="{v}"'
            + (" hidden" if i else "")
            + ">"
            + content
            + "</div>"
            for i, (v, content) in enumerate(items)
        )

    def stock_plates(view):
        blocks = []
        for name in styles:
            blocks.append(
                figure(f"plates/{name}-{view}.png", controls["styles"][name]["label"])
            )
            if view in VIEWS:
                blocks.append(
                    f'<a href="plates/{name}-{view}-diff.png">Pixel difference from roll-02</a>'
                )
        return "".join(blocks)

    css = """body{max-width:1500px;margin:32px auto;padding:0 24px;background:#202221;color:#eceeea;font:16px/1.5 Inter,Segoe UI,sans-serif}
    h1{font-size:clamp(29px,4vw,52px);line-height:1.1;margin:.6em 0 .25em}h2{margin:2em 0 .4em}a{color:#a6dac1}
    figure{margin:12px 0 20px}img{max-width:100%;height:auto;display:block}figcaption,small{color:#c0c7c1}
    table{border-collapse:collapse}th,td{padding:5px 16px 5px 0;text-align:left}tr{border-bottom:1px solid #4c504b}
    p{max-width:100ch}select{color:inherit;background:#303431;border:1px solid #767c76;padding:6px}
    nav{display:flex;gap:18px;flex-wrap:wrap}section{margin-bottom:36px}"""
    body = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Veteran · scalp hair review</title><style>"
        + css
        + "</style><main><h1>Veteran · scalp hair review</h1>",
        '<nav><a href="#stock">Stock shortlist</a><a href="#edit">Gentle edit</a><a href="#assets">Files and controls</a></nav>',
        "<p>"
        + html.escape(controls["summary"])
        + '</p><section id="stock"><h2>Three stock hairstyles</h2>',
        "<p>Each row shows roll-02, the native cards, and the native strands. All styles share the fitted head, camera, studio light and dark pigment. The photo has its original lighting.</p>",
        section("stock", [(v, stock_plates(v)) for v in views]),
        '<p><a href="stock-silhouettes.json">Six-view stock silhouette measurements</a></p>',
        '</section><section id="edit"><h2>'
        + html.escape(controls["winner_label"])
        + "</h2>",
        "<p>Each strip shows the roll-02 photograph, the stock groom on the signed head, and the gentle edit. Open a strip to see native pixels.</p>",
        section(
            "edit",
            [
                (
                    v,
                    figure(f"plates/winner-strands-{v}.png", "Strands")
                    + figure(f"plates/winner-cards-{v}.png", "Cards"),
                )
                for v in views
            ],
        ),
        f'<p><a href="{winner}/roll-02-edit/strands/sculpt.blend">Open the packed Curve Sculpt scene</a> · <a href="{winner}/roll-02-edit/strands/sculpt-reopen.json">Sculpt reopen receipt</a></p>',
        "<p>"
        + html.escape(controls["edit"])
        + "</p><h3>Hair silhouette overlap</h3><table><tr><th>View</th><th>Stock</th><th>Edit</th></tr>",
    ]
    body.extend(
        f"<tr><td>{v}</td><td>{d['stock']:.3f}</td><td>{d['edited']:.3f}</td></tr>"
        for v, d in data.items()
    )
    body.append(
        "</table><p><small>Intersection over union of the photographed hair mask and a face-occluded strand render at 50% alpha. Each pair uses the same upper-face camera.</small></p>"
    )
    body.append(
        '</section><section id="assets"><h2>Files and controls</h2><table><tr><th>Style</th><th>Strands</th><th>Guides</th><th>LOD0 card triangles</th><th>Local exports</th></tr>'
    )
    for name in styles:
        stat = facts[name]
        body.append(
            f"<tr><td>{html.escape(controls['styles'][name]['label'])}</td><td>{stat['strands']:,}</td><td>{stat['guides']:,}</td><td>{stat['triangles']:,}</td><td>"
            f'<a href="{name}/strands/hair.abc">Strands</a> · <a href="{name}/guides/guides.abc">Guides</a> · <a href="{name}/cards/hair.glb">Cards</a> · <a href="{name}/cards/textures/channels.json">Atlases</a></td></tr>'
        )
    body.append("</table>")
    for info in controls["styles"].values():
        body.append(
            "<p><strong>"
            + html.escape(info["label"])
            + "</strong> "
            + html.escape(info["finding"])
            + "</p>"
        )
    body.extend(["<p>" + html.escape(s) + "</p>" for s in controls["controls"]])
    body.append(
        f'<p><a href="wardrobe/installed.jpg">Installed wardrobe</a> · <a href="wardrobe/styles.json">UE asset registry</a> · <a href="locked-face.json">Signed-face comparison</a> · <a href="{winner}/roll-02-edit/strands/geometry-check.json">Edited points and roots</a></p>'
        f'<p>Edited assets · <a href="{winner}/roll-02-edit/cards/hair.glb">cards</a> · <a href="{winner}/roll-02-edit/strands/hair.abc">strands</a> · <a href="{winner}/roll-02-edit/strands/guides.abc">guides</a></p>'
    )
    body.append(
        '</section></main><script>function showView(k,v){for(const d of document.querySelectorAll("[data-set]"))if(d.dataset.set===k)d.hidden=d.dataset.view!==v}</script></html>'
    )
    (root / "review.html").write_text("".join(body), encoding="utf8")
    return {"styles": facts, "silhouettes": data, "review": str(root / "review.html")}
