"""Publish native photographic diagnostics with the fitted head and camera held fixed."""

from pathlib import Path
import html
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw
from ..likeness_audit.features import Landmarks, rgb
from ..tripo_workflow import packs
from ..tripo_workflow.landmarks import matte
from .clean_plates import CHAINS, trace
from .portrait_overlays import _edge, ghost, occupancy
from .paired_follicles import exposed_skin


VIEWS = ("front", "left", "right", "back", "front-left", "front-right")


def verify_gate(root):
    from html.parser import HTMLParser
    from .identity_review import limbus_circle, stroma
    from ..hair_author.projection import project

    root = Path(root)
    cfg = packs.read(root / "case.json")
    head, photos = Path(cfg["head"]), Path(cfg["haired"])
    hair = root / "facial-hair"
    info = packs.read(hair / "groom.json")
    current = packs.sha(head / "veteran_head.dna")
    if current != cfg["dna_sha256"] or current != info["head"]["dnaSHA256"]:
        raise ValueError("Inconsistent head identity")
    clearance = packs.read(hair / "verification.json")
    for group, record in clearance.items():
        if record["qualified"] != info["groups"][group]["strands"]:
            raise ValueError("Group count mismatch: " + group)
        for pose, stats in record["poses"].items():
            if any(stats.values()):
                raise ValueError((group, pose, stats))
        gltf = packs.read(hair / "rtxcr" / (group + ".gltf"))
        if "NV_materials_hair" not in gltf["extensionsUsed"]:
            raise ValueError("Missing RTXCR hair material")
    protected = packs.read(head / "performance-clearance.json")
    contacts = sum(sum(row["exterior_contacts_lr"]) for row in protected.values())
    cam = packs.read(root / "studio-cameras.json")["front"]
    pixels = rgb(root / "renders/front.png")
    scale = pixels.shape[1] / cam["size"][0]
    eye = {}
    with np.load(head / "scan-landmarks.npz") as marks:
        for role, side in (("eyeLeft", "l"), ("eyeRight", "r")):
            ring = (project(cam, marks["crv_iris_" + side]) + 0.5) * scale - 0.5
            seed = [*ring.mean(0), np.ptp(ring[:, 0]) / 2]
            circle = limbus_circle(pixels, seed)
            cx, cy, rad = circle
            yy, xx = np.indices(pixels.shape[:2])
            inner = np.hypot(xx - cx, yy - cy) < 0.76 * rad
            eye[role] = dict(
                stroma_rgb=stroma(pixels, circle),
                catchlight_pixels=int(np.count_nonzero(inner & (pixels.min(2) > 160))),
            )
    source = packs.read(root / "intrinsics/inference.json")["views"]["original"]
    if packs.sha(cfg["original"]) != source["source_sha256"]:
        raise ValueError("Appearance source changed")
    cover = np.asarray(Image.open(root / "lookdev/photographic-coverage.png"))
    before = np.asarray(Image.open(head / "lookdev/skin-albedo.png").convert("RGBA"))
    after = np.asarray(Image.open(root / "lookdev/skin-albedo.png").convert("RGBA"))
    changed = np.any(before != after, axis=2)
    sheet = packs.read(photos / "epipolar-audit.json")
    candidates = {
        p.name: packs.sha(p) for p in sorted((photos / "candidates").glob("roll-*.png"))
    }
    if packs.sha(sheet["source_sheet"]) != sheet["source_sha256"] or any(
        packs.sha(photos / (v + ".png")) != sheet["views"][v]["sha256"] for v in VIEWS
    ):
        raise ValueError("Published sheet or slice changed")

    class Links(HTMLParser):
        files = []

        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if key in ("src", "href"):
                    self.files.append(root / value)

    links = Links()
    links.feed((root / "review.html").read_text(encoding="utf-8"))
    receipt = root / "gate-verification.json"
    for path in links.files:
        if path != receipt and not path.is_file():
            raise FileNotFoundError(path)
    packs.write(
        receipt,
        dict(
            head_sha256=current,
            locked_head_frames=len(protected),
            locked_head_exterior_contacts=contacts,
            facial_strands=info["renderStrands"],
            posed_groom_checks=list(next(iter(clearance.values()))["poses"]),
            attachment_readback=info["readback_passed"],
            eyes=eye,
            changed_albedo_texels=int(changed.sum()),
            changed_outside_quantized_coverage=int((changed & (cover == 0)).sum()),
            raw_candidates=candidates,
            all_review_links_resolved=True,
        ),
    )


def board(files, names, target, *, columns=3):
    images = [Image.open(file).convert("RGB") for file in files]
    w = max(im.width for im in images)
    rows = [
        max(im.height for im in images[i : i + columns]) + 30
        for i in range(0, len(images), columns)
    ]
    board = Image.new("RGB", (w * columns, sum(rows)), (34, 37, 40))
    draw = ImageDraw.Draw(board)
    for i, (im, name) in enumerate(zip(images, names, strict=True)):
        x, y = w * (i % columns), sum(rows[: i // columns])
        draw.text((x + 8, y + 8), name, fill="white")
        board.paste(im, (x, y + 30))
    board.save(target)


def director_mask(photo, foreground, support):
    """Include exposed cheeks, ears and neck even beyond the follicle authoring domain."""
    return foreground & (exposed_skin(photo) | (support > 0.1))


def review(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    head, photos = Path(cfg["head"]), Path(cfg["haired"])
    audit = packs.read(photos / "epipolar-audit.json")
    prior = packs.read(head / "landmark-residuals.json")
    profiles = packs.read(head / "profile-traces.json")
    origin = np.asarray(audit["clean_origin_px"])
    untouched = Image.open(photos / cfg["winner"]).convert("RGB")
    side = untouched.width // 3
    dest = root / "plates"
    dest.mkdir(exist_ok=True)
    y0, x0 = origin[::-1]
    report = {}
    net = Landmarks()
    try:
        for name in VIEWS:
            photo = rgb(photos / (name + ".png"))
            full = Image.open(root / "renders" / (name + ".png")).convert("RGBA")
            small = full.resize(photo.shape[1::-1], Image.Resampling.LANCZOS)
            bg = Image.new("RGBA", small.size, (204, 204, 204, 255))
            model = np.asarray(Image.alpha_composite(bg, small).convert("RGB"))
            masks = matte(photo)[1], np.asarray(small.getchannel("A")) > 127
            curves = []
            field = root / "fields" / (name + ".npz")
            if name.startswith("front"):
                observed = net(photo)
                curves = [
                    trace(photo, observed[indices], 2) for indices in CHAINS.values()
                ]
            elif name in profiles:
                # A material correspondence only seeds the profile trace, which is
                # localized to the actual gradient in this photograph.
                with np.load(field) as data:
                    mapping = data["correspondence"]
                for points in profiles[name]["render"]["curves"].values():
                    px = np.rint(points).astype(int) + origin
                    curves.append(trace(photo, mapping[px[:, 1], px[:, 0]], 5))
            observed = _edge(masks[0], curves)
            rendered = _edge(masks[1], ())
            # The independently traced native inner contours from the locked bare
            # gate are authoritative as neither its camera nor its mesh has moved.
            old = np.array(
                Image.open(head / "plates" / (name + "-contour-overlay.png")).convert(
                    "RGB"
                )
            )
            cyan = (old == [0, 255, 255]).all(2)
            shared = (old == 255).all(2) & (
                cv2.dilate(cyan.astype("u1"), np.ones((5, 5), "u1")) > 0
            )
            h, w = cyan.shape
            rendered[y0 : y0 + h, x0 : x0 + w] |= cyan | shared
            contours = photo.copy()
            contours[observed] = [255, 0, 0]
            contours[rendered] = [0, 255, 255]
            contours[observed & rendered] = 255
            overlays = {"dual-contour": contours, "ghost-50": ghost(photo, model)}
            with Image.open(root / "coverage" / (name + ".png")) as rgba:
                # Fractional samples are alphas, not display-encoded pixel brightness.
                strands = cv2.resize(
                    np.array(rgba.getchannel("A"), "f4") / 255,
                    small.size,
                    interpolation=cv2.INTER_AREA,
                )
            if field.is_file():
                with np.load(field) as data:
                    reference = data["density"].sum(0)
                    visible = data["valid"]
            else:
                reference = visible = np.zeros(photo.shape[:2], "f4")
            valid = director_mask(photo, masks[0], visible)
            overlays["occupancy"] = occupancy(photo, reference, strands, valid)
            match, missing, extra = [
                int(np.count_nonzero(p & valid))
                for p in (
                    (reference >= 0.16) & (strands >= 0.16),
                    (reference >= 0.16) & (strands < 0.16),
                    (reference < 0.16) & (strands >= 0.16),
                )
            ]
            report[name] = dict(
                match=match,
                missing=missing,
                extra=extra,
                iou=match / max(1, match + missing + extra)
                if field.is_file()
                else None,
                observation="paired photographic difference"
                if field.is_file()
                else "exposed rear skin only",
            )
            overlays["diff-4x"] = np.uint8(
                np.clip(4 * np.abs(photo.astype(float) - model), 0, 255)
            )
            Image.fromarray(model).save(dest / (name + "-render.png"))
            for label, pixels in overlays.items():
                Image.fromarray(pixels).save(dest / (name + "-" + label + ".png"))
            for feature, box in prior[name].get("boxes", {}).items():
                rect = np.asarray(box) + np.tile(origin, 2)
                if feature == "mouth-chin":
                    rect = np.clip(rect + [-8, -4, 8, 14], 0, np.tile(small.size, 2))
                # Evaluate the render in the unresampled first-generation panel,
                # so the photographic half of each native macro is 1:1.
                i = VIEWS.index(name)
                xx, yy = (i % 3) * side, (i // 3) * side
                panel = np.array(untouched.crop((xx, yy, xx + side, yy + side)))
                reg = audit["views"][name]
                scale = reg["uniform_scale"]
                shift = np.asarray(reg["translation_xy"])
                bounds = np.clip(
                    np.rint((rect - np.tile(shift, 2)) / scale).astype(int), 0, side
                )
                l, t, r, b = bounds
                gy, gx = np.mgrid[t:b, l:r].astype("f4")
                native_grid = (
                    2 * (np.stack((gx, gy), axis=2) * scale + shift + 0.5) - 0.5
                )
                composite = Image.alpha_composite(
                    Image.new("RGBA", full.size, (204, 204, 204, 255)), full
                ).convert("RGB")
                resampled = cv2.remap(
                    np.asarray(composite),
                    native_grid.astype("f4"),
                    None,
                    cv2.INTER_LINEAR,
                )
                Image.fromarray(ghost(panel[t:b, l:r], resampled)).save(
                    dest / f"{name}-{feature}-ghost.png"
                )
                full.crop(tuple(2 * rect)).save(
                    dest / f"{name}-{feature}-render-native.png"
                )
    finally:
        net.close()
    for label in ("dual-contour", "ghost-50", "occupancy", "diff-4x"):
        board(
            [dest / f"{v}-{label}.png" for v in VIEWS], VIEWS, dest / (label + ".png")
        )
    board(
        [dest / f"front-{region}-ghost.png" for region in ("eye", "mouth-chin")],
        (
            "Eyes and brows | 1:1 original sheet pixels",
            "Mouth and chin | 1:1 original sheet pixels",
        ),
        dest / "ghost-macros.png",
        columns=1,
    )
    packs.write(
        root / "occupancy-measurements.json",
        dict(
            threshold=0.16,
            units="pixels on 640-square reference",
            reference="Lab darkening relative to bare photo, including bare-photo brows/lashes; photographed scalp is outside the facial test",
            views=report,
        ),
    )

    def rel(path):
        return html.escape(os.path.relpath(path, root).replace(os.sep, "/"), quote=True)

    def link(path, label):
        return f'<a href="{rel(path)}">{html.escape(label)}</a>'

    def image(path, label):
        return f'<figure><figcaption>{html.escape(label)}</figcaption><a href="{rel(path)}"><img loading="lazy" alt="{html.escape(label)}" src="{rel(path)}"></a></figure>'

    n = sum(
        g["strands"]
        for g in packs.read(root / "facial-hair/groom.json")["groups"].values()
    )
    content = [
        "<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Veteran • facial hair gate</title>",
        "<style>*{box-sizing:border-box}body{max-width:1320px;margin:auto;padding:32px 20px 64px;background:#191c1f;color:#e6e8ea;font:16px/1.55 system-ui}h1,h2{line-height:1.15}a{color:#91d2e5}p{max-width:90ch}.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:15px}figure{margin:0 0 16px}figcaption{font-size:14px;margin:5px 0}img{max-width:100%;display:block;background:#ccc}table{border-collapse:collapse}td,th{padding:4px 18px 4px 0;text-align:left}</style>",
        f"<h1>Veteran • skin, eyes and facial hair</h1><p>Roll 03 bare-head geometry with {n:,} triangle-bound strands. All six neutral portraits use the locked upper-face camera. Blender 5.2.1 rendered 1,280 px at 384 samples with a 0.75 px filter and denoising disabled.</p>",
        "<h2>Reference sheets</h2><div class=row>"
        + image(photos / "candidates/roll-01.png", "First generation 01")
        + image(photos / "candidates/roll-02.png", "First generation 02 • selected")
        + "</div>",
        image(
            photos / "epipolar-ruler.png", "Six slices • uniform scale and translation"
        )
        + link(photos / "epipolar-audit.json", "Landmark observations and residuals"),
        "<h2>Locked-camera overlays</h2><p>Visible photographic contours are red, rendered contours cyan and coincident pixels white. Scalp hair appears only in the reference. The rear camera inherits the front scale and uses the ears for registration.</p>",
        image(dest / "dual-contour.png", "Dual contours")
        + image(dest / "ghost-50.png", "50/50 translucent ghost")
        + image(dest / "ghost-macros.png", "Ghost at the reference pixel scale"),
        "<h2>Facial hair occupancy</h2><p>Green marks overlap, red missing photographed hair and magenta extra strands. The comparison uses a separate Cycles strand matte with the head occluding back-facing fibers. The clean photograph already contains brows and lashes, so the measured reference represents the additional visible pigment. Exposed cheek, forehead and neck skin can register extra fibers.</p>",
        image(dest / "occupancy.png", "Measured occupancy • six views"),
        "<table><tr><th>View</th><th>Matched px</th><th>Missing px</th><th>Extra px</th></tr>"
        + "".join(
            f"<tr><td>{v}</td><td>{m['match']}</td><td>{m['missing']}</td><td>{m['extra']}</td></tr>"
            for v, m in report.items()
        )
        + "</table>",
        "<h2>Native portraits and crops</h2>",
    ]
    for v in VIEWS:
        content.append(
            f"<h3>{v}</h3><div class=row>"
            + image(photos / (v + ".png"), "Reference")
            + image(
                root / "renders" / (v + ".png"), "Raw Cycles • click for native pixels"
            )
            + "</div>"
        )
        for region in prior[v].get("boxes", {}):
            content.append(
                link(
                    dest / f"{v}-{region}-render-native.png",
                    region + " • native Cycles pixels",
                )
                + " &nbsp; "
                + link(
                    dest / f"{v}-{region}-ghost.png",
                    region + " • native photographic ghost",
                )
                + "<br>"
            )
    content.append(
        "<h2>Skin control and receipts</h2><div class=row>"
        + image(root / "skin-only/front.png", "Skin and eyes • front")
        + image(root / "skin-only/left.png", "Skin and eyes • left")
        + "</div>"
    )
    for path, label in [
        (dest / "diff-4x.png", "4× absolute RGB difference"),
        (root / "lookdev/skin-transfer.json", "4K UV transfer"),
        (root / "gate-verification.json", "Skin, eye, groom and head checks"),
        (root / "intrinsics/inference.json", "Marigold source and revision"),
        (root / "facial-hair/groom.glb", "Universal groom GLB"),
        (root / "facial-hair/groom.json", "Groom manifest"),
        (root / "facial-hair/verification.json", "Posed shaft and root verification"),
        (root / "cycles.json", "Cycles settings"),
        (root / "occupancy-measurements.json", "Facial occupancy counts"),
    ]:
        content.append("<p>" + link(path, label) + "</p>")
    for path in sorted((root / "facial-hair/rtxcr").glob("*.gltf")):
        content.append(link(path, path.stem + " RTXCR") + " &nbsp; ")
    findings = root / "visual-inspection.json"
    if findings.is_file():
        notes = packs.read(findings)
        content.insert(
            4, "<h2>1:1 inspection</h2><p>" + html.escape(notes["findings"]) + "</p>"
        )
    (root / "review.html").write_text("\n".join(content), encoding="utf-8")
    verify_gate(root)
