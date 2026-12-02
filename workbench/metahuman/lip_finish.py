"""Recover photographed lip chroma and damp lower-lip finish inside the native dry margin."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..hair_author.projection import Mesh, project
from ..skin_transfer import cast
from ..tripo_workflow import packs
from .finalist_bristles import band, contour_height


def prepare(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    floor, previous = Path(cfg["floor"]), Path(cfg["previous"])
    dst = root / "lookdev"
    cam = packs.read(root / "studio-cameras.json")["front"]
    with np.load(floor / "lookdev/surface.npz") as data:
        xyz, tri, uv = data["xyz"], data["triangles"], data["uv"]
    with np.load(floor / "scan-landmarks.npz") as marks:
        up, low, seam = [
            np.vstack([marks[f"crv_lip_{part}_{side}"] for side in "lr"])
            for part in ("upper_outer", "lower_outer", "lower_inner")
        ]
    center = np.median(seam, axis=0)

    def masks(points):
        x, y, z = points.T
        high, down, seal = [contour_height(curve, y) for curve in (up, low, seam)]
        support = band((x - center[0] + 0.010) / 0.005) * band(
            (0.5 * np.ptp(seam[:, 1]) - abs(y - center[1])) / 0.002
        )
        mouth = support * band((high - z) / 0.0013) * band((z - down) / 0.0013)
        return (
            mouth,
            mouth * band((seal - z) / 0.0015),
            mouth * np.exp(-(((seal - z) / 0.00052) ** 2)),
        )

    mouth, damp, inner = masks(xyz)
    np.savez(dst / "lip-finish.npz", damp=damp.astype("f4"), sulcus=inner.astype("f4"))
    # Calibrate the change in photographed / rendered chroma on exposed lower lip.
    # Use log channel ratios so incident illumination and lip luminance remain independent.
    mask = np.zeros(tuple(reversed(cam["size"])), "u1")
    px = project(
        cam, np.vstack([low[np.argsort(low[:, 1])], seam[np.argsort(-seam[:, 1])]])
    )
    cv2.fillPoly(mask, [px.round().astype("i4")], 1)
    sel = cv2.erode(mask, np.ones((7, 7), "u1")).astype(bool)

    def chroma(path):
        rgb = np.asarray(Image.open(path).convert("RGB"), float)[sel]
        log = np.log(np.maximum(12, rgb))
        return np.median(log - log.mean(1, keepdims=True), axis=0)

    difference = chroma(Path(cfg["pack"]) / "normalized/front.png") - chroma(
        previous / "ridge/studio/front.png"
    )
    gain = np.exp(np.clip(difference, -0.19, 0.19))
    alb = np.array(Image.open(previous / "lookdev/skin-albedo.png"))
    norm = np.array(Image.open(previous / "lookdev/native-pores.png").convert("RGB"))
    ids = np.flatnonzero(mouth[tri].max(1) > 0)
    st = uv[ids].reshape(-1, 2)
    plane = Mesh(np.c_[st, np.zeros(len(st))], np.arange(len(st)).reshape(-1, 3))
    counts = {}
    for channel, image in (("albedo", alb), ("normal", norm)):
        height, width = image.shape[:2]
        sheet = st * [width, -height] + [0, height]
        xmin, ymin = np.maximum(0, np.floor(sheet.min(0) - 1).astype(int))
        xmax, ymax = np.minimum([width, height], np.ceil(sheet.max(0) + 1).astype(int))
        affected = 0
        for row in range(ymin, ymax, 48):
            yy, xx = np.mgrid[row : min(ymax, row + 48), xmin:xmax]
            rays = np.c_[
                (xx.ravel() + 0.5) / width,
                1 - (yy.ravel() + 0.5) / height,
                np.ones(xx.size),
            ]
            face, bary, _ = cast(
                plane.scene, rays, np.broadcast_to([0, 0, -1], rays.shape)
            )
            hit = face >= 0
            if not hit.any():
                continue
            points = np.einsum("ij,ijk->ik", bary[hit], xyz[tri[ids[face[hit]]]])
            weight, _, _ = masks(points)
            y, x = yy.ravel()[hit], xx.ravel()[hit]
            live = weight > 0
            y, x, weight = y[live], x[live], weight[live, None]
            if channel == "albedo":
                c = image[y, x, :3].astype(float)
                value = c * (1 + weight * (gain - 1))
            else:
                n = image[y, x, :3].astype(float) / 127.5 - 1
                n[:, 0:1] *= 1 + 0.5 * weight
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-7)
                value = 127.5 * (1 + n)
            image[y, x, :3] = np.rint(value).clip(0, 255).astype("u1")
            affected += len(y)
        counts[channel] = affected
    Image.fromarray(alb).save(dst / "skin-albedo.png")
    Image.fromarray(norm).save(dst / "native-pores.png")
    packs.write(
        dst / "lip-material.json",
        dict(
            covered_texels=counts,
            photo_control_chroma_gain=gain.tolist(),
            lower_lip_roughness=0.32,
            lower_lip_coat=0.18,
            horizontal_normal_slope_multiplier=1.5,
        ),
    )


def render_gate(root):
    from PIL import ImageChops
    from ..trials import run_native
    from ..tripo_workflow import bakeoff

    root = Path(root)
    dest = root / "lower-face-gate"
    cfg = packs.read(root / "case.json")
    head = Path(cfg["floor"])
    profile = packs.read(head / "pass.json").get("inner_lip_profile")
    views = ["front", "right"] if profile else ["front"]
    run_native(
        None,
        "from workbench.hair_author.finalist_studio import render; "
        f"render(sys.argv[-1],{views!r},stage='bare',destination='lower-face-gate')",
        [root],
        threads=8,
        timeout=220,
    )
    pack = Path(cfg["pack"])
    if profile:
        from .native_frame import profile_gaps

        box = np.asarray(profile["box"])
        rendered = dest / "studio/right.png"
        with Image.open(rendered) as native:
            alpha = np.asarray(native.getchannel("A").crop(box))
        photo_box = tuple(box + [-56, -45, 56, 45])
        tiles = [bakeoff.plate(pack / "normalized/right.png")[0].crop(photo_box)]
        control = cfg.get("lip_profile_control")
        if control:
            tiles.append(bakeoff.plate(Path(control))[0].crop(photo_box))
        tiles.append(bakeoff.plate(rendered)[0].crop(photo_box))
        strip = Image.new("RGB", (sum(im.width for im in tiles), tiles[0].height))
        offset = 0
        for tile in tiles:
            strip.paste(tile, (offset, 0))
            offset += tile.width
        strip.save(dest / "right-profile-lip-seal.png")
        packs.write(
            dest / "right-profile-lip-seal.json",
            {
                "native_background_pixels_at_half_coverage": profile_gaps(alpha >= 128),
                "box": box.tolist(),
                "dna_sha256": packs.sha(head / "veteran_head.dna"),
            },
        )
    center = packs.read(pack / "normalization.json")["views"]["front"]["after"][
        "lip_seam"
    ]
    images = [
        bakeoff.plate(path)[0]
        for path in (pack / "normalized/front.png", dest / "studio/front.png")
    ]
    corner = (
        np.rint(np.array(center) - 256)
        .astype(int)
        .clip(0, np.array(images[0].size) - 512)
    )
    box = (*corner, *(corner + 512))
    photo, model = (im.crop(box) for im in images)
    for name, im in (
        ("photo", photo),
        ("v6", model),
        ("split", bakeoff.split(photo, model)),
        (
            "diff-4x",
            ImageChops.difference(photo, model).point(lambda x: min(255, 4 * x)),
        ),
    ):
        im.save(dest / ("lips-and-stubble-" + name + ".png"))
