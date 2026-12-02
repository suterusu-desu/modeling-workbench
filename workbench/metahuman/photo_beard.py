"""Measure visible beard pigment and strand axes from paired bare and bearded portraits."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..hair_author.fields import gabor_field
from ..tripo_workflow import packs
from .portrait_materials import register_pair

VIEWS = ("front", "left", "right", "front-left", "front-right")


def length_mm(density):
    """Length in mm, continuous from individual short hairs into dense beard."""
    t = np.clip(density, 0, 1)
    return np.where(t > 0, 1.5 + 6 * t, 0.0)


def fields(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    clear = Path(cfg["clean_pack"])
    hair = Path(cfg["pack"]) / "normalized"
    signed = packs.read(clear / cfg["clean_release"])["upload_sha256"]
    domain = packs.read(root / "facial-photo-domain.json")
    out = root / "fields"
    out.mkdir(exist_ok=True)
    report = {}
    for view in VIEWS:
        clean = clear / "candidate" / (view + ".png")
        if packs.sha(clean) != signed[view]:
            raise ValueError(f"Changed clean photo {view}")
        original = clear / "proof" / view / "source.png"
        other = hair / (view + ".png")
        read = lambda p: np.asarray(Image.open(p).convert("RGB"))
        b = read(clean)
        h = read(other)
        if packs.sha(original) == packs.sha(other):
            if b.shape != h.shape:
                raise ValueError("Different photo grids")
            mat = np.eye(2, 3)
            rec = dict(identical_source_pixels=True)
        else:
            mat, rec = register_pair(h, read(original))
            h = cv2.warpAffine(h, mat, b.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
        lab = lambda i: cv2.cvtColor(i.astype("f4") / 255, cv2.COLOR_RGB2LAB)
        bare_lab, hair_lab = lab(b), lab(h)
        delta = bare_lab - hair_lab
        dark = np.maximum(delta[:, :, 0] - 2.0, 0.0)
        chroma = np.linalg.norm(delta[:, :, 1:], axis=2)
        support = np.clip(
            (dark + 0.10 * np.minimum(dark, chroma))
            / np.maximum(15.0, bare_lab[:, :, 0] - 5.0),
            0,
            1,
        )
        occ_path = root / "scalp-lock-occlusions.json"
        if occ_path.exists():
            # Dense scalp locks veil the follicle roots. Accept individual shaft
            # evidence where local skin is visible between hairs in those patches.
            veil = np.zeros(b.shape[:2], "u1")
            for poly in packs.read(occ_path)[view]:
                cv2.fillPoly(veil, [np.array(poly, "i4")], 1)
            veil = cv2.GaussianBlur(veil.astype("f4"), (0, 0), 10)
            light = hair_lab[:, :, 0]
            nearby = cv2.morphologyEx(
                light,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
            )
            ridges = np.clip((nearby - light) / 15.0, 0, 1)
            skin_fraction = cv2.GaussianBlur(1.0 - support, (0, 0), 6)
            support *= 1.0 - veil + veil * ridges * np.clip(skin_fraction / 0.65, 0, 1)
        # This broad availability mask excludes overlying scalp locks, garments,
        # ears and the image backdrop. Pigment inside it is entirely photographic.
        valid = np.zeros(b.shape[:2], "u1")
        for poly in domain[view]:
            cv2.fillPoly(valid, [np.array(poly, "i4")], 1)
        # The manual domain ends at foreground scalp locks and the backdrop.
        # Feather uncertain source pixels at that boundary without adding pigment.
        clearance = cv2.distanceTransform(valid, cv2.DIST_L2, 5)
        support *= np.clip(clearance / 12.0, 0.0, 1.0)
        if not np.any(support > 0.04):
            raise ValueError(f"No measured beard in {view}")
        angle, conf = gabor_field(h, support > 0.04, 0.65 * b.shape[1])
        np.savez_compressed(
            out / (view + ".npz"),
            support=support,
            angle=angle,
            confidence=conf,
            valid=valid,
        )
        Image.fromarray(np.rint(255 * support).astype("u1")).save(
            out / (view + "-delta.png")
        )
        report[view] = dict(
            **rec,
            affine=mat.tolist(),
            clean_sha256=signed[view],
            haired_sha256=packs.sha(other),
        )
    packs.write(out / "registration.json", report)


def bake(root, surface, size=1536, *, destination=None, registration=None):
    from ..hair_author.density import atlas
    from ..hair_author.projection import Mesh
    from .portrait_follicles import support

    with np.load(surface) as geo:
        mesh = Mesh(geo["xyz"], geo["triangles"])
        good, _, points, n, _ = atlas(mesh, geo["uv"], size)
    values, flow = support(
        root, points, n, mesh, views=VIEWS, registration=registration
    )
    dst = Path(destination) if destination is not None else Path(root) / "facial-hair"
    dst.mkdir(exist_ok=True)
    density = np.zeros((size, size), "f4")
    density.ravel()[np.flatnonzero(good)] = values
    for name, data, maximum in (
        ("density", density, 1.0),
        ("length", length_mm(density), 7.5),
    ):
        Image.fromarray(np.rint(data * 65535 / maximum).astype("uint16")).save(
            dst / ("beard_" + name + ".png")
        )
    packs.write(
        dst / "photo-uv.json",
        dict(
            surface=str(surface),
            surface_sha256=packs.sha(Path(surface)),
            views=list(VIEWS),
            size=size,
            length_encoding_mm_at_white=7.5,
            density_encoding_at_white=1.0,
            cameras_sha256=packs.sha(Path(root) / "studio-cameras.json"),
            positive_texels=int((density > 0).sum()),
        ),
    )
    return density
