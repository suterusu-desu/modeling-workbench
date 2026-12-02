"""Transfer intrinsic pigment and measured pore contrast from exposed photographic skin."""

from pathlib import Path
import shutil
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from ..hair_author.projection import Mesh, project
from ..likeness_audit.features import Landmarks, rgb
from ..skin_transfer import cast
from ..strand_binding import unit
from ..tripo_workflow import packs
from .paired_follicles import correspondence


def sample(field, xy):
    coords = [xy[:, 1], xy[:, 0]]
    if field.ndim == 2:
        return map_coordinates(field, coords, order=1, mode="nearest")
    return np.stack(
        [sample(channel, xy) for channel in field.transpose(2, 0, 1)], axis=1
    )


def prepare(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    head, original = Path(cfg["head"]), Path(cfg["original"])
    prior, dst = head / "lookdev", root / "lookdev"
    annotation = packs.read(root / "skin-observations.json")
    inference = packs.read(root / "intrinsics/inference.json")["views"]["original"]
    fingerprint = packs.sha(original)
    if (
        fingerprint != annotation["source_sha256"]
        or fingerprint != inference["source_sha256"]
    ):
        raise ValueError(
            "Source skin domains and intrinsic maps must match the original photograph"
        )
    if packs.sha(head / "veteran_head.dna") != cfg["dna_sha256"]:
        raise ValueError("Head DNA changed")
    dst.mkdir(exist_ok=True)
    for src in prior.iterdir():
        if src.suffix in (".json", ".png"):
            shutil.copyfile(src, dst / src.name)
    for eye in ("eyeLeft.png", "eyeRight.png"):
        shutil.copyfile(Path(cfg["v5"]) / "lookdev" / eye, dst / eye)
    raw = rgb(original).astype("f4")
    native = root / "intrinsics/original"
    albedo = rgb(native / "albedo.png").astype("f4")
    roughness = np.asarray(Image.open(native / "roughness.png").convert("L"), "f4")
    clean = rgb(Path(cfg["clean"]) / "front.png")
    net = Landmarks()
    try:
        a, b = net(clean), net(raw.astype("u1"))
    finally:
        net.close()
    extra = np.array(annotation["extra_native_to_original"])
    a, b = np.vstack([a, extra[:, 0]]), np.vstack([b, extra[:, 1]])
    # Subpixel registration at native sensor density. The geometric camera stays locked.
    y, x = np.indices(clean.shape[:2])
    mapping = (
        correspondence(np.c_[x.ravel(), y.ravel()], a, b)
        .reshape(*x.shape, 2)
        .astype("f4")
    )
    mask = np.zeros(raw.shape[:2], "u1")
    cv2.fillPoly(mask, [np.array(poly, "i4") for poly in annotation["exposed_skin"]], 1)
    feather = np.clip(cv2.distanceTransform(mask, cv2.DIST_L2, 5) / 14, 0, 1)
    Image.fromarray(np.uint8(feather * 255)).save(native / "skin-support.png")
    blur = lambda im, sigma: cv2.GaussianBlur(im, (0, 0), sigma)
    detail = (raw - blur(raw, 1.65)) + 0.72 * (albedo - blur(albedo, 7))
    shade = cv2.cvtColor(raw - albedo, cv2.COLOR_RGB2GRAY)
    meso = np.clip((blur(shade, 0.7) - blur(shade, 3)) / 80, -0.20, 0.20)
    source = np.dstack((detail, blur(albedo, 6), roughness, meso, feather)).astype("f4")
    base = np.array(Image.open(prior / "skin-albedo.png").convert("RGBA"))
    height, width = base.shape[:2]
    rough = cv2.resize(
        np.asarray(Image.open(prior / "roughness.png").convert("L")), (width, height)
    )
    relief = np.zeros((height, width), "f4")
    coverage = np.zeros((height, width), "u1")
    cam = packs.read(Path(cfg["scan"]) / "studio-cameras.json")["front"]
    with (
        np.load(prior / "surface.npz") as surface,
        np.load(head / "poses/neutral.npz") as pose,
    ):
        mesh = Mesh(pose["head"], surface["triangles"])
        uv, normals = surface["uv"].reshape(-1, 2), surface["normals"]
    plane = Mesh(np.c_[uv, np.zeros(len(uv))], np.arange(len(uv)).reshape(-1, 3))
    _, depth = mesh.raster(cam, (0, 0, *cam["size"]))
    axis = np.array(cam["toward_camera"])
    for row in range(0, height, 32):
        yy, xx = np.mgrid[row : min(row + 32, height), :width]
        orig = np.c_[
            (xx.ravel() + 0.5) / width,
            1 - (yy.ravel() + 0.5) / height,
            np.ones(xx.size),
        ]
        ids, bary, _ = cast(plane.scene, orig, np.broadcast_to([0, 0, -1], orig.shape))
        hit = ids >= 0
        tri = mesh.tri[ids[hit]]
        interp = lambda arr: np.einsum("ij,ijk->ik", bary[hit], arr[tri])
        pos, norm = interp(mesh.xyz), unit(interp(normals))
        pixel = project(cam, pos)
        ix, iy = np.rint(pixel).astype(int).clip(0, np.array(cam["size"]) - 1).T
        valid = ((pixel >= 0) & (pixel < cam["size"])).all(1)
        valid &= (abs(depth[iy, ix] - pos @ axis) < 0.002) & (norm @ axis > 0.07)
        if not valid.any():
            continue
        orig_xy = sample(mapping, pixel[valid])
        values = sample(source, orig_xy)
        sy, sx = yy.ravel()[hit][valid], xx.ravel()[hit][valid]
        weight = (
            values[:, -1]
            * np.minimum(1, (norm[valid] @ axis) / 0.50)
            * (base[sy, sx, 3] / 255)
        )
        old = base[sy, sx, :3].astype("f4")
        delta = values[:, :3] + 0.16 * np.clip(values[:, 3:6] - old, -35, 35)
        base[sy, sx, :3] = np.rint(np.clip(old + weight[:, None] * delta, 0, 255))
        rough[sy, sx] = np.rint(
            rough[sy, sx]
            + 0.32 * weight * (np.clip(values[:, 6], 100, 200) - rough[sy, sx])
        )
        relief[sy, sx] = weight * values[:, 7]
        coverage[sy, sx] = np.rint(weight * 255)
    Image.fromarray(base).save(dst / "skin-albedo.png")
    Image.fromarray(rough).save(dst / "roughness.png")
    Image.fromarray(coverage).save(dst / "photographic-coverage.png")
    original_normal = np.array(Image.open(prior / "native-pores.png").convert("RGB"))
    normals = original_normal.astype("f4") / 127.5 - 1
    dy, dx = np.gradient(
        cv2.resize(relief, normals.shape[1::-1], interpolation=cv2.INTER_AREA)
    )
    normals[:, :, 0] -= 2 * dx
    normals[:, :, 1] += 2 * dy
    changed = (dx != 0) | (dy != 0)
    original_normal[changed] = np.uint8(
        np.rint((unit(normals[changed]) + 1) * 127.5).clip(0, 255)
    )
    Image.fromarray(original_normal).save(dst / "native-pores.png")
    packs.write(
        dst / "skin-transfer.json",
        dict(
            original_sha256=fingerprint,
            source_size=list(raw.shape[:2]),
            uv_size=[width, height],
            supported_texels=int(np.count_nonzero(coverage)),
            donor_regions="observed hair-free skin",
            eyes={e: packs.sha(dst / (e + ".png")) for e in ("eyeLeft", "eyeRight")},
            dna_sha256=cfg["dna_sha256"],
        ),
    )
