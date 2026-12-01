"""Project measured photo pigment, intrinsic roughness and millimetre-scale crease relief."""

from pathlib import Path
import shutil
import cv2
import numpy as np
from PIL import Image
from ..hair_author.projection import Mesh, project
from ..skin_transfer import cast
from ..strand_binding import unit
from ..tripo_workflow import packs
from .portrait_materials import VIEWS
from .identity_review import limbus_circle, stroma


def stromas(floor, camera, image):
    pixels = np.asarray(Image.open(image).convert("RGB"))
    with np.load(floor / "scan-landmarks.npz") as marks:
        result = {}
        for side, role in [("l", "eyeLeft"), ("r", "eyeRight")]:
            ring = project(camera, marks["crv_iris_" + side])
            circle = limbus_circle(pixels, [*ring.mean(0), np.ptp(ring[:, 0]) / 2])
            result[role] = stroma(pixels, circle)
    return result


def calibrate(root, frame, prior):
    from .scan_photos import iris

    cfg = packs.read(root / "case.json")
    floor = Path(cfg["floor"])
    cams = packs.read(root / "studio-cameras.json")
    dcc = next((floor / "ue-dcc-export").glob("*/head.dna")).parent
    measured = stromas(floor, cams["front"], frame)
    target = stromas(floor, cams["front"], root / "fields/front-clean.png")
    iris(
        floor,
        cfg["project"],
        dcc,
        observed=measured,
        prior=prior,
        target=target,
        appearance=root / "lookdev",
    )


def project_skin(root):
    from .skin_detail import prepare

    root = Path(root)
    cfg = packs.read(root / "case.json")
    floor = Path(cfg["floor"])
    dst = root / "lookdev"
    dst.mkdir(exist_ok=True)
    original = floor / "lookdev"
    prev = Path(cfg["previous"])
    cams = packs.read(root / "studio-cameras.json")
    for p in original.glob("*.png"):
        if not (dst / p.name).exists():
            shutil.copyfile(p, dst / p.name)
    prepare(
        next((floor / "ue-dcc-export").rglob("Head_Normal.png")), dst, full_native=True
    )
    if not (dst / "iris.json").is_file():
        calibrate(
            root, prev / "artist/studio/front.png", packs.read(original / "iris.json")
        )
    s = np.load(original / "surface.npz")
    mesh = Mesh(s["xyz"], s["triangles"])
    uv = s["uv"].reshape(-1, 2)
    plane = Mesh(np.c_[uv, np.zeros(len(uv))], np.arange(len(uv)).reshape(-1, 3))
    repaired = prev / "facial-hair/forehead-albedo.png"
    base = np.asarray(
        Image.open(
            repaired if repaired.is_file() else original / "skin-albedo.png"
        ).convert("RGBA")
    ).copy()
    height, width = base.shape[:2]
    rough = np.array(Image.open(original / "roughness.png").convert("L"))
    rough = cv2.resize(rough, (width, height))
    meso = np.zeros((height, width), "f4")
    fields = []
    registration = packs.read(root / "fields/registration.json")
    inference = packs.read(root / "intrinsics/inference.json")["views"]
    for view in VIEWS:
        cam = cams[view]
        raw = np.asarray(
            Image.open(root / "fields" / (view + "-clean.png")).convert("RGB"), "f4"
        )
        iid = np.asarray(
            Image.open(root / "intrinsics" / view / "albedo.png").convert("RGB"), "f4"
        )
        r = np.asarray(
            Image.open(root / "intrinsics" / view / "roughness.png").convert("L"), "f4"
        )
        source = Path(cfg["clean_pack"]) / "candidate" / (view + ".png")
        if inference[view]["source_sha256"] != packs.sha(source):
            raise ValueError("Stale intrinsic predictions for " + view)
        align = np.asarray(registration[view]["affine"])
        iid = cv2.warpAffine(
            iid, align, tuple(cam["size"]), borderMode=cv2.BORDER_REPLICATE
        )
        r = cv2.warpAffine(
            r, align, tuple(cam["size"]), borderMode=cv2.BORDER_REPLICATE
        )
        L = lambda a: cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
        blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
        pitch = cam["pixel_scale_per_m"] * 0.001
        # The low-frequency intrinsic supplies local pigment variation. Preserve observed photo grain
        # above its 768-pixel inference bandwidth, excluding directional shading from the middle band.
        pigment = (iid - blur(iid, 4 * pitch)) * 0.55 + (
            raw - blur(raw, 0.85 * pitch)
        ) * 1.22
        shading = np.log(np.maximum(12, L(raw))) - np.log(np.maximum(12, L(iid)))
        crease = (blur(shading, 0.45 * pitch) - blur(shading, 2.8 * pitch)).clip(
            -0.19, 0.19
        )
        ids, depth = mesh.raster(cam, (0, 0, *cam["size"]))
        # Erode occluding edges to prevent embossing silhouettes or projecting background.
        valid = (
            (ids >= 0)
            & (raw.max(2) - raw.min(2) > 8)
            & (raw[:, :, 0] > raw[:, :, 2])
            & (raw[:, :, 0] > 48)
        )
        feather = np.clip(
            cv2.distanceTransform(valid.astype("u1"), cv2.DIST_L2, 3) / 6, 0, 1
        )
        fields.append((cam, depth, feather, pigment, r, crease, blur(iid, 4 * pitch)))
    covered = 0
    for y in range(0, height, 24):
        yy, xx = np.mgrid[y : min(y + 24, height), :width]
        orig = np.c_[
            (xx.ravel() + 0.5) / width,
            1 - (yy.ravel() + 0.5) / height,
            np.ones(xx.size),
        ]
        ids, b, _ = cast(plane.scene, orig, np.broadcast_to([0, 0, -1], orig.shape))
        hit = ids >= 0
        if not hit.any():
            continue
        t = mesh.tri[ids[hit]]
        inter = lambda a: np.einsum("ij,ijk->ik", b[hit], a[t])
        pos = inter(mesh.xyz)
        norm = unit(inter(s["normals"]))
        total = np.zeros((len(pos), 8))
        weight = np.zeros(len(pos))
        for cam, depth, feather, pig, r, crease, delit in fields:
            axis = np.asarray(cam["toward_camera"])
            uv = project(cam, pos).round().astype(int)
            ok = ((uv >= 0) & (uv < cam["size"])).all(1)
            x, z = uv.clip(0, np.array(cam["size"]) - 1).T
            w = (
                np.maximum(0, norm @ axis) ** 4
                * ok
                * (np.abs(depth[z, x] - pos @ axis) < 0.002)
                * feather[z, x]
            )
            total += np.c_[pig[z, x], r[z, x], crease[z, x], delit[z, x]] * w[:, None]
            weight += w
        a = np.clip(weight / 0.38, 0, 1)
        total /= np.maximum(weight[:, None], 1e-8)
        my, mx = yy.ravel()[hit], xx.ravel()[hit]
        a *= base[my, mx, 3] / 255
        pigment = base[my, mx, :3]
        delta = 0.30 * np.clip(total[:, 5:] - pigment, -34, 34) + total[:, :3]
        luma = pigment @ np.array([0.2126, 0.7152, 0.0722])
        delta += 0.19 * (luma[:, None] - pigment)
        base[my, mx, :3] = np.rint((pigment + a[:, None] * delta).clip(0, 255))
        rough[my, mx] = np.rint((1 - a) * rough[my, mx] + a * total[:, 3].clip(65, 215))
        meso[my, mx] = total[:, 4] * a
        covered += np.count_nonzero(a > 0.1)
    Image.fromarray(base).save(dst / "skin-albedo.png")
    Image.fromarray(rough).save(dst / "photo-roughness.png")
    native = (
        np.array(Image.open(dst / "native-pores.png").convert("RGB"), "f4") / 127.5 - 1
    )
    mid = cv2.resize(meso, native.shape[1::-1], interpolation=cv2.INTER_AREA)
    dy, dx = np.gradient(mid)
    native[..., 0] -= dx * 1.8
    native[..., 1] += dy * 1.8
    Image.fromarray(np.rint((unit(native) + 1) * 127.5).clip(0, 255).astype("u1")).save(
        dst / "native-pores.png"
    )
    packs.write(
        dst / "transfer.json",
        dict(
            covered_texels=int(covered),
            views=list(VIEWS),
            native_normal="full tangent normal",
            meso_band_mm=[1, 4],
            intrinsic_roughness_mix=0.32,
            photographic_high_band_gain=1.22,
        ),
    )
