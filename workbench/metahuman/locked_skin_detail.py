"""Transfer measured photographic skin detail in the locked scan cameras at native sampling."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from ..likeness_audit.features import Landmarks, rgb
from ..skin_transfer import cast
from ..tripo_workflow import packs
from ..tripo_workflow.landmarks import matte
from .clean_plates import CHAINS
from .groom import smooth
from .local_parity import scene
from .scan_domains import ear_samples
from .static_head_audit import context


def pigment_band(image):
    """Relative pigment contrast up to a few photographic pixels, without the lighting field."""
    light = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("f4")
    log = np.log(np.maximum(15, light))
    return log - cv2.GaussianBlur(log, (0, 0), 3)


def capture(view, cam, reference, control, curves, xyz, tree):
    a, b = rgb(reference), rgb(control)
    m = matte(a)[1].astype("u1")
    for label, points in curves.items():
        if label == "nasal-bridge":
            continue
        cv2.polylines(m, [np.rint(points).astype("i4")], False, 0, 10)
    # Suppress optical edges and the uncertain few pixels at a photographic silhouette.
    m = np.minimum(1, cv2.distanceTransform(m, cv2.DIST_L2, 5) / 9)
    mask = np.asarray(Image.open(control).getchannel("A"), float) / 255
    m *= np.minimum(
        1, cv2.distanceTransform((mask > 0.98).astype("u1"), cv2.DIST_L2, 5) / 8
    )
    if view in ("left", "right"):
        for x, y in [curves["upper-lid"][0], curves["mouth-seam"][0]]:
            cv2.circle(m, (round(x), round(y)), 6, 0, -1)
    mat = np.asarray(cam["projection"], "f4")
    axis = np.asarray(cam["toward_camera"], "f4")
    y, x = np.indices(m.shape, dtype="f4")
    plane = (np.c_[x.ravel(), y.ravel()] - mat[:, 3]) @ np.linalg.pinv(mat[:, :3]).T
    far = float((xyz @ axis).max() + 0.1)
    rays = plane + (far - plane @ axis)[:, None] * axis
    ids, _, d = cast(tree, rays, np.broadcast_to(-axis, rays.shape))
    z = np.where(ids >= 0, far - d, -100).reshape(m.shape)
    band = np.clip(pigment_band(a) - pigment_band(b), -0.21, 0.21)
    return mat, axis, m, band, z


def transfer(root):
    import shutil

    root = Path(root)
    source = Path(packs.read(root / "pass.json")["locked_audit"])
    photos, _ = context(source)
    cameras = packs.read(source / "studio-cameras.json")
    manual = packs.read(source / "profile-traces.json")
    look = root / "lookdev"
    with np.load(look / "surface.npz") as s:
        xyz, tri, uv, normals = (s[k] for k in ("xyz", "triangles", "uv", "normals"))
    height = packs.read(root / "input/export.json")["height_m"]
    with np.load(root / "scan-landmarks.npz") as marks:
        ear_distance = cKDTree(ear_samples(marks)).query(xyz)[0]
    skin_detail = smooth((ear_distance / height - 0.1) / 0.045)
    skin, _skin_mesh = scene(xyz, tri)
    captures = []
    net = Landmarks()
    try:
        for v in ("front", "left", "right", "back"):
            im = photos / (v + ".png")
            if v == "front":
                pts = net(rgb(im))
                curves = {k: pts[indices] for k, indices in CHAINS.items()}
            else:
                curves = manual[v]["photo"]["curves"] if v in manual else {}
            captures.append(
                capture(
                    v,
                    cameras[v],
                    im,
                    root / "transfer-control" / (v + ".png"),
                    curves,
                    xyz,
                    skin,
                )
            )
    finally:
        net.close()
    st = uv.reshape(-1, 2)
    atlas, _uv_mesh = scene(
        np.c_[st, np.zeros(len(st))], np.arange(len(st)).reshape(-1, 3)
    )
    path = look / "skin-albedo.png"
    base = look / "skin-albedo-before-detail.png"
    if not base.exists():
        shutil.copyfile(path, base)
    image = np.array(Image.open(base).convert("RGBA"))
    size = len(image)
    samples = 0
    for row in range(0, size, 32):
        yy, xx = np.mgrid[row : min(size, row + 32), :size]
        origin = np.c_[
            (xx.ravel() + 0.5) / size, 1 - (yy.ravel() + 0.5) / size, np.ones(xx.size)
        ]
        ids, bc, _ = cast(atlas, origin, np.broadcast_to([0, 0, -1], origin.shape))
        ok = ids >= 0
        if not ok.any():
            continue
        vertices = tri[ids[ok]]
        p = np.einsum("ij,ijk->ik", bc[ok], xyz[vertices])
        n = np.einsum("ij,ijk->ik", bc[ok], normals[vertices])
        total = np.zeros(len(p))
        weight = np.zeros(len(p))
        for mat, axis, mask, band, z in captures:
            xy = p @ mat[:, :3].T + mat[:, 3]
            x, y = np.rint(xy).astype(int).T
            inside = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
            x = x.clip(0, mask.shape[1] - 1)
            y = y.clip(0, mask.shape[0] - 1)
            w = inside * mask[y, x] * np.maximum(0, n @ axis) ** 5
            w *= np.clip(1 - np.abs(p @ axis - z[y, x]) / 0.003, 0, 1)
            # Bilinear detail sampling retains the original photographic sampling grid.
            ix = np.floor(xy).astype(int)
            f = xy - ix
            signal = np.zeros(len(p))
            for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
                signal += (
                    (f[:, 0] if i else 1 - f[:, 0])
                    * (f[:, 1] if j else 1 - f[:, 1])
                    * band[
                        (ix[:, 1] + j).clip(0, band.shape[0] - 1),
                        (ix[:, 0] + i).clip(0, band.shape[1] - 1),
                    ]
                )
            total += w * signal
            weight += w
        y, x = yy.ravel()[ok], xx.ravel()[ok]
        permitted = np.einsum("ij,ij->i", bc[ok], skin_detail[vertices])
        gain = np.exp(permitted * total / np.maximum(weight, 0.16))
        image[y, x, :3] = (
            np.rint(image[y, x, :3] * gain[:, None]).clip(0, 255).astype("u1")
        )
        samples += int(np.count_nonzero((weight > 0.16) & (permitted > 0.5)))
    Image.fromarray(image).save(path)
    packs.write(
        look / "locked-detail.json",
        {
            "views": ["front", "left", "right", "back"],
            "source_camera_sha256": packs.sha(source / "studio-cameras.json"),
            "supported_texels": samples,
            "original_albedo_sha256": packs.sha(base),
            "output_sha256": packs.sha(path),
        },
    )
