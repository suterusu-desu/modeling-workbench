"""Place the reflected studio window using photographed highlights and native corneal normals."""

from pathlib import Path

import cv2
import numpy as np

from ..hair_author.projection import Mesh
from ..likeness_audit.audit import read, save
from ..likeness_audit.features import rgb
from ..likeness_audit.surface import bindings
from ..strand_binding import unit


def calibrate(root, case, marks_path):
    root = Path(root)
    pose = np.load(root / "poses/neutral.npz")
    topology = np.load(root / "pose-topology.npz")
    cam = read(Path(case["baseline_hair"]) / "portrait-cameras.json")["face"]
    marks = np.load(marks_path)
    observed = marks["original_native"]
    rendered = marks["front_render"]
    im = cv2.cvtColor(rgb(case["original"]), cv2.COLOR_RGB2GRAY).astype("f4")
    mesh = Mesh(pose["eyeshell"], topology["eyeshell"])
    tri = mesh.xyz[mesh.tri]
    area = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = np.zeros_like(mesh.xyz)
    for i in mesh.tri.T:
        np.add.at(n, i, area)
    n = unit(n)
    outgoing = np.array(cam["toward_camera"])
    angles = []
    values = []
    for center in (468, 473):

        def radius(m):
            return np.median(
                np.linalg.norm(m[center + 1 : center + 5] - m[center], axis=1)
            )

        x, y = observed[center]
        r = radius(observed)
        yy, xx = np.mgrid[int(y - r) : int(y + r + 1), int(x - r) : int(x + r + 1)]
        dx, dy = (xx - x) / r, (yy - y) / r
        q = im[yy, xx]
        keep = (np.hypot(dx, dy) < 0.71) & (dy < -0.1) & (dy > -0.65)
        # Bright local details in the upper stroma, excluding the sclera and lid.
        high = q - cv2.GaussianBlur(q, (0, 0), 2.3)
        keep &= (q >= np.percentile(q[keep], 82)) & (high > 4)
        if keep.sum() < 3:
            raise ValueError("Cannot locate a photographic window reflection")
        screen = rendered[center] + radius(rendered) * np.c_[dx[keep], dy[keep]]
        ids, b = bindings(mesh, cam, screen)
        nn = unit(np.einsum("ij,ijk->ik", b, n[mesh.tri[ids]]))
        reflected = unit(2 * (nn @ outgoing)[:, None] * nn - outgoing)
        angles.append(reflected)
        values.append(float(np.median(q[keep])))
    rays = np.vstack(angles)
    direction = unit(np.median(rays, axis=0))
    right = unit(np.cross([0, 0, 1], direction))
    up = unit(np.cross(direction, right))
    local = rays @ np.stack((right, up, direction)).T
    uv = local[:, :2] / np.maximum(local[:, 2:], 0.1)
    size = np.clip(
        np.percentile(uv, 93, axis=0) - np.percentile(uv, 7, axis=0), 0.1, 1.15
    )
    # Convert measured display luminance to incident radiance through water Fresnel.
    luminance = ((np.mean(values) / 255 + 0.055) / 1.055) ** 2.4
    fresnel = ((1.336 - 1) / (1.336 + 1)) ** 2
    result = dict(
        direction=direction.tolist(),
        angular_span=size.tolist(),
        source_luma=values,
        radiance=float(luminance / fresnel),
        samples=len(rays),
    )
    save(root / "lookdev/cornea-window.json", result)
    return result
