"""Layer tapered, alpha-textured ribbons following the photographed flow on a carved cage."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from ..strand_binding import unit
from .cameras import load_photo
from .fields import gabor_field
from .projection import Mesh, project


def atlas(path, seed=17, size=2048, lanes=8):
    """Eight distinct clumps. Fibre spacing, length and pigment live in real RGBA texels."""
    rng = np.random.default_rng(seed)
    image = np.zeros((size, size, 4), "u1")
    lane_width = size // lanes
    for lane in range(lanes):
        layer = np.zeros((size, lane_width), "u1")
        color = np.full((size, lane_width, 3), [22, 17, 15], "u1")
        for x in np.linspace(5, lane_width - 6, 68):
            track = np.linspace(0, 1, 110)
            offset = (x / lane_width - 0.5) * 2
            length = rng.uniform(0.76, 1) - 0.12 * abs(offset)
            start = rng.uniform(0, 0.08)
            tip = rng.normal(0, 5)
            u = (
                x
                + np.sin(track * np.pi) * rng.normal(0, 7)
                + track * tip
                - offset * 24 * track**2
            )
            v = (start + (length - start) * track) * (size - 1)
            points = np.rint(np.c_[u, v]).astype("i4")
            value = int(rng.integers(170, 256))
            pigment = float(rng.uniform(0.7, 1.55))
            thirds = np.linspace(0, len(points) - 1, 4, dtype=int)
            for a, b, width in zip(thirds[:-1], thirds[1:], (2, 2, 1), strict=True):
                part = points[a : b + 1]
                cv2.polylines(layer, [part], False, value, width, cv2.LINE_AA)
                cv2.polylines(
                    color,
                    [part],
                    False,
                    tuple(int(pigment * k) for k in (33, 26, 23)),
                    width + 1,
                    cv2.LINE_AA,
                )
        image[:, lane * lane_width : (lane + 1) * lane_width, :3] = color
        image[:, lane * lane_width : (lane + 1) * lane_width, 3] = layer
    Image.fromarray(image).save(path)


def shell_field(root, cfg, xyz, tri, rng):
    corners = xyz[tri]
    area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    weight = np.linalg.norm(area, axis=1)
    ids = rng.choice(len(tri), size=110000, replace=True, p=weight / weight.sum())
    pts = np.einsum("ij,ijk->ik", rng.dirichlet([1, 1, 1], size=len(ids)), corners[ids])
    norms = unit(area[ids])
    shell = Mesh(xyz, tri)
    cams = json.loads((root / "cage/carved/cameras.json").read_text())
    tensor = np.zeros((len(pts), 3, 3), "f4")
    support = np.zeros(len(pts))
    for view in ("front", "left", "right", "back", "front-left", "front-right"):
        cam = cams[view]
        rgb = load_photo(Path(cfg["pack"]) / "normalized" / (view + ".png"))
        mask = (
            np.asarray(Image.open(root / "cage/carved/refs" / (view + "_mask.png")))
            > 128
        )
        theta, conf = gabor_field(rgb, mask, cam["head_window"]["width"])
        uv = (
            np.rint(project(cam, pts))
            .astype(int)
            .clip(0, np.array(mask.shape[::-1]) - 1)
        )
        x, y = uv.T
        _, depth = shell.raster(cam, (0, 0, *cam["size"]))
        view_dir = np.array(cam["toward_camera"])
        valid = (abs(pts @ view_dir - depth[y, x]) < 0.003) * mask[y, x]
        weight = valid * np.maximum(0, norms @ view_dir) ** 1.5
        support += weight
        # Lift the image tangent into the local shell tangent plane.
        q = theta[y, x]
        image_normal = np.c_[-np.sin(q), np.cos(q)]
        plane = image_normal @ np.asarray(cam["projection"])[:, :3]
        tangent = unit(np.cross(plane, norms))
        tensor += (
            (weight * conf[y, x])[:, None, None]
            * tangent[:, :, None]
            * tangent[:, None, :]
        )
    use = support > 0.14
    flow = np.linalg.eigh(tensor[use])[1][:, :, -1]
    points, normals = pts[use], norms[use]
    if len(points) < 5000:
        raise ValueError("Insufficient photographed shell support for cards")
    return points, normals, flow


def volume_carrier(xyz, tri, support, voxel=0.0026, inset=0.0022):
    """Reduce the measured shell to a smooth, inset carrier with a soft photographed edge."""
    cells = np.floor((xyz - xyz.min(axis=0)) / voxel).astype(np.int64)
    key = np.ravel_multi_index(cells.T, cells.max(axis=0) + 1)
    _, index, count = np.unique(key, return_inverse=True, return_counts=True)
    index = index.ravel()
    p = np.column_stack([np.bincount(index, weights=x) / count for x in xyz.T])
    f = index[tri]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, first = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    f = f[first]
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    i, j = np.concatenate([edges, edges[:, ::-1]]).T
    neighbors = np.bincount(i, minlength=len(p))
    for _ in range(3):
        average = np.column_stack(
            [np.bincount(i, weights=x[j], minlength=len(p)) for x in p.T]
        )
        moving = neighbors > 0
        p[moving] = 0.55 * p[moving] + 0.45 * average[moving] / neighbors[moving, None]
    # Visible photo-supported hair samples restrict the carrier to photographed locks.
    distances = cKDTree(support).query(p)[0]
    w = np.clip((0.006 - distances) / 0.003, 0, 1)
    f = f[(w[f] > 0.04).all(axis=1)]
    if not len(f):
        raise ValueError("No photo-supported carrier faces")
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges, usage = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    edge = edges[usage == 1]
    if edge.size:
        w *= np.clip(cKDTree(p[np.unique(edge)]).query(p)[0] / 0.0035, 0, 1)
    p -= inset * unit(p - np.median(support, axis=0))
    return p.astype("f4"), f.astype("i4"), w.astype("f4")


def scalp_underlay(root):
    """Feather the root underlay only where the visible native scalp projects into photographed hair."""
    from scipy.ndimage import distance_transform_edt

    from .scan_carve import raster_small

    root = Path(root)
    with np.load(root / "cage/carved/geometry.npz") as src:
        xyz, tri, shell = src["xyz"], src["triangles"], src["hair_xyz"][::4]
    mesh = Mesh(xyz, tri)
    normal = np.zeros_like(xyz)
    corners = xyz[tri]
    area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    for col in tri.T:
        np.add.at(normal, col, area)
    normal = unit(normal)
    distance = cKDTree(shell).query(xyz)[0]
    cameras = json.loads((root / "cage/carved/cameras.json").read_text())
    yes = np.zeros(len(xyz))
    no = yes.copy()
    for name, cam in cameras.items():
        mask = (
            np.asarray(
                Image.open(root / "cage/carved/refs" / (name + "_mask.png")).convert(
                    "L"
                )
            )
            > 127
        )
        xy = project(cam, xyz)
        x, y = np.rint(xy).astype(int).clip(0, np.array(mask.shape[::-1]) - 1).T
        _, depth = raster_small(mesh, cam, 0.5)
        u, v = np.rint(xy * 0.5).astype(int).clip(0, np.array(depth.shape[::-1]) - 1).T
        direction = np.array(cam["toward_camera"])
        visible = (abs(xyz @ direction - depth[v, u]) < 0.0025) * np.maximum(
            0, normal @ direction
        ) ** 2
        ramp = np.clip((distance_transform_edt(mask)[y, x] - 4) / 18, 0, 1)
        yes += visible * ramp
        no = np.maximum(no, visible * (1 - ramp))
    weight = (
        np.clip((yes - 0.10) / 0.45, 0, 1)
        * np.clip((0.35 - no) / 0.25, 0, 1)
        * np.clip((0.048 - distance) / 0.013, 0, 1)
    )
    # An isolated patch on a brow or face can share dark photo pixels in one view.
    # Retain only the continuous cap that contains the crown.
    from .scan_carve import largest_component

    covered = tri[(weight[tri] > 0.025).all(axis=1)]
    if not len(covered):
        raise ValueError("No crown-supported underlay")
    covered, _ = largest_component(covered)
    np.savez_compressed(
        root / "cards/root-underlay.npz",
        xyz=xyz + 0.0002 * normal,
        tri=covered,
        weight=weight.astype("f4"),
    )
    return len(covered)


def build(root):
    root = Path(root)
    cfg = json.loads((root / "case.json").read_text())
    dst = root / "cards"
    dst.mkdir(exist_ok=True)
    rng = np.random.default_rng(23092)
    with np.load(root / "cage/carved/geometry.npz") as g:
        xyz, tri = g["hair_xyz"], g["hair_tri"]
    points, normals, flow = shell_field(root, cfg, xyz, tri, rng)
    tree = cKDTree(points)
    vertices = []
    faces = []
    texcoords = []
    types = []

    def trace(p, d, steps):
        path = []
        for _ in range(steps):
            dist, near = tree.query(p, k=12)
            w = np.exp(-((dist / 0.0028) ** 2))
            if w.sum() < 1e-6:
                break
            w /= w.sum()
            n = unit(w @ normals[near])
            axis = flow[near] * np.where(flow[near] @ d >= 0, 1, -1)[:, None]
            direction = unit(0.4 * d + 0.6 * unit(w @ axis))
            d = unit(direction - n * (direction @ n))
            q = p + 0.002 * d
            _, k = tree.query(q, k=5)
            normal = unit(normals[k].mean(0))
            q -= normal * ((q - points[k].mean(0)) @ normal)
            if tree.query(q)[0] > 0.0028 or np.linalg.norm(q - p) > 0.004:
                break
            path.append((q.copy(), normal))
            p = q
        return path

    for label, count, width, offset in [
        ("inner", 490, 0.009, -0.0015),
        ("lock", 1100, 0.0046, 0.00025),
        ("wisps", 310, 0.00075, 0.00085),
    ]:
        for j in rng.choice(len(points), count, replace=False):
            d = flow[j]
            if d[2] > 0:
                d = -d
            pre = trace(points[j], -d, int(rng.integers(4, 16)))
            post = trace(points[j], d, int(rng.integers(9, 26)))
            line = list(reversed(pre)) + [(points[j], normals[j])] + post
            if len(line) < 9:
                continue
            p = np.array([v[0] for v in line])
            n = unit(np.array([v[1] for v in line]))
            n = unit(gaussian_filter1d(n, 2.2, axis=0, mode="nearest"))
            p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
            t = np.linspace(0, 1, len(p))
            p += (
                n
                * (
                    offset
                    + (0.0005 if label == "wisps" else 0.0002) * np.sin(t * np.pi)
                )[:, None]
            )
            side = unit(np.cross(unit(np.gradient(p, axis=0)), n))
            # Parallel transport across normal noise to prevent crossed card rails.
            flips = np.r_[
                1, np.cumprod(np.where((side[1:] * side[:-1]).sum(1) < 0, -1, 1))
            ]
            side *= flips[:, None]
            radius = (
                width
                * rng.uniform(0.7, 1.35)
                * (0.07 + 0.93 * np.sin(np.pi * t**0.78) ** 0.52)
                * 0.5
            )
            lane = int(rng.integers(8))
            first = len(vertices)
            for u in range(len(p)):
                vertices.extend(
                    [p[u] - side[u] * radius[u], p[u] + side[u] * radius[u]]
                )
                texcoords.extend(
                    [[(lane + 0.015) / 8, 1 - t[u]], [(lane + 0.985) / 8, 1 - t[u]]]
                )
            for i in range(0, 2 * (len(p) - 1), 2):
                faces.append(np.array([0, 1, 3, 2]) + first + i)
            types.append(label)
    np.savez_compressed(
        dst / "ribbons.npz",
        xyz=np.asarray(vertices, "f4"),
        quads=np.asarray(faces, "i4"),
        uv=np.asarray(texcoords, "f4"),
    )
    atlas(dst / "strand-atlas.png")
    cap, captri, weight = volume_carrier(xyz, tri, points)
    np.savez_compressed(dst / "scalp-cap.npz", xyz=cap, tri=captri, weight=weight)
    (dst / "cards.json").write_text(
        json.dumps(
            {
                "ribbons": {k: types.count(k) for k in set(types)},
                "quads": len(faces),
                "atlas_px": 2048,
                "field_samples": len(points),
                "cap_triangles": len(captri),
                "carrier_voxel_mm": 2.6,
                "carrier_inset_mm": 2.2,
                "root_underlay_triangles": scalp_underlay(root),
            },
            indent=2,
        )
    )
