"""Rooted undercoat and pinna visibility in registered portrait space."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from .projection import project
from ..strand_binding import unit
from ..skin_transfer import cast


def photo_interior(xyz, normals, cameras, source):
    weight = np.zeros(len(xyz))
    covered = weight.copy()
    for view, cam in cameras.items():
        path = Path(source) / "cage/carved/refs" / (view + "_mask.png")
        if not path.is_file():
            continue
        mask = np.asarray(Image.open(path).convert("L")) > 127
        depth = cv2.distanceTransform(mask.astype("u1"), cv2.DIST_L2, 5)
        xy = project(cam, xyz).round().astype(int).clip(0, np.array(cam["size"]) - 1)
        vote = np.maximum(0, normals @ cam["toward_camera"]) ** 4
        covered += vote * np.clip((depth[xy[:, 1], xy[:, 0]] - 3) / 14, 0, 1)
        weight += vote
    return covered / np.maximum(1e-7, weight)


def undercoat(
    mesh,
    faces,
    ids,
    center,
    guide,
    cameras,
    source,
    rng,
    count,
    *,
    feather_hairline=False,
):
    """Seat short hair on the scalp below the longer photographed locks."""
    face = faces[ids]
    cross = np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0])
    density = photo_interior(face.mean(1), unit(cross), cameras, source)
    weight = np.linalg.norm(cross, axis=1) * density**2
    host = rng.choice(ids, count, p=weight / weight.sum())
    bc = rng.dirichlet([1, 1, 1], size=count)
    roots = np.einsum("ij,ijk->ik", bc, faces[host])
    tree = cKDTree(unit(guide - center).reshape(-1, 3))
    _, ix = tree.query(unit(roots - center))
    directions = unit(np.gradient(guide, axis=1)).reshape(-1, 3)[ix]
    normals = unit(
        np.cross(faces[host, 1] - faces[host, 0], faces[host, 2] - faces[host, 0])
    )
    tangent = unit(directions - (directions * normals).sum(1)[:, None] * normals)
    u = np.linspace(0, 1, guide.shape[1])[None, :, None]
    guess = (
        roots[:, None] + u * rng.uniform(0.021, 0.048, (count, 1, 1)) * tangent[:, None]
    )
    if feather_hairline:
        # A curved root bed rises into the part. Keep peripheral wisps tangent
        # to the head and stagger the sweep instead of extruding a straight fringe.
        frontal = (
            (roots[:, 0] > 0.031)
            & (np.abs(roots[:, 1]) < 0.070)
            & (roots[:, 2] < 0.218)
        )
        up = np.array([-0.40, 0, 1.0])
        lift = unit(up - (normals @ up)[:, None] * normals)
        bend = unit(
            tangent + np.sign(roots[:, 1] - 0.014)[:, None] * np.array([0.0, 0.5, 0.0])
        )
        station = u[0, :, 0]
        arc = (
            lift[:, None] * (1 - np.exp(-3.5 * station))[None, :, None] * 0.018
            + bend[:, None] * station[None, :, None] ** 1.7 * 0.027
        )
        guess[frontal] = roots[frontal, None] + arc[frontal]
    rad = unit(guess - center)
    origins = center + rad * 0.44
    _, _, dist = cast(mesh.scene, origins.reshape(-1, 3), -rad.reshape(-1, 3))
    shell = origins - dist.reshape(count, -1, 1) * rad
    near = np.linalg.norm(shell - guess, axis=2) < 0.014
    seated = np.where(near[:, :, None], shell, guess)
    points = seated + rad * (0.0009 + 0.0013 * np.sin(np.pi * u)) * (
        1 - np.exp(-16 * u)
    )
    points[:, 0] = roots
    return points, host, bc, (ix // guide.shape[1]).astype("i4")


def concealed_ear_strands(points, mesh, cameras, lm):
    """Detect free shafts between the camera and the interior of the visible pinna."""
    reject = np.zeros(len(points), bool)
    for view, key in (
        ("left", "crv_ear_outer_helix_l"),
        ("right", "ear_outer_helix_r"),
    ):
        cam = cameras[view]
        hull = cv2.convexHull(project(cam, lm[key]).round().astype("i4"))
        x, y, w, h = cv2.boundingRect(hull)
        mask = np.zeros((h, w), "u1")
        cv2.fillConvexPoly(mask, (hull - [x, y]).astype("i4"), 1)
        # Keep a soft peripheral fringe, with a narrow exposed margin at the helix.
        mask = cv2.erode(
            mask, np.ones((5, 5), "u1"), borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
        _, depth = mesh.raster(cam, (x, y, x + w, y + h))
        axis = np.asarray(cam["toward_camera"])
        for i in range(0, len(points), 2048):
            p = points[i : i + 2048]
            p = np.concatenate((p, (p[:, :-1] + p[:, 1:]) * 0.5), axis=1)
            col, row = np.moveaxis(project(cam, p).round().astype(int) - [x, y], -1, 0)
            inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
            col, row = col.clip(0, w - 1), row.clip(0, h - 1)
            crossing = (
                inside & (mask[row, col] > 0) & (p @ axis > depth[row, col] - 0.00012)
            )
            reject[i : i + len(p)] |= crossing.any(1)
    return reject
