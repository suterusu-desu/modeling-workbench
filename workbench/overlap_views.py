"""Pose overlap views on CPU in the registered world frame."""
from pathlib import Path
import numpy as np
from PIL import Image
from .skin_transfer import cast, unit

def wire_pixels(
    vertices, faces, scene, fitted, fitted_faces, receiver, center, width, angle, size
):
    theta = np.deg2rad(angle)
    right = np.array([np.cos(theta), np.sin(theta), 0])
    forward = np.array([-np.sin(theta), np.cos(theta), 0])
    up = np.array([0.0, 0.0, 1.0])
    px = width / size
    canvas = np.full((size, size, 3), [33, 36, 40], dtype=np.uint8)
    normals = unit(
        np.cross(
            fitted[fitted_faces[:, 1]] - fitted[fitted_faces[:, 0]],
            fitted[fitted_faces[:, 2]] - fitted[fitted_faces[:, 0]],
        )
    )
    light = unit(right * 0.3 - forward * 0.8 + up * 0.5)
    for start in range(0, size, 32):
        rows = min(size - start, 32)
        y, x = np.mgrid[start : start + rows, :size]
        origins = (
            center
            - forward
            + (x.ravel()[:, None] + 0.5 - size / 2) * px * right
            + (size / 2 - y.ravel()[:, None] - 0.5) * px * up
        )
        rays = np.broadcast_to(forward, origins.shape)
        fi, _, depth = cast(receiver, origins, rays)
        mi, bary, md = cast(scene, origins, rays)
        tile = canvas[start : start + rows].reshape(-1, 3)
        on = fi >= 0
        lambert = 0.5 + 0.5 * np.clip(normals[fi[on]] @ light, 0, 1)
        tile[on] = lambert[:, None] * [244, 151, 62]
        visible = mi >= 0
        ids = np.flatnonzero(visible)
        tri = vertices[faces[mi[visible]]]
        world = tri - tri[:, 0:1, :]
        uv = np.stack((world @ right, world @ up), axis=-1) / px
        edge = np.roll(uv, -1, axis=1) - uv
        area = np.abs(uv[:, 1, 0] * uv[:, 2, 1] - uv[:, 2, 0] * uv[:, 1, 1])
        altitude = area[:, None] / np.maximum(
            np.roll(np.linalg.norm(edge, axis=2), -1, axis=1), 1e-9
        )
        dist = np.min(bary[visible] * altitude, axis=1)
        alpha = np.clip(1.0 - dist / 0.55, 0, 1) * np.where(
            on[ids] & (md[ids] > depth[ids] + px), 0.36, 0.82
        )
        tile[ids] = (
            tile[ids] * (1 - alpha[:, None]) + np.array([57, 141, 250]) * alpha[:, None]
        )
    return Image.fromarray(canvas)
from .skin_transfer import EmbreeScene, TriangleMesh

def render(actor, faces, cage, cage_faces, center, width, output, *, size=1024, views=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    source,receiver=EmbreeScene(),EmbreeScene()
    keep=(TriangleMesh(source,np.asarray(cage,"f"),cage_faces),TriangleMesh(receiver,np.asarray(actor,"f"),faces))
    paths={}
    for label,angle in (views or {"front":0,"three-quarter":45,"profile":90}).items():
        path=output/(label+".png")
        wire_pixels(cage,cage_faces,source,actor,faces,receiver,center,width,angle,size).save(path)
        paths[label]=str(path)
    return paths
