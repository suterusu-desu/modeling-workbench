"""Transport observed GLB tangent relief across high-curvature, visible skin."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..skin_transfer import cast, scanned_surface, unit
from .groom import smooth
from .local_parity import camera_transfer, scene


def transfer(root):
    from ..shape_rig import read_glb

    root = Path(root)
    record = json.loads((root / "input/export.json").read_text())
    source = record["source"]
    doc, blob = read_glb(source)
    (mesh_node,) = [n for n in doc["nodes"] if "mesh" in n]
    del doc, blob
    verts, normals, faces, st, textures = scanned_surface(
        {
            "path": source,
            "mesh": mesh_node["name"],
            "scale": 1,
            "translation": [0, 0, 0],
        }
    )
    matrix = np.asarray(record["frame"], "f4")
    verts = verts @ matrix[:3, :3].T + matrix[:3, 3]
    normals = unit(normals @ matrix[:3, :3].T)
    accel, mesh = scene(verts, faces)
    donor = verts, faces, st, normals, textures, accel
    with np.load(root / "lookdev/surface.npz") as g:
        xyz, tri, uv, sn = [g[k] for k in ("xyz", "triangles", "uv", "normals")]
    tree, skinmesh = scene(xyz, tri)
    flat = uv.reshape(-1, 2)
    atlas, chart = scene(
        np.c_[flat, np.zeros(len(flat))], np.arange(len(flat)).reshape(-1, 3)
    )
    target = xyz, tri, uv, sn, tree
    image = np.array(Image.open(root / "lookdev/normal.png").convert("RGBA"))
    color = np.array(Image.open(root / "lookdev/albedo.png").convert("RGBA"))
    size = image.shape[0]
    count = 0
    for row in range(0, size, 24):
        yy, xx = np.mgrid[row : min(size, row + 24), :size]
        origin = np.c_[
            (xx.ravel() + 0.5) / size, 1 - (yy.ravel() + 0.5) / size, np.ones(xx.size)
        ]
        ids, b, _ = cast(atlas, origin, np.broadcast_to([0, 0, -1], origin.shape))
        pixel = np.flatnonzero(ids >= 0)
        idx = ids[pixel]
        pts = np.einsum("ij,ijk->ik", b[pixel], xyz[tri[idx]])
        # The skin can face forward and back on neighboring texels at a rim or
        # under the chin. A selected-to-active normal bake can hit the wrong wall.
        region = np.ones(len(pts))
        use = pts[:, 2] > -0.037
        if not np.any(use):
            continue
        pix = pixel[use]
        normal = image[row : row + len(yy)]
        patch = color[row : row + len(yy)]
        direct = patch.copy()
        dummy = np.zeros_like(normal)
        valid = np.zeros(yy.shape, "u1")
        seen = camera_transfer(
            donor,
            target,
            (pts[use], idx[use], b[pix]),
            (patch, normal, dummy),
            pix,
            region[use],
            valid,
            angles=(
                0,
                45,
                -45,
                90,
                -90,
                180,
                (1, 0, -1),
                (0, 1, -1),
                (0, -1, -1),
                (0, 0, 1),
            ),
        )
        # Preserve the direct base over the broad face. Camera correspondence
        # resolves the close, opposing scan walls at the pinna and underside of the chin.
        p = pts[use]
        ear = (
            smooth((np.abs(p[:, 1]) - 0.055) / 0.012)
            * smooth((0.145 - p[:, 2]) / 0.018)
            * smooth((p[:, 2] - 0.044) / 0.016)
        )
        underside = smooth((0.022 - p[:, 2]) / 0.013)
        w = np.maximum(ear, underside)[:, None]
        dest = patch.reshape(-1, 4)
        original = direct.reshape(-1, 4)[pix]
        dest[pix] = np.rint(original * (1 - w) + dest[pix] * w).astype("u1")
        # Unobserved lid returns use the DCC normal. Give the blend its own mask
        # without invalidating skin color in the same UV chart.
        count += int(seen.sum())
    Image.fromarray(image).save(root / "lookdev/normal-registered.png")
    Image.fromarray(color).save(root / "lookdev/albedo-observed.png")
    (root / "lookdev/tangent-transfer.json").write_text(
        json.dumps({"camera_visible_texels": count})
    )
