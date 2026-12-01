"""GeomHair's orbit, OpenCV extrinsics and flat cue images using a CUDA ray mesh."""

import math
from pathlib import Path
import numpy as np
from PIL import Image

from ..shape_rig import read_glb
from ..strand_validate import accessor
from ..tripo_workflow import packs


def orbit(center, dist, elev, azim):
    a, b = np.radians([azim, elev])
    toward = np.array(
        [math.cos(b) * math.sin(a), math.sin(b), math.cos(b) * math.cos(a)]
    )
    eye = center + toward * dist
    right = np.cross([0, 1, 0], toward)
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(right, toward), -toward])
    return eye, rotation, np.vstack([np.c_[rotation, -rotation @ eye], [0, 0, 0, 1]])


def render(root):
    import warp as wp
    from ..skin_transfer import cast
    from .projection import Mesh

    root = Path(root)
    cfg = packs.read(root / "case.json")
    shell = Path(cfg["bakeoff"]) / "cage/carved/hair-volume-v2.glb"
    if packs.sha(shell) != cfg["cage_sha"]:
        raise ValueError("Unsigned Tripo shell")
    doc, blob = read_glb(shell)
    pr = doc["meshes"][0]["primitives"][0]
    if set(pr["attributes"]) != {"POSITION"} or len(doc["meshes"]) != 1:
        raise ValueError("Expected colorless cage only")
    v = accessor(doc, blob, pr["attributes"]["POSITION"]).copy()
    t = accessor(doc, blob, pr["indices"]).reshape(-1, 3).astype("i4")
    dst = root / "geom-hair"
    out = dst / "000/000/rendered_mesh"
    out.mkdir(parents=True, exist_ok=True)
    # Normalize the Tripo meter scale to the upstream canonical diagonal.
    v = (v - (v.max(0) + v.min(0)) * 0.5) * (1.4356 / np.linalg.norm(np.ptp(v, axis=0)))
    # This PLY is a separate upstream handoff. Camera distances and shading
    # use the unshrunk mesh, as in render_mesh_2d.py.
    with (out.parent / "registration_shrunked.ply").open("wb") as fply:
        fply.write(
            (
                f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(t)}\nproperty list uchar int vertex_indices\nend_header\n"
            ).encode("ascii")
        )
        (v * 0.93).astype("<f4").tofile(fply)
        records = np.empty(len(t), dtype=[("count", "u1"), ("indices", "<i4", 3)])
        records["count"] = 3
        records["indices"] = t
        records.tofile(fply)
    mesh = wp.Mesh(
        wp.array(v, dtype=wp.vec3, device="cuda:0"),
        wp.array(t.ravel(), dtype=int, device="cuda:0"),
    )

    @wp.kernel
    def hits(
        mid: wp.uint64,
        origin: wp.vec3,
        dirs: wp.array(dtype=wp.vec3),
        depth: wp.array(dtype=float),
        normal: wp.array(dtype=wp.vec3),
    ):
        i = wp.tid()
        q = wp.mesh_query_ray(mid, origin, dirs[i], 100.0)
        if q.result:
            depth[i] = q.t
            normal[i] = q.normal

    cpu = Mesh(v, t)
    n = 512
    f = n / (2 * math.tan(math.pi / 6))
    yy, xx = np.mgrid[:n, :n]
    r = np.stack(
        [(xx + 0.5 - n / 2) / f, (yy + 0.5 - n / 2) / f, np.ones_like(xx)], axis=2
    ).reshape(-1, 3)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    extr = []
    max_error = 0.0
    flips = 0
    samples = 0
    for elev in (-15, 15, 30):
        for az in range(0, 360, 20):
            eye, R, E = orbit(np.zeros(3), 1.32, elev, az)
            d = (r @ R).astype("f4")
            dep = wp.zeros(len(d), device="cuda:0")
            norm = wp.zeros(len(d), dtype=wp.vec3, device="cuda:0")
            wp.launch(
                hits,
                len(d),
                inputs=[
                    mesh.id,
                    wp.vec3(*eye),
                    wp.array(d, dtype=wp.vec3, device="cuda:0"),
                    dep,
                    norm,
                ],
                device="cuda:0",
            )
            depth = dep.numpy()
            normal = norm.numpy()
            hit = depth > 0
            if len(extr) % 9 == 0:
                z = np.arange(0, len(d), 117)
                ids, _, td = cast(cpu.scene, np.broadcast_to(eye, (len(z), 3)), d[z])
                common = (ids >= 0) & hit[z]
                flips += int(np.count_nonzero((ids >= 0) != hit[z]))
                samples += len(z)
                max_error = max(
                    max_error, float(np.abs(td[common] - depth[z][common]).max())
                )
            lum = np.where(
                hit,
                np.clip(0.50 + 0.50 * np.maximum(0, -(normal * d).sum(1)), 0, 1),
                1.0,
            )
            i = len(extr)
            Image.fromarray(np.uint8(255 * lum.reshape(n, n))).convert("RGB").save(
                out / f"rendered_mesh_{i:02}.png"
            )
            if i % 9 == 0:
                np.save(
                    dst / f"depth-{i:02}.npy",
                    (depth * r[:, 2]).reshape(n, n).astype("f4"),
                )
                Image.fromarray(
                    np.uint8(127.5 * (1 + np.clip(normal @ R.T, -1, 1))).reshape(
                        n, n, 3
                    )
                ).save(dst / f"normal-{i:02}.png")
            extr.append(E.tolist())
    packs.write(
        out.parent / "camera_params.json",
        dict(extrinsics=extr, intrinsics=dict(fx=f, fy=f, cx=n / 2, cy=n / 2)),
    )
    report = dict(
        device=wp.get_device("cuda:0").name,
        geometry_sha256=cfg["cage_sha"],
        views=len(extr),
        compared_rays=samples,
        mask_disagreements=flips,
        max_common_distance_error=max_error,
        depth_unit="normalized cage units",
        shader="Camera-aligned flat Lambertian headlight",
        status="Preprocessing orbit rendered. Stock training requires the HAAR and Neural Haircut priors.",
        haar_license="CC BY-NC 4.0",
        license_source="https://github.com/Vanessik/HAAR/blob/master/LICENSE.txt",
        training_strands=0,
    )
    report["mandatory_decoder"] = (
        "Neural Haircut strand decoder. The model publisher specifies scientific research use."
    )
    report["decoder_license_source"] = (
        "https://github.com/Vanessik/NeuralHaircut#license"
    )
    report["diffusion_optional"] = True
    packs.write(dst / "telemetry.json", report)
    if flips > samples * 0.001 or max_error > 0.002:
        raise ValueError("GPU raster failed independent ray check")
