"""Realize measured optical support as triangle-attached finite-radius facial strands."""

import tempfile
from pathlib import Path
import numpy as np
from ..tripo_workflow import packs
from ..strand_binding import unit
from ..strand_clearance import Probe
from ..strand_lss import LineAsset, MATERIAL, yup
from ..hair_author.projection import Mesh
from ..skin_transfer import cast
from .paired_follicles import GROUPS
from .photo_fibers import qualify_groups
from .facial_interchange import verify
from ..hair_author.projection import project


def synthesize(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    head = Path(cfg["head"])
    if packs.sha(head / "veteran_head.dna") != cfg["dna_sha256"]:
        raise ValueError("Neutral DNA does not match the approved attachment target")
    dst = root / "facial-hair"
    maps = dst / "maps"
    with (
        np.load(head / "poses/neutral.npz") as geo,
        np.load(head / "lookdev/surface.npz") as surf,
    ):
        mesh = Mesh(geo["head"], surf["triangles"])
        uv = surf["uv"]
    with np.load(maps / "sampled.npz") as f:
        h, flat, flow, n, d, size = (
            f[k] for k in ("host", "flat", "direction", "normal", "density", "size")
        )
    import cv2

    cam = packs.read(Path(cfg["scan"]) / "studio-cameras.json")["front"]
    lip = np.asarray(
        packs.read(root / "skin-observations.json")["native_vermilion_front"], "f4"
    )
    points = mesh.xyz[mesh.tri]
    area = np.linalg.norm(
        np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1
    )
    u, v = (uv[:, 1:] - uv[:, :1]).transpose(1, 0, 2)
    texel = (
        area[h]
        / np.maximum(abs((u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])[h]), 1e-10)
        / size**2
    )
    st = uv.reshape(-1, 2)
    uv_tree = Mesh(np.c_[st, np.zeros(len(st))], np.arange(len(st)).reshape(-1, 3))
    rng = np.random.default_rng(2603)
    groups = {}
    receipt = {}
    for i, key in enumerate(GROUPS):
        with np.load(maps / (key + ".npz")) as fields:
            length = fields["length_mm"].ravel()[flat] * 0.001
            uv_flow = fields["flow_uv"].reshape(-1, 2)[flat]
        radius = 0.000041 if key in ("Brows", "Eyelashes") else 0.000050
        # Convert measured optical coverage to expected fibers per physical UV texel.
        # Optical coverage of overlapping tapered hairs: coverage = 1 - exp(-area).
        optical_area = -np.log1p(-np.minimum(d[:, i], 0.97))
        average_taper = 1 - 0.96 / 2.15
        mass = np.where(
            (d[:, i] > 0.012) & (length > 0) & (np.linalg.norm(flow, axis=1) > 0.5),
            optical_area
            * texel
            / (2 * radius * average_taper * np.maximum(0.0006, length)),
            0,
        )
        count = round(mass.sum())
        if count < 1:
            raise ValueError(f"No observed photographic support for {key}")
        ids = rng.choice(len(mass), size=count, replace=True, p=mass / mass.sum())
        y, x = np.divmod(flat[ids], size)
        center = np.c_[(x + 0.5) / size, 1 - (y + 0.5) / size, np.ones(count)]
        q = center.copy()
        q[:, :2] += rng.uniform(-0.5, 0.5, (count, 2)) / size
        host, bc, _ = cast(uv_tree.scene, q, np.broadcast_to([0, 0, -1], q.shape))
        for attempt in range(7):
            retry = host != h[ids]
            if not retry.any():
                break
            q[retry] = (
                center[retry] if attempt == 6 else 0.5 * (center[retry] + q[retry])
            )
            host[retry], bc[retry], _ = cast(
                uv_tree.scene, q[retry], np.broadcast_to([0, 0, -1], q[retry].shape)
            )
        valid = host == h[ids]
        host, bc, ids = host[valid], bc[valid], ids[valid]
        pos = np.einsum("ij,ijk->ik", bc, points[host])
        projected = project(cam, pos)
        allow = np.fromiter(
            (
                cv2.pointPolygonTest(lip, tuple(map(float, pixel)), False) < 0
                for pixel in projected
            ),
            bool,
            count=len(pos),
        )
        host, bc, ids, pos = host[allow], bc[allow], ids[allow], pos[allow]
        normal = n[ids]
        du, dv = uv_flow[ids].T
        det = u[host, 0] * v[host, 1] - u[host, 1] * v[host, 0]
        first = (du * v[host, 1] - dv * v[host, 0]) / det
        second = (dv * u[host, 0] - du * u[host, 1]) / det
        axes = points[host, 1:] - points[host, :1]
        tangent = unit(first[:, None] * axes[:, 0] + second[:, None] * axes[:, 1])
        tangent = unit(tangent - normal * (tangent * normal).sum(1)[:, None])
        tangent = unit(
            tangent + np.cross(normal, tangent) * rng.normal(0, 0.07, (len(pos), 1))
        )
        t = np.linspace(0, 1, 9)[None, :, None]
        length_jitter = length[ids] * rng.uniform(0.82, 1.18, len(pos))
        lift = 0.70 if key == "Eyelashes" else 0.28
        offset = tangent[:, None] * t + normal[:, None] * (
            (0.28 + lift) * t - lift * 0.25 * t * t
        )
        line = pos[:, None] + length_jitter[:, None, None] * offset / np.sqrt(
            1 + (0.28 + lift) ** 2
        )
        gauge = (
            radius
            * rng.uniform(0.84, 1.14, len(pos))[:, None]
            * (1 - 0.96 * t[0, :, 0] ** 1.15)
        )
        groups[key] = (line, gauge, host, bc[:, 1:])
        receipt[key] = {
            "photo_seeded": count,
            "root_vermilion_excluded": int((~allow).sum()),
        }
    qualify_groups(
        root,
        mesh,
        groups,
        Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe"),
        head=head,
    )
    packs.write(dst / "seeding.json", receipt)
    export(root, uv)


def export(root, uv):
    dst = root / "facial-hair"
    rd = dst / "rtxcr"
    rd.mkdir(exist_ok=True)
    material = {
        **MATERIAL,
        "melanin": 0.98,
        "melaninRedness": 0.0,
        "baseColor": [0.014, 0.016, 0.018],
    }
    palette = [("Charcoal fibers", material)]
    combined = LineAsset(palette)
    offset = 0
    with np.load(dst / "attachment.npz") as f:
        data = dict(f)
    for key in GROUPS:
        b = data[key + "_bind"][:, :2]
        host = data[key + "_host"]
        data[key + "_uv"] = np.einsum("ij,ijk->ik", np.c_[1 - b.sum(1), b], uv[host])
        part = LineAsset(palette)
        for obj, portable in ((combined, False), (part, True)):
            obj.group(
                key,
                data,
                None,
                portable=portable,
                first_strand=offset if not portable else 0,
                rigid_to_host=True,
                material_ids=np.zeros(len(b), "i4"),
            )
        path = rd / (key + ".gltf")
        part.save(path)
        from ..strand_validate import accessor

        doc = packs.read(path)
        blob = (rd / doc["buffers"][0]["uri"]).read_bytes()
        attrs = doc["meshes"][0]["primitives"][0]["attributes"]
        pairs = np.c_[
            np.arange(data[key].shape[1] - 1), np.arange(1, data[key].shape[1])
        ].ravel()
        if not np.array_equal(
            accessor(doc, blob, attrs["POSITION"]),
            yup(data[key][:, pairs]).reshape(-1, 3),
        ):
            raise ValueError("RTXCR centerline readback differs for " + key)
        offset += len(b)
    combined.save(dst / "groom.glb")
    verify(root, geometry="groom.glb")
