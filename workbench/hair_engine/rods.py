"""Root-clamped discrete rods with XPBD stretch, vector bending and scalp-local rest shape."""

from pathlib import Path
import numpy as np
import warp as wp
from scipy.spatial import cKDTree
from ..strand_lss import json_file
from .collision import hero_contacts, interlayer_contacts
from .fibres import LAYERS, safe_shafts
from .guides import allocate
from .registration import case
from .surface import Surface


@wp.kernel
def _step(
    k: int,
    dt: float,
    mesh: wp.uint64,
    partner: wp.array(dtype=int),
    wet: wp.array(dtype=float),
    rest: wp.array(dtype=wp.vec3),
    old: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    pos: wp.array(dtype=wp.vec3),
    ls: wp.array(dtype=float),
    lb: wp.array(dtype=wp.vec3),
    lr: wp.array(dtype=wp.vec3),
):
    rod = wp.tid()
    start = rod * k
    mate = partner[rod] * k
    for j in range(k):
        i = start + j
        ls[i] = 0.0
        lb[i] = wp.vec3(0.0)
        lr[i] = wp.vec3(0.0)
        if j > 1:
            delta = old[mate + j] - old[i]
            # Attraction is bounded and only acts inside the meniscus capture distance.
            distance = wp.length(delta)
            f = wp.vec3(0.0, 0.0, -9.81)
            if distance > 0.00001 and distance < 0.006:
                f += (
                    wp.normalize(delta)
                    * wp.min(distance, 0.00055)
                    * wet[rod]
                    * 1000.0
                    * float(j)
                    / float(k - 1)
                )
            pos[i] = old[i] + 0.76 * vel[i] * dt + f * dt * dt
        else:
            pos[i] = rest[i]
    ast = 0.00000005 / (dt * dt)
    ab = 0.000035 / (dt * dt)
    ar = 0.00010 / (dt * dt)
    for sweep in range(6):
        for l in range(2, k):
            j = l
            if sweep % 2 == 1:
                j = k + 1 - l
            i = start + j
            before = i - 1
            w = 1.0
            if j == 2:
                w = 0.0
            d = pos[i] - pos[before]
            norm = wp.length(d)
            if norm > 1.0e-9:
                dl = (-(norm - wp.length(rest[i] - rest[before])) - ast * ls[i]) / (
                    1.0 + w + ast
                )
                ls[i] += dl
                correction = dl * d / norm
                pos[i] += correction
                pos[before] -= w * correction
            if j < k - 1:
                curvature = (pos[before] - 2.0 * pos[i] + pos[i + 1]) - (
                    rest[before] - 2.0 * rest[i] + rest[i + 1]
                )
                bend = (-curvature - lb[i] * ab) / (w + 5.0 + ab)
                lb[i] += bend
                pos[before] += w * bend
                pos[i] -= 2.0 * bend
                pos[i + 1] += bend
            shape = (rest[i] - pos[i] - ar * lr[i]) / (1.0 + ar)
            lr[i] += shape
            pos[i] += shape
            hit = wp.mesh_query_point_no_sign(mesh, pos[i], 0.004)
            if hit.result:
                n = wp.mesh_eval_face_normal(mesh, hit.face)
                q = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
                separation = wp.dot(pos[i] - q, n)
                pos[i] += wp.clamp(0.00010 - separation, 0.0, 0.0007) * n
    for j in range(k):
        i = start + j
        vel[i] = (pos[i] - old[i]) / dt


def settle_guides(target, head, partners, wet, device):
    wp.init()
    mesh = wp.Mesh(
        wp.array(head.xyz, dtype=wp.vec3, device=device),
        wp.array(head.tri.ravel(), dtype=int, device=device),
    )
    n, k = target.shape[:2]
    kw = {"device": device}

    def vec(p):
        return wp.array(np.ascontiguousarray(p).reshape(-1, 3), dtype=wp.vec3, **kw)

    mates = wp.array(partners.astype("i4"), dtype=int, **kw)
    water = wp.array(wet.astype("f4"), dtype=float, **kw)
    calibrated = target.copy()
    record = []
    for iteration in range(3):
        rest = vec(calibrated)
        x = vec(target)
        old = vec(target)
        vel = wp.zeros(n * k, wp.vec3, **kw)
        ls = wp.zeros(n * k, float, **kw)
        lb = wp.zeros(n * k, wp.vec3, **kw)
        lr = wp.zeros(n * k, wp.vec3, **kw)
        for step in range(35):
            wp.copy(old, x)
            wp.launch(
                _step,
                n,
                [k, 1.0 / 120.0, mesh.id, mates, water, rest, old, vel, x, ls, lb, lr],
                **kw,
            )
        out = x.numpy().reshape(target.shape)
        residual = target - out
        record.append(
            dict(
                rest_iteration=iteration,
                rms_to_target_mm=float(
                    1000 * np.sqrt(np.mean(np.sum(residual**2, axis=2)))
                ),
                final_step_max_mm=float(
                    1000
                    * np.linalg.norm(
                        out - old.numpy().reshape(target.shape), axis=2
                    ).max()
                ),
            )
        )
        calibrated[:, 2:] += residual[:, 2:] * 0.94
    return out, record


def settle(root, device="cpu"):
    root = Path(root)
    cfg = case(root)
    with (
        np.load(Path(cfg["floor"]) / "poses/neutral.npz") as p,
        np.load(Path(cfg["floor"]) / "lookdev/surface.npz") as s,
    ):
        head = Surface(p["head"], s["triangles"])
    with np.load(root / "expanded.npz") as f:
        data = dict(f)
    # Retain three interpolation supports in every populated physical family.
    family_budget = sum(3 * len(np.unique(data[k + "_lock"])) for k in LAYERS)
    picks, bind = allocate(data, LAYERS, max(600, family_budget))

    def picked(s):
        return np.asarray([data[layer + s][i] for layer, i in picks])

    target = picked("")
    labels = np.array([(LAYERS.index(k), int(data[k + "_lock"][i])) for k, i in picks])
    partners = np.arange(len(picks))
    wet = np.choose(picked("_mat"), [0.12, 0.48, 0.87])
    for family in np.unique(labels, axis=0):
        ids = np.flatnonzero((labels == family).all(1))
        if len(ids) > 1:
            neighbours = cKDTree(target[ids, 0]).query(target[ids, 0], k=2)[1]
            partners[ids] = ids[neighbours[:, 1]]
    settled, history = settle_guides(target, head, partners, wet, device)
    delta = settled - target
    report = {}
    for group in LAYERS:
        ids, weights = bind[group]
        motion = np.einsum("ng,ngkj->nkj", weights, delta[ids])
        lengths = np.linalg.norm(np.diff(data[group], axis=1), axis=2)
        strain = np.linalg.norm(np.diff(motion, axis=1), axis=2) / np.maximum(
            lengths, 1e-8
        )
        amplitude = np.minimum(1, 0.08 / np.maximum(strain.max(1), 1e-8))
        p = data[group] + motion * amplitude[:, None, None]
        p, ok = safe_shafts(head, p, data[group + "_radius"])
        tangent = np.diff(p, axis=1)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=2, keepdims=True), 1.0e-12)
        ok &= np.min((tangent[:, :-1] * tangent[:, 1:]).sum(2), axis=1) > np.cos(
            np.deg2rad(35)
        )
        if group == "Heroes":
            pairs = hero_contacts(p, data[group + "_radius"])
            if len(pairs):
                ok[pairs[:, 1]] = False
        for key in list(data):
            if key == group or key.startswith(group + "_"):
                data[key] = data[key][ok]
        data[group] = p[ok]
        ids = ids[ok]
        weights = weights[ok]
        data[group + "_ids"] = ids
        data[group + "_weights"] = weights
        fam = np.array([LAYERS.index(group) * 10000 + f for f in data[group + "_lock"]])
        gf = labels[:, 0] * 10000 + labels[:, 1]
        uncovered = int(
            np.count_nonzero(np.any((gf[ids] != fam[:, None]) & (weights > 0), axis=1))
        )
        if uncovered or not np.allclose(weights.sum(1), 1):
            raise RuntimeError("Missing physical family")
        roots = np.einsum(
            "ij,ijk->ik",
            np.column_stack(
                (1 - data[group + "_bind"][:, :2].sum(1), data[group + "_bind"][:, :2])
            ),
            head.xyz[head.tri[data[group + "_host"]]],
        )
        report[group] = dict(
            strands=len(ids),
            active_families=len(np.unique(fam)),
            wrong_family_or_unguided=uncovered,
            root_error_um_max=float(
                1.0e6 * np.linalg.norm(roots - data[group][:, 0], axis=1).max()
            ),
            culled_after_settle=int((~ok).sum()),
        )
    data["Guides"] = settled
    # Attributes for the actual simulated curves come from their authored
    # follicles, even if a dense follower was subsequently clearance-culled.
    with np.load(root / "expanded.npz") as f:
        arrays = {k: f[k] for k in f if not k.endswith("_gap")}
    for suffix in (
        "_radius",
        "_host",
        "_bind",
        "_uv",
        "_mat",
        "_optical",
        "_lock",
        "_patch",
    ):
        if suffix == "_optical" and LAYERS[0] + suffix not in arrays:
            continue
        data["Guides" + suffix] = np.asarray([arrays[k + suffix][i] for k, i in picks])
    data["Guides_family"] = labels
    # Hero arcs own their physical swept space. Remove penetrating followers
    # before export rather than flattening arcs into the underlying ribbons.
    for layer in LAYERS[:2]:
        pairs = interlayer_contacts(
            data["Heroes"], data["Heroes_radius"], data[layer], data[layer + "_radius"]
        )
        keep = np.ones(len(data[layer]), bool)
        keep[pairs[:, 1]] = False
        for key in list(data):
            if key == layer or key.startswith(layer + "_"):
                data[key] = data[key][keep]
        report[layer].update(
            strands=int(keep.sum()),
            active_families=len(np.unique(data[layer + "_lock"])),
            culled_for_hero_clearance=int((~keep).sum()),
        )
    from ..strand_validate import MAX_GROOM_SEGMENTS
    from .guides import redundant_undercoat

    segments = sum(len(data[k]) * (data[k].shape[1] - 1) for k in (*LAYERS, "Guides"))
    bed = data["Undercoat"]
    excess = int(np.ceil((segments - MAX_GROOM_SEGMENTS) / (bed.shape[1] - 1)))
    keep = redundant_undercoat(
        bed, data["Undercoat_lock"], data["Undercoat_pop"], excess
    )
    for key in data:
        if key == "Undercoat" or key.startswith("Undercoat_"):
            data[key] = data[key][keep]
    report["Undercoat"].update(
        strands=int(keep.sum()), culled_for_segment_budget=int((~keep).sum())
    )
    np.savez(root / "settled.npz", **data)
    json_file(
        root / "guide-parity.json",
        dict(
            groups=report,
            method="Root-clamped XPBD stretch, discrete vector bend and scalp-local shape constraints",
            guide_count=len(picks),
            warp=wp.__version__,
            device=device,
            gravity_m_s2=9.81,
            dt_s=1 / 120,
            steps=35,
            wet_capture_mm=6,
            neck_correction_cap_mm=0.7,
            rest_fit=history,
            hero_self_or_pair_hits=len(
                hero_contacts(data["Heroes"], data["Heroes_radius"])
            ),
            flyaways=int((data["Heroes_hook"] == 0).sum()),
            j_hooks=int(data["Heroes_hook"].sum()),
        ),
    )
