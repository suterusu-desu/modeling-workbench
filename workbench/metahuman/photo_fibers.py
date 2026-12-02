"""Author photo-supported face strands and qualify their native triangle attachments."""

import tempfile
from pathlib import Path

import cv2
import numpy as np

from ..hair_author.projection import Mesh, project
from ..likeness_audit.audit import read, save
from ..likeness_audit.features import Landmarks, rgb
from ..likeness_audit.surface import bindings
from ..strand_binding import frame, rooted, transport, unit
from ..strand_clearance import Probe, check
from ..strand_ue_fit import read_curves
from .bound_hair import spaced_stubble
from .photo_material import remap_control


def globe_hits(probe, globe, triangles, line, radius):
    from ..strand_binding import triangle_feet

    hit = probe.query(globe, triangles, line, radius)
    near = probe.query(globe, triangles, line)
    surface = globe[triangles[near]]
    feet, _ = triangle_feet(line.reshape(-1, 3), surface.reshape(-1, 3, 3))
    normal = unit(
        np.cross(
            surface[:, :, 1] - surface[:, :, 0], surface[:, :, 2] - surface[:, :, 0]
        )
    )
    signed = np.sum((line - feet.reshape(line.shape)) * normal, axis=2)
    inside = signed < 0
    return hit | inside[:, :-1] | inside[:, 1:]


def interp_curve(points, fraction):
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.stack(
        [np.interp(fraction * distance[-1], distance, q) for q in points.T], axis=1
    )


def photo_groups(config, root, mesh, rng):
    ref = rgb(config["original"])
    render = rgb(root / "geometry-control/overcast/front.png")
    marks = Landmarks()
    try:
        source, land = marks(ref), marks(render)
    finally:
        marks.close()
    h, w = render.shape[:2]
    mapping = remap_control((h, w), land[:468], source[:468])
    observed = cv2.remap(ref, *mapping, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(observed, cv2.COLOR_RGB2GRAY).astype("f4")
    pigment = np.maximum(0, cv2.GaussianBlur(gray, (0, 0), 5) - gray)
    cam = read(Path(config["baseline_hair"]) / "portrait-cameras.json")["face"]
    facial_width = np.linalg.norm(land[234] - land[454])
    # Equal-area sampling includes the outward-facing jaw angles, beyond the
    # front photo's silhouette. Restrict density by true anatomical borders.
    area = np.cross(
        mesh.xyz[mesh.tri[:, 1]] - mesh.xyz[mesh.tri[:, 0]],
        mesh.xyz[mesh.tri[:, 2]] - mesh.xyz[mesh.tri[:, 0]],
    )
    a = np.linalg.norm(area, axis=1)
    norm = unit(area)
    valid = (norm[:, 0] > -0.35) & (mesh.xyz[mesh.tri].mean(1)[:, 2] > 0.0)
    center = project(cam, mesh.xyz[mesh.tri].mean(1))
    lower = (center[:, 1] > land[2, 1]) & (
        center[:, 1] < land[152, 1] + 0.045 * facial_width
    )
    lips = (
        (np.abs(center[:, 0] - land[0, 0]) < 0.18 * facial_width)
        & (center[:, 1] < land[14, 1])
        & lower
    )
    weight = a * valid * (1 + 5 * lower + 9 * lips)
    ids = rng.choice(len(a), 580000, p=weight / weight.sum())
    u = np.sqrt(rng.random(len(ids)))
    v = rng.random(len(ids))
    bary = np.column_stack((1 - u, u * (1 - v), u * v))
    points = np.einsum("ij,ijk->ik", bary, mesh.xyz[mesh.tri[ids]])
    normals = norm[ids]
    xy = project(cam, points)
    x, y = xy.round().astype(int).T
    x = x.clip(0, w - 1)
    y = y.clip(0, h - 1)
    depth = mesh.raster(cam, (0, 0, w, h))[1]
    visible = np.abs(points @ np.array(cam["toward_camera"]) - depth[y, x]) < 0.0012
    # Limit pigment sampling to the reference head; exclude overlying scalp locks.
    scalp = cv2.imread(str(Path(config["baseline_hair"]) / "refs/face_mask.png"), 0)
    sample = visible & (scalp[y, x] < 48)
    lip_polygon = land[[61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91]]
    lipmask = np.zeros((h, w), "u1")
    cv2.fillPoly(lipmask, [lip_polygon.round().astype("i4")], 255)
    outside = cv2.distanceTransform(255 - lipmask, cv2.DIST_L2, 5)
    green = gray[y, x]
    probability = (
        np.clip((143 - green) / 94, 0, 1) * 0.74
        + np.clip(pigment[y, x] / 34, 0, 1) * 0.26
    )
    contours = np.load(root / "scan-landmarks.npz")
    lip_c = land[[61, 291]].mean(0)
    lip_half = np.linalg.norm(land[291] - land[61]) * 0.5
    dx = (x - lip_c[0]) / lip_half
    top = np.interp(
        x,
        land[[61, 40, 37, 0, 267, 270, 291], 0],
        land[[61, 40, 37, 0, 267, 270, 291], 1],
    )
    chin_y = land[152, 1]
    chin_x = land[152, 0]
    jaw = land[
        [
            234,
            93,
            132,
            58,
            172,
            136,
            150,
            149,
            176,
            148,
            152,
            377,
            400,
            378,
            379,
            365,
            397,
            288,
            361,
            323,
            454,
        ]
    ]
    floor = np.interp(x, jaw[:, 0], jaw[:, 1])
    # On a beard the downstream face landmark is inside the hairline. Locate
    # the real chin-to-neck depth discontinuity in each projected skin column.
    hint = np.interp(np.arange(w), jaw[:, 0], jaw[:, 1]).round().astype(int)
    rows = np.clip(hint[None] + np.arange(-24, 33)[:, None], 0, h - 2)
    cols = np.arange(w)[None]
    with np.errstate(invalid="ignore"):
        jump = np.nan_to_num(
            depth[rows, cols] - depth[rows + 1, cols], nan=0.0, posinf=0.0
        )
    strongest = jump.argmax(0)
    boundary = rows[strongest, np.arange(w)]
    floor = np.where(jump.max(0)[x] > 0.004, boundary[x], floor)

    def feather(d, edge):
        return np.clip(d / edge, 0, 1)

    beard = feather(
        (y - (floor - 0.083 * facial_width)), 0.027 * facial_width
    ) * feather(floor - y + 3, 0.012 * facial_width)
    beard *= feather(
        (
            np.abs(x - chin_x) / facial_width
            + 0.31 * (y - lip_c[1]) / max(chin_y - lip_c[1], 1)
            - 0.14
        ),
        0.09,
    )
    beard *= feather((y - land[1, 1]) / 0.08 / facial_width, 1)
    soul = np.exp(
        -(((x - lip_c[0]) / (0.32 * lip_half)) ** 2)
        - ((y - (land[17, 1] + 0.025 * facial_width)) / (0.019 * facial_width)) ** 2
    )
    philtrum = land[0, 1] - land[2, 1]
    moust = (
        feather(1.19 - np.abs(dx), 0.15)
        * feather(top - y - 1.5, 3)
        * feather(
            (y - (top - philtrum * (0.93 - 0.28 * np.minimum(abs(dx), 1)))),
            0.014 * facial_width,
        )
    )
    regions = {
        "Moustache": moust,
        "Goatee": np.maximum(soul, beard * feather(1.25 - np.abs(dx), 0.32)),
        "JawStubble": beard * feather(np.abs(dx) - 0.93, 0.32),
    }
    brows = np.zeros((h, w), "u1")
    for subset in (
        [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
        [336, 296, 334, 293, 300, 276, 283, 282, 295, 285],
    ):
        cv2.fillPoly(brows, [land[subset].round().astype("i4")], 255)
    regions["Brows"] = cv2.GaussianBlur(brows, (0, 0), 1.5)[y, x] / 255
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    xx = cv2.GaussianBlur(gx * gx - gy * gy, (0, 0), 1.7)
    yy = cv2.GaussianBlur(2 * gx * gy, (0, 0), 1.7)
    angle = 0.5 * np.arctan2(yy, xx) + np.pi / 2
    flow = np.c_[np.cos(angle[y, x]), np.sin(angle[y, x])]
    sensor = np.array(cam["projection"])[:, :3]
    # Lift the measured photographic direction into the local triangle plane.
    # The third equation enforces a tangent rather than foreshortening a 2D arrow.
    base = flow @ np.linalg.pinv(sensor).T
    axis = np.array(cam["toward_camera"])
    slope = np.sum(base * normals, axis=1) / np.maximum(normals @ axis, 0.18)
    traced = unit(base - slope[:, None] * axis)
    energy = cv2.GaussianBlur(gx * gx + gy * gy, (0, 0), 1.7)
    coherence = np.hypot(xx[y, x], yy[y, x]) / np.maximum(energy[y, x], 1)
    groups = {}
    cams = read(Path(config["baseline_hair"]) / "portrait-cameras.json")
    side_views = {}
    detector = Landmarks()
    try:
        for key, file in (
            ("front-left", "three-quarter"),
            ("front-right", "front-right"),
        ):
            photo = rgb(Path(config["pack"]) / "normalized" / (key + ".png"))
            control = rgb(root / "geometry-control/overcast" / (file + ".png"))
            warp = remap_control((h, w), detector(control)[:468], detector(photo)[:468])
            observed = cv2.remap(photo, *warp, cv2.INTER_LINEAR)
            mono = cv2.cvtColor(observed, cv2.COLOR_RGB2GRAY).astype("f4")
            gx = cv2.Sobel(mono, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(mono, cv2.CV_32F, 0, 1)
            theta = (
                0.5
                * np.arctan2(
                    cv2.GaussianBlur(2 * gx * gy, (0, 0), 1.4),
                    cv2.GaussianBlur(gx * gx - gy * gy, (0, 0), 1.4),
                )
                + np.pi / 2
            )
            viewcam = cams[key]
            depth = mesh.raster(viewcam, (0, 0, w, h))[1]
            vx, vy = project(viewcam, points).round().astype(int).T
            vx = vx.clip(0, w - 1)
            vy = vy.clip(0, h - 1)
            mat = cv2.remap(
                cv2.imread(
                    str(Path(config["baseline_hair"]) / "refs" / (key + "_mask.png")), 0
                ),
                *warp,
                cv2.INTER_LINEAR,
            )
            seen = (
                np.abs(points @ np.array(viewcam["toward_camera"]) - depth[vy, vx])
                < 0.0014
            ) & (mat[vy, vx] < 32)
            side_views[key] = (viewcam, mono, theta, vx, vy, seen)
    finally:
        detector.close()
    for name, region in regions.items():
        if name != "Brows":
            from .photo_ridges import trace

            domain = np.zeros_like(gray, dtype="u1")
            on = sample & (region > 0.09) & (outside[y, x] > 2)
            domain[y[on], x[on]] = 1
            domain = cv2.dilate(
                domain, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            )
            domain[outside < 2] = 0
            direction2 = np.empty((h, w, 2), "f4")
            direction2[..., 0] = np.sign(np.arange(w) - lip_c[0]) * 0.45
            direction2[..., 1] = 1.0
            strands = [
                trace(mesh, cam, gray, angle, domain.astype(bool), direction2, rng)
            ]
            for viewcam, mono, theta, vx, vy, seen in side_views.values():
                allowed = (region > 0.08) & (outside[y, x] > 2) & seen & sample
                support = np.zeros_like(domain)
                support[vy[allowed], vx[allowed]] = 1
                support = cv2.dilate(
                    support, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                )
                strands.append(
                    trace(
                        mesh,
                        viewcam,
                        mono,
                        theta,
                        support.astype(bool),
                        direction2,
                        rng,
                    )
                )
            p, rad, host, bar = (np.concatenate(col) for col in zip(*strands))
            keep = spaced_stubble(
                p[:, 0], p[:, -1], np.ones(len(p), bool), rng, spacing=0.00021, cap=12
            )
            groups[name] = (p[keep], rad[keep], host[keep], bar[keep])
            continue
        chance = region * probability * 0.86
        keep = sample & (rng.random(len(points)) < chance) & (outside[y, x] > 2)
        side = np.sign(points[:, 1] - np.mean(contours["pt_lip_upper_outer_m"][:, 1]))
        direction = np.column_stack(
            (np.zeros(len(ids)), side * 0.88, np.full(len(ids), 0.10))
        )
        direction += rng.normal(0, 0.16, direction.shape)
        expected = unit(
            direction - np.sum(direction * normals, axis=1)[:, None] * normals
        )
        follow = np.clip(coherence, 0, 0.94)
        tangent = unit(
            (1 - follow[:, None]) * expected
            + follow[:, None]
            * traced
            * np.where((traced * expected).sum(1) > 0, 1, -1)[:, None]
        )
        length = rng.uniform(0.0031, 0.0061, len(ids))
        ends = points + tangent * length[:, None]
        chosen = spaced_stubble(
            points, ends, keep, rng, spacing=0.00030, support=chance
        )
        t = np.linspace(0, 1, 7)[None, :, None]
        c = chosen
        line = points[c, None] + length[c, None, None] * (
            t * tangent[c, None] + (0.34 * t - 0.21 * t * t) * normals[c, None]
        )
        root_radius = rng.uniform(31e-6, 45e-6, len(c))
        groups[name] = (
            line,
            root_radius[:, None] * (1 - 0.91 * t[..., 0] ** 0.85),
            ids[c],
            bary[c, 1:],
        )
    groups.update(lid_fibers(root, mesh, cam, contours, rng))
    return groups


def lid_fibers(root, mesh, cam, contours, rng, *, dense_upper=False):
    groups = {}
    # Native upper/lower margins supply the host triangles in the exposed
    # neutral, with tapered lash length at the canthi.
    for upper in (True, False):
        parts = []
        for side in ("l", "r"):
            curve = contours[
                "crv_eyelid_" + ("upper" if upper else "lower") + "_" + side
            ]
            count = (186 if dense_upper else 132) if upper else 62
            f = (np.arange(count) + rng.uniform(0.18, 0.82, count)) / count
            margin = interp_curve(curve, f)
            sign = 1 if side == "l" else -1
            direction = unit(
                np.column_stack(
                    (
                        np.ones(count),
                        sign * (0.18 + 0.48 * f),
                        np.full(count, -0.22 if upper else -0.55),
                    )
                )
            )
            t = np.linspace(0, 1, 7)[None, :, None]
            length = (
                0.0019 + (0.0054 if upper else 0.0020) * np.sin(np.pi * f) ** 0.60
            ) * rng.uniform(0.85, 1.1, count)
            radius = rng.uniform(
                31e-6 if upper else 17e-6, 44e-6 if upper else 26e-6, count
            )[:, None] * (1 - 0.95 * t[..., 0])
            if dense_upper and upper:
                radius *= 1 + 0.78 * (1 - t[..., 0]) ** 2
            probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
            with np.load(root / "poses/blink.npz") as pack:
                closed = dict(pack)
            with np.load(root / "poses/neutral.npz") as pack:
                opened = dict(pack)
            eye_role = "eyeLeft" if side == "l" else "eyeRight"
            topology = np.load(root / "pose-topology.npz")[eye_role]
            pending = np.ones(count, bool)
            # Use the innermost collision-free root in each tarsal column.
            # The captured source margin and DNA's closed fold differ locally.
            for inset in (0.00015, 0.00055, 0.001, 0.00145, 0.00185, 0.00225, 0.00265):
                at = np.flatnonzero(pending)
                if not len(at):
                    break
                start = margin[at].copy()
                start[:, 2] += inset * (1 if upper else -1)
                host, b = bindings(mesh, cam, project(cam, start))
                if (host < 0).any():
                    raise ValueError("Lash margin misses the native face")
                p = np.einsum("ij,ijk->ik", b, mesh.xyz[mesh.tri[host]])
                n = frame(mesh.xyz[mesh.tri[host]])[:, 2]
                arc = p[:, None] + length[at, None, None] * (
                    t * direction[at, None]
                    + (0.64 * t - 0.29 * t * t) * n[:, None]
                    + t * t * np.array([-0.13, 0, 0.54 if upper else -0.25])
                )
                use = np.ones(len(at), bool)
                bind = np.column_stack((b[:, 1:], np.zeros(len(at))))
                for pose in (opened, closed):
                    v = pose["head"]
                    moved = transport(arc, host, bind, mesh.xyz, v, mesh.tri)
                    hit, _ = check(probe, moved, radius[at], host, v, mesh.tri)
                    hit |= globe_hits(
                        probe, pose[eye_role], topology, moved, radius[at]
                    )
                    use &= ~hit.any(1)
                parts.append((arc[use], radius[at][use], host[use], b[use, 1:]))
                pending[at[use]] = False
        groups["UpperLashes" if upper else "LowerLashes"] = tuple(
            np.concatenate(col) for col in zip(*parts)
        )
    return groups


def native_fuzz(root, mesh, probe):
    source = root / "facial-hair/ue-bound/Peachfuzz_M_Thin"
    counts, pos, r, _, _ = read_curves(next(source.glob("*_strands.bin")))
    if not np.all(counts == counts[0]):
        raise ValueError("Expected a fixed-station UE peachfuzz group")
    mount = np.load(root / "facial-hair/mesh/mount.npz")
    line = ((pos - mount["shift"]) @ np.linalg.inv(mount["linear"])).reshape(
        len(counts), -1, 3
    )
    radii = r.reshape(line.shape[:2]) * 0.01
    # Restrict the groom to the displayed native face and exposed neck.
    valid = line[:, 0, 2] > read(root / "lookdev/scan-pbr.json")["neck_z_m"]
    line, radii = line[valid], radii[valid]
    host = probe.query(mesh.xyz, mesh.tri, line[:, :1])[:, 0]
    from ..strand_binding import triangle_feet

    foot, bc = triangle_feet(line[:, 0], mesh.xyz[mesh.tri[host]])
    distance = np.linalg.norm(line[:, 0] - foot, axis=1)
    use = distance < 0.0018
    return (
        line[use] - line[use, :1] + foot[use, None],
        radii[use],
        host[use],
        bc[use, 1:],
    )


def build(config, root):
    root = Path(root)
    with np.load(root / "lookdev/surface.npz") as g:
        mesh = Mesh(g["xyz"], g["triangles"])
    rng = np.random.default_rng(4028)
    groups = photo_groups(config, root, mesh, rng)
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    groups["Peachfuzz"] = native_fuzz(root, mesh, probe)
    qualify_groups(root, mesh, groups, probe)


def qualify_groups(root, mesh, groups, probe, *, head=None):
    dst = root / "facial-hair"
    dst.mkdir(exist_ok=True)
    labels = ("neutral", "speech", "blink", "head-turn-35", "jaw-open")
    poses = {}
    eyes = {}
    head = root if head is None else Path(head)
    topology = np.load(head / "pose-topology.npz")
    for label in labels:
        with np.load(head / "poses" / (label + ".npz")) as data:
            poses[label] = data["head"]
            eyes[label] = {k: data[k] for k in ("eyeLeft", "eyeRight")}
    data = {}
    report = {}
    for name, (p, r, host, bc) in groups.items():
        p = np.asarray(p, "f4")
        r = np.asarray(r, "f4")
        host = np.asarray(host, "i4")
        bind = np.column_stack((bc, np.zeros(len(bc)))).astype("f4")
        # Remove isolated fibers whose swept volume violates a native pose.
        # Never count the reduced set until independently probing its clearance.
        eligible = np.ones(len(p), bool)
        for label, v in poses.items():
            at = np.flatnonzero(eligible)
            if not len(at):
                break
            moved = transport(p[at], host[at], bind[at], mesh.xyz, v, mesh.tri)
            hit, _ = check(probe, moved, r[at], host[at], v, mesh.tri)
            if name.lower().endswith("lashes"):
                for role, globe in eyes[label].items():
                    hit |= globe_hits(probe, globe, topology[role], moved, r[at])
            eligible[at[hit.any(1)]] = False
        n = len(p)
        p, r, host, bind = (a[eligible] for a in (p, r, host, bind))
        if not len(p):
            raise ValueError(name + " has no collision-free strands")
        checks = {}
        for label, v in poses.items():
            moved = transport(p, host, bind, mesh.xyz, v, mesh.tri)
            _, stats = check(probe, moved, r, host, v, mesh.tri)
            if name.lower().endswith("lashes"):
                stats["globe_contacts"] = sum(
                    int(globe_hits(probe, globe, topology[role], moved, r).sum())
                    for role, globe in eyes[label].items()
                )
            err = np.linalg.norm(moved[:, 0] - rooted(v, mesh.tri, host, bind), axis=1)
            stats["detached_roots"] = int((err > 1e-6).sum())
            if (
                stats["detached_roots"]
                or stats["affected_strands"]
                or stats.get("globe_contacts", 0)
            ):
                raise ValueError((label, name, stats))
            checks[label] = stats
        for suffix, array in (
            ("", p),
            ("_radius", r),
            ("_host", host),
            ("_bind", bind),
        ):
            data[name + suffix] = array.astype("i4" if suffix == "_host" else "f4")
        report[name] = dict(seeded=n, qualified=len(p), poses=checks)
    np.savez_compressed(dst / "attachment.npz", **data)
    save(dst / "verification.json", report)
    if head == root:
        export_lines(root)


def export_lines(root):
    from ..strand_lss import LineAsset

    root = Path(root)
    dst = root / "facial-hair"
    with np.load(dst / "attachment.npz") as f:
        data = dict(f)
    with np.load(root / "lookdev/surface.npz") as g:
        uv = g["uv"]
    asset = LineAsset()
    for key in tuple(data):
        if not key.endswith("_host"):
            continue
        name = key[:-5]
        host = data[key]
        bind = data[name + "_bind"]
        b = np.column_stack((1 - bind[:, :2].sum(1), bind[:, :2]))
        data[name + "_uv"] = np.einsum("ij,ijk->ik", b, uv[host])
        asset.group(
            name,
            data,
            None,
            portable=True,
            first_strand=0,
            material_ids=np.full(len(host), int(name == "Peachfuzz")),
        )
    asset.save(dst / "facial-hair.glb")
