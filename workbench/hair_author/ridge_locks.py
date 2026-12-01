"""Build native scalp locks from external cage relief and registered photographic flow."""

from pathlib import Path
import numpy as np
from ..strand_binding import unit


def sweeping_guides(cfg, cameras, landmarks, rng):
    """Seat photographed fringe ribbons on the existing five-view relief guides."""
    from scipy.interpolate import CubicSpline
    from .finalist_locks import triangulate
    from ..tripo_workflow import packs

    ridge = Path(cfg["previous"]) / "ridge"
    baseline = packs.read(ridge / "construction.json")
    if baseline["cage_sha256"] != cfg["cage_sha"]:
        raise ValueError("Guide and photographic cage differ")
    with np.load(ridge / "guides.npz") as old:
        lines, angles = list(old["points"]), list(old["angle"])
    from scipy.ndimage import gaussian_filter1d

    lines = [gaussian_filter1d(line, 1.7, axis=0, mode="nearest") for line in lines]
    u = np.linspace(0, 1, len(lines[0]))
    traced = []
    for trace in packs.read(cfg["lock_traces"]):
        path = triangulate(cameras, trace["views"])
        arc = np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
        axis = CubicSpline(arc / arc[-1], path, bc_type="natural")(u)
        # In the profile projection the long forelock passes ahead of the pinna.
        # Lateral curtains instead sweep behind it. Keep a whole lock on one side.
        helix = landmarks[
            "ear_outer_helix_r" if axis[-1, 1] < 0 else "crv_ear_outer_helix_l"
        ]
        bottom, top = helix[:, 2].min(), helix[:, 2].max()

        def fade(x):
            x = np.clip(x, 0, 1)
            return x * x * (3 - 2 * x)

        z = axis[:, 2]
        pinna = fade((z - bottom + 0.014) / 0.012) * fade((top + 0.019 - z) / 0.017)
        if trace["over_forehead"]:
            axis[:, 0] += np.maximum(0, helix[:, 0].max() + 0.008 - axis[:, 0]) * pinna
        else:
            axis[:, 0] -= np.maximum(0, axis[:, 0] - helix[:, 0].min() + 0.006) * pinna
        radial = unit(axis - [-0.027, 0.0, 0.146])
        across = unit(np.cross(radial, unit(np.gradient(axis, axis=0))))
        if trace["over_forehead"]:
            traced.append(axis)
        for spread in np.linspace(-1, 1, 5):
            lines.append(
                axis
                + across * spread * (0.006 + 0.003 * u[:, None])
                + radial * rng.uniform(0.0, 0.003)
            )
            angles.append(np.arctan2(radial[0, 1], radial[0, 0]))
    # A shell ridge can turn back into the lifted part. Check only the visible
    # leading arc inside the marked part, then substitute the measured fringe.
    from .projection import project

    cam = cameras["front"]
    lo, hi = np.asarray(cfg["part_window"])
    repaired = []
    for i in range(baseline["locks"]):
        line = lines[i]
        xy = project(cam, line[:15])
        if not ((xy[0] >= lo) & (xy[0] <= hi)).all():
            continue
        travel = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        if travel < 1.53 * max(1.0, np.linalg.norm(xy[-1] - xy[0])):
            continue
        template = min(traced, key=lambda path: np.linalg.norm(line[0] - path[0]))
        if np.linalg.norm(template[0] - line[0]) > 0.041:
            continue
        delta = line[0] - template[0]
        lines[i] = template + delta[None, :] * (1 - 0.65 * u[:, None])
        repaired.append(i)
    baseline = dict(baseline, repaired_part_guides=repaired)
    return np.array(lines), np.array(angles), baseline


def scalp(root, count=186, strands=58100, *, coverage=None):
    from ..tripo_workflow import packs
    from .projection import Mesh
    from scipy.spatial import cKDTree
    from ..strand_binding import triangle_feet
    from .finalist_relief import photographed_flow, ridges

    root = Path(root)
    cfg = packs.read(root / "case.json")
    if cfg.get("groom_profile") == "damp-ribbons":
        from .damp_ribbons import author

        if coverage is not None:
            raise ValueError("Build the ribbon undercoat with its measured cage guides")
        return author(root)
    dst = root / "ridge"
    dst.mkdir(exist_ok=True)
    floor = Path(cfg["floor"])
    src = Path(cfg["bakeoff"])
    rng = np.random.default_rng(4182)
    with np.load(floor / "lookdev/surface.npz") as s:
        mesh = Mesh(s["xyz"], s["triangles"])
    damp = cfg.get("polish_profile") == "damp-sweep"
    center = np.array([-0.027, 0, 0.146])

    from .ridge_field import trace

    lm = np.load(floor / "scan-landmarks.npz")
    faces = mesh.xyz[mesh.tri]
    centroids = faces.mean(1)
    nx = unit(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]))
    ray = unit(centroids - center)
    yaw = np.arctan2(ray[:, 1], ray[:, 0])
    hairline = 0.048 + 0.126 * np.clip((np.cos(yaw) + 0.40) / 1.32, 0, 1)
    allowed = (
        (centroids[:, 2] > hairline)
        & ((nx * ray).sum(1) > 0.02)
        & (np.abs(centroids[:, 1]) < 0.108)
    )
    for k in ["crv_ear_outer_helix_l", "ear_outer_helix_r"]:
        ear = lm[k]
        lo, hi = ear.min(0), ear.max(0)
        allowed &= ~(
            (centroids[:, 1] * ear[:, 1].mean() > 0)
            & (centroids[:, 0] > lo[0] - 0.003)
            & (centroids[:, 0] < hi[0] + 0.003)
            & (centroids[:, 2] < hi[2] + 0.005)
        )
    scalp_ids = np.flatnonzero(allowed)
    scalp_tree = cKDTree(centroids[scalp_ids])
    cameras = packs.read(root / "studio-cameras.json")
    if damp:
        if coverage is not None:
            raise ValueError("The saved guides already contain the coverage pass")
        guide, angle, baseline = sweeping_guides(cfg, cameras, lm, rng)
        rear = np.clip((0.6 - np.cos(angle)) / 1.6, 0, 1)
        count = len(guide)
        strands = baseline["groups"]["HairMain"]["strands"]
        evidence = {
            k: baseline[k]
            for k in ("crest_samples", "crest_median_mm", "flow_support_fraction")
        }
    else:
        with np.load(src / "cage/carved/geometry.npz") as f:
            xyz, tri = f["hair_xyz"], f["hair_tri"]
        skin, peaks, relief = ridges(xyz[::3], center)
        axes, confidence = photographed_flow(
            root, src, Path(cfg["pack"]), xyz, tri, skin
        )
        guide, angle, rear = trace(
            skin,
            peaks,
            axes,
            confidence,
            center,
            lm,
            count,
            rng,
            cameras,
            src,
            coverage=coverage,
        )
        evidence = dict(
            crest_samples=len(peaks),
            crest_median_mm=float(np.median(relief) * 1000),
            flow_support_fraction=float(np.mean(confidence > 0.25)),
        )
    if coverage is not None:
        guide -= unit(guide - center) * 0.004
    u = np.linspace(0, 1, 30)[None, :]
    data = {}
    recs = {}

    def interpolate(curves, u):
        ix = np.clip(u * 29, 0, 29)
        lo = np.minimum(28, ix.astype(int))
        a = (ix - lo)[:, :, None]
        row = np.arange(len(curves))[:, None]
        return curves[row, lo] * (1 - a) + curves[row, lo + 1] * a

    az = 3 * np.sin(angle) + 8 * angle + rng.normal(0, 0.38, count)
    wave = 0.055 + 0.008 * np.cos(3 * angle) + rng.uniform(-0.003, 0.003, count)
    amp = rng.uniform(0.0038, 0.0074, count)
    bundles = 28 if damp else 16
    if damp:
        nape = (rear > 0.62) & (guide[:, -1, 2] < center[2])
        wave = np.where(
            nape, rng.uniform(0.06, 0.09, count), rng.uniform(0.09, 0.14, count)
        )
        amp = rng.uniform(0.0013, 0.0053, count)
        convergence = rng.uniform(0.88, 0.95, (count, bundles))
        end = rng.uniform(0.69, 1.0, (count, bundles))
        tip_side = rng.normal(0, 0.0039, (count, bundles))
        tip_out = rng.uniform(-0.0018, 0.0028, (count, bundles))
    guide_arc = np.c_[
        np.zeros(count),
        np.cumsum(np.linalg.norm(np.diff(guide, axis=1), axis=2), axis=1),
    ]
    width = rng.uniform(-0.008, 0.008, (count, bundles))
    depth = rng.normal(0, 0.0018, (count, bundles))
    subphase = rng.uniform(-0.26, 0.26, (count, bundles))
    for name, n in [
        ("HairMain", strands),
        ("BabyHairFront", 2300),
        ("BabyHairBack", 1050),
    ]:
        if coverage is not None and name != "HairMain":
            continue
        lock = rng.integers(0, count, n)
        if name != "HairMain":
            allowed = np.where(
                (rear < 0.45) if name.endswith("Front") else (rear > 0.55)
            )[0]
            lock = rng.choice(allowed, n)
        start = rng.uniform(0, 0.76, n) ** 1.45
        if name != "HairMain":
            start = rng.uniform(0.55, 0.82, n)
        stop = np.minimum(1, rng.uniform(0.79, 1.13, n))
        if damp:
            sub = rng.integers(0, bundles, n)
            if name == "HairMain":
                start = 0.66 * rng.beta(0.68, 3.2, n)
            stop = np.clip(end[lock, sub] + rng.normal(0, 0.021, n), 0.68, 1.0)
        stop = np.minimum(1.0, np.maximum(start + 0.10, stop))
        station = start[:, None] + (stop - start)[:, None] * u
        axis = interpolate(guide[lock], station)
        rad = unit(axis - center)
        forward = unit(np.gradient(axis, axis=1))
        tangent = unit(np.cross(rad, forward))
        if not damp:
            sub = rng.integers(0, bundles, n)
        bundle = (
            width[lock, sub, None, None] * tangent + depth[lock, sub, None, None] * rad
        )
        stray = (
            rng.normal(0, 0.00023 if damp else 0.00086, (n, 1, 1)) * tangent
            + rng.normal(0, 0.00018 if damp else 0.00053, (n, 1, 1)) * rad
        )
        offset = bundle + stray
        # Radial rays at the nape also intersect the shoulders. Only the external
        # cranial skin may supply follicles. Find feet on actual native triangles.
        query = axis[:, 0] + offset[:, 0]
        _, near = scalp_tree.query(query, k=9)
        near = scalp_ids[near]
        feet, bar = triangle_feet(np.repeat(query, 9, axis=0), faces[near.ravel()])
        feet = feet.reshape(-1, 9, 3)
        bar = bar.reshape(-1, 9, 3)
        j = np.argmin(np.linalg.norm(feet - query[:, None], axis=2), axis=1)
        row = np.arange(n)
        roots = feet[row, j]
        host = near[row, j]
        b = bar[row, j]
        nrm = unit(
            np.cross(
                mesh.xyz[mesh.tri[host, 1]] - mesh.xyz[mesh.tri[host, 0]],
                mesh.xyz[mesh.tri[host, 2]] - mesh.xyz[mesh.tri[host, 0]],
            )
        )
        base = axis + offset
        entry = roots - base[:, 0]
        base += entry[:, None] * np.exp(-u[:, :, None] * 10)
        base[:, 1] += nrm * 0.0007
        smooth = u * u * (3 - 2 * u)
        clump = -(0.70 * bundle + stray) * smooth[:, :, None]
        if damp:
            clump = (
                -(convergence[lock, sub, None, None] * bundle + 0.93 * stray)
                * smooth[:, :, None]
            )
        if damp:
            # Converge to individual terminal tendrils, not a single macro-lock tip.
            rail = (
                tip_side[lock, sub, None, None] * tangent
                + tip_out[lock, sub, None, None] * rad
            )
            clump += rail * smooth[:, :, None]
        # Root-local arc would offset the phase independently for every shaft
        # partway down the same wave, turning a common crest into diffuse fuzz.
        arc = interpolate(guide_arc[lock, :, None], station)[:, :, 0]
        phase = (
            az[lock, None] + subphase[lock, sub, None] + rng.normal(0, 0.055, (n, 1))
        )
        ph = phase + 2 * np.pi * arc / wave[lock, None]
        fly = rng.random(n) < 0.04
        for suffix, value in {
            "": base,
            "_clump": clump,
            "_side": tangent,
            "_out": rad,
            "_phase": ph,
            "_amplitude": amp[lock, None] * np.sqrt(u),
            "_nape": rear[lock, None] * np.clip((u - 0.65) / 0.35, 0, 1) ** 2 * 0.006,
            "_wisp": fly[:, None] * u**1.4,
        }.items():
            data[name + suffix] = value.astype("f4")
        data[name + "_host"] = host.astype("i4")
        data[name + "_bind"] = np.c_[b[:, 1:], np.zeros(n)].astype("f4")
        data[name + "_lock"] = lock.astype("i4")
        r = rng.uniform(29e-6, 44e-6, (n, 1)) * (1 - 0.945 * u**1.55)
        if damp:
            tip = rng.uniform(0.20, 0.30, (n, 1))
            r = r[:, :1] * (1 - (1 - tip) * u**1.45)
        data[name + "_radius"] = (r * (1 if name == "HairMain" else 0.73)).astype("f4")
        recs[name] = {"strands": n, "flyaways": int(fly.sum())}
        if damp and name == "HairMain":
            from .scalp_coverage import undercoat

            size = n // 4
            seated, h, bc, labels = undercoat(
                mesh, faces, scalp_ids, center, guide, cameras, src, rng, size
            )
            data[name][:size] = seated
            for k in ("_amplitude", "_clump", "_wisp", "_nape"):
                data[name + k][:size] = 0
            data[name + "_host"][:size] = h
            data[name + "_bind"][:size] = np.c_[bc[:, 1:], np.zeros(size)]
            data[name + "_lock"][:size] = labels
            recs[name]["undercoat"] = size
            recs[name]["flyaways"] = int(fly[size:].sum())
    if coverage is not None:
        baseline = packs.read(coverage / "construction.json")
        with np.load(coverage / "input.npz") as old:
            data["HairMain_lock"] += baseline["locks"]
            data = {
                k: np.concatenate((old[k], data[k])) if k in data else old[k]
                for k in old.files
            }
        with np.load(coverage / "guides.npz") as old:
            guide = np.concatenate([old["points"], guide])
            angle = np.r_[old["angle"], angle]
        count += baseline["locks"]
        for k, g in baseline["groups"].items():
            recs[k] = {
                field: val + recs.get(k, {}).get(field, 0) for field, val in g.items()
            }
    np.savez(dst / "input.npz", **data)
    np.savez(dst / "guides.npz", points=guide, angle=angle)
    packs.write(
        dst / "construction.json",
        dict(
            locks=count,
            stations=30,
            groups=recs,
            **evidence,
            sub_bundles=bundles,
            **(
                {"repaired_part_guides": baseline["repaired_part_guides"]}
                if damp
                else {}
            ),
            tip_convergence=[0.88, 0.95] if damp else [0.553, 0.553],
            photo_views=5,
            cage_sha256=cfg["cage_sha"],
            wave_m=[float(wave.min()), float(wave.max())],
        ),
    )


def evaluate(root):
    import bpy
    from ..strand_blender_nodes import GroomNodes, curve_object, attribute
    from ..strand_binding import GROUPS

    root = Path(root)
    dst = root / "ridge"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    mat = bpy.data.materials.new("Ridge fibres")
    graph = GroomNodes()
    graph.tree.name = "Cage crests and photographic locks"
    geom = graph.src
    attr = lambda k: graph.named(k, "FLOAT")
    vec = lambda k: graph.named(k, "FLOAT_VECTOR")
    calc = graph.math
    scale = lambda a, b: graph.vec("SCALE", a, b)
    add = lambda a, b: graph.vec("ADD", a, b)
    graph.section("Attract shafts to the native ridge", 0)
    import json

    damp = (
        json.loads((root / "case.json").read_text()).get("polish_profile")
        == "damp-sweep"
    )
    geom = graph.place(geom, vec("clump") if damp else scale(vec("clump"), 0.79))
    graph.section("Arc-length S wave and lock twist", 600)
    phase = attr("phase")
    side = vec("side")
    out = vec("out")
    wave = add(
        scale(side, calc("SINE", phase)),
        scale(out, calc("MULTIPLY", 0.43, calc("COSINE", phase))),
    )
    geom = graph.place(geom, scale(wave, attr("amplitude")))
    graph.section("Turn separated nape tips outward", 1280)
    nape = add(out, scale(side, calc("SINE", calc("MULTIPLY", phase, 1.8))))
    geom = graph.place(geom, scale(nape, attr("nape")))
    graph.section("Lift sparse flyaway ends", 1920)
    drift = calc(
        "ADD",
        0.004,
        calc("MULTIPLY", 0.005, calc("SINE", calc("MULTIPLY", phase, 0.5))),
    )
    wisp = add(
        scale(out, drift), scale(side, calc("MULTIPLY", 0.005, calc("COSINE", phase)))
    )
    geom = graph.place(geom, scale(wisp, attr("wisp")))
    graph.frame = None
    graph.link(graph.node("NodeGroupOutput", "Polished shafts"), 0, geom)
    graph.layout()
    data = {}
    with np.load(dst / "input.npz") as source:
        for name in GROUPS[:-1]:
            pos = source[name]
            obj = curve_object(name, pos, source[name + "_radius"], mat)
            for k in ("clump", "side", "out", "phase", "amplitude", "nape", "wisp"):
                attribute(
                    obj.data,
                    k,
                    "POINT",
                    "FLOAT_VECTOR" if k in ("clump", "side", "out") else "FLOAT",
                    source[name + "_" + k],
                )
            mod = obj.modifiers.new("Ridge lock polish", "NODES")
            mod.node_group = graph.tree
            bpy.context.view_layer.update()
            evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            points = np.empty_like(pos)
            evaluated.position_data.foreach_get("vector", points.ravel())
            if not np.allclose(points[:, 0], pos[:, 0], atol=1e-7):
                raise ValueError("Node stack moved the follicles")
            data[name] = points
            for suffix in ("_host", "_bind", "_radius", "_lock"):
                data[name + suffix] = source[name + suffix]
    bpy.ops.wm.save_as_mainfile(filepath=str(dst / "ridge-locks.blend"), compress=True)
    np.savez(dst / "evaluated.npz", **data)
