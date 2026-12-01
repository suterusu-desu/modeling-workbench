"""Build native scalp locks from external cage relief and registered photographic flow."""

from pathlib import Path
import numpy as np
from ..strand_binding import unit


def scalp(root, count=186, strands=58100, *, coverage=None):
    from ..tripo_workflow import packs
    from .projection import Mesh
    from scipy.spatial import cKDTree
    from ..strand_binding import triangle_feet
    from .finalist_relief import photographed_flow, ridges

    root = Path(root)
    cfg = packs.read(root / "case.json")
    dst = root / "ridge"
    dst.mkdir(exist_ok=True)
    floor = Path(cfg["floor"])
    src = Path(cfg["bakeoff"])
    rng = np.random.default_rng(4182)
    with np.load(floor / "lookdev/surface.npz") as s:
        mesh = Mesh(s["xyz"], s["triangles"])
    with np.load(src / "cage/carved/geometry.npz") as f:
        xyz, tri = f["hair_xyz"], f["hair_tri"]
    center = np.array([-0.027, 0, 0.146])
    skin, peaks, relief = ridges(xyz[::3], center)
    axes, confidence = photographed_flow(root, src, Path(cfg["pack"]), xyz, tri, skin)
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
    guide, angle, rear = trace(
        skin,
        peaks,
        axes,
        confidence,
        center,
        lm,
        count,
        rng,
        packs.read(root / "studio-cameras.json"),
        src,
        coverage=coverage,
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
    guide_arc = np.c_[
        np.zeros(count),
        np.cumsum(np.linalg.norm(np.diff(guide, axis=1), axis=2), axis=1),
    ]
    width = rng.uniform(-0.008, 0.008, (count, 16))
    depth = rng.normal(0, 0.0018, (count, 16))
    subphase = rng.uniform(-0.26, 0.26, (count, 16))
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
        stop = np.maximum(start + 0.10, stop)
        station = start[:, None] + (stop - start)[:, None] * u
        axis = interpolate(guide[lock], station)
        rad = unit(axis - center)
        forward = unit(np.gradient(axis, axis=1))
        tangent = unit(np.cross(rad, forward))
        sub = rng.integers(0, 16, n)
        bundle = (
            width[lock, sub, None, None] * tangent + depth[lock, sub, None, None] * rad
        )
        stray = (
            rng.normal(0, 0.00086, (n, 1, 1)) * tangent
            + rng.normal(0, 0.00053, (n, 1, 1)) * rad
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
        data[name + "_radius"] = (r * (1 if name == "HairMain" else 0.73)).astype("f4")
        recs[name] = {"strands": n, "flyaways": int(fly.sum())}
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
            crest_samples=len(peaks),
            crest_median_mm=float(np.median(relief) * 1000),
            photo_views=5,
            flow_support_fraction=float(np.mean(confidence > 0.25)),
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
    geom = graph.place(geom, scale(vec("clump"), 0.79))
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
