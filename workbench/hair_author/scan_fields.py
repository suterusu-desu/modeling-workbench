"""Author the measured fields for a carved scan on its native DNA head."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import density
from .cameras import load_photo
from .fields import gabor_field, parting_ridge, save_json, visualize_field
from .geometry import FIT_VIEWS, digest


def prepare(folder, pack):
    folder, pack = map(Path, (folder, pack))
    evidence = json.loads((folder / "registration.json").read_text())
    carve = json.loads((folder / "carve.json").read_text())
    floor = Path(evidence["floor"])
    if (
        digest(folder / "hair-volume-v2.glb") != carve["shell_sha256"]
        or digest(floor / "veteran_head.dna") != evidence["inputs"]["dna"]
    ):
        raise ValueError("Registered donor or native head changed")
    views = (*FIT_VIEWS, "front-left", "front-right")
    cameras = json.loads((folder / "cameras.json").read_text())
    cameras["face"] = cameras["front"]
    references = {}
    for name in views:
        stem = "front" if name == "face" else name
        file = pack / "normalized" / (stem + ".png")
        if digest(file) != carve["photos"][stem]:
            raise ValueError("Registered photograph changed: " + stem)
        references[name] = str(file)
        rgb = load_photo(file)
        mask = np.asarray(Image.open(folder / "refs" / (stem + "_mask.png"))) > 127
        if name != stem:
            Image.fromarray(mask.astype("u1") * 255).save(
                folder / "refs" / (name + "_mask.png")
            )
        cam = cameras[name]
        theta, conf = gabor_field(rgb, mask, cam["head_window"]["width"])
        np.save(folder / "refs" / (name + "_orientation.npy"), theta)
        np.save(folder / "refs" / (name + "_confidence.npy"), conf)
        visualize_field(rgb, mask, theta, conf, cam["head_window"]).save(
            folder / ("ref-orientation-" + stem + ".png")
        )
    references["front"] = references["face"]
    save_json(folder / "cameras.json", cameras)
    poses = {}
    for label, source in (
        ("head-turn-35", "head-turn-35"),
        ("speech-frame", "speech"),
        ("blink", "blink"),
    ):
        with np.load(floor / "poses" / (source + ".npz")) as archive:
            poses[label + "_head"] = archive["head"]
    np.savez(folder / "native-poses.npz", **poses)
    config = dict(
        rest=str(floor / "lookdev/surface.npz"),
        dna=str(floor / "veteran_head.dna"),
        volume=str(folder / "hair-volume-v2.glb"),
        native_poses=str(folder / "native-poses.npz"),
        floor=str(floor),
        references=references,
        training_views=list(views),
        macro_lock_count=72,
        scan_carve=str(folder / "carve.json"),
    )
    previous = folder / "case.json"
    if previous.exists():
        retained = json.loads(previous.read_text(encoding="utf8"))
        for key in ("groom_contract",):
            if key in retained:
                config[key] = retained[key]
    save_json(folder / "case.json", config)
    parting_ridge(folder)
    density.bake(folder, render_overlays=False)
    return config


def contract(folder, template):
    """Retain the authored simulation / LOD settings; fit a capsule inside this head."""
    from ..strand_binding import Surface
    from ..strand_lss import yup

    folder = Path(folder)
    cfg = json.loads((folder / "case.json").read_text())
    floor = Path(cfg["floor"])
    settings = json.loads(Path(template).read_text())
    with np.load(cfg["rest"]) as g, np.load(floor / "scan-landmarks.npz") as lm:
        eyes = np.stack(
            [lm[k].reshape(-1, 3).mean(0) for k in ("crv_iris_r", "crv_iris_l")]
        )
        span = np.linalg.norm(eyes[0] - eyes[1])
        z = eyes[:, 2].mean() + span * 0.49
        v = g["xyz"]
        section = v[abs(v[:, 2] - z) < span * 0.1]
        low, high = np.quantile(section[:, 0], [0.025, 0.975])
        endpoints = np.array(
            [[x, eyes[:, 1].mean(), z] for x in np.linspace(low, high, 6)[2:4]]
        )
        samples = np.linspace(*endpoints, 65)
        surface = Surface(v, g["triangles"])
        ids, feet, _ = surface.nearest(samples)
        delta = samples - feet
        if np.any((delta * surface.normals[ids]).sum(1) >= 0):
            raise ValueError("Simulation capsule axis lies outside the native cranium")
        radius = float(np.linalg.norm(delta, axis=1).min() * 0.92)
    spec = {
        "dnaSHA256": digest(cfg["dna"]),
        "lod": settings["lod"],
        "simulation": settings["simulation"],
        "collisionCapsules": [
            dict(
                joint="head",
                space="neutral mesh Y-up metres; apply joint skinning matrix",
                a=yup(endpoints[0]).tolist(),
                b=yup(endpoints[1]).tolist(),
                radius_m=radius,
            )
        ],
    }
    path = folder / "groom-contract.json"
    save_json(path, spec)
    cfg["groom_contract"] = str(path)
    save_json(folder / "case.json", cfg)
    return spec


def run_stage(folder, stage, case):
    from .native_editor import build_blend, verify_blend

    if stage == "ingest":
        return prepare(folder, Path(case["references"]["face"]).parent.parent)
    if stage == "decompose":
        from .decomposition import decompose

        if not (folder / "locks.json").exists():
            decompose(folder)
        return build_blend(folder)
    if stage == "inspect":
        from .scan_review import guides

        return {"reopen": verify_blend(folder), "guide_review": str(guides(folder))}
    if stage in ("fit", "refine"):
        from .scan_guides import finish

        result = finish(folder, active=True)
        build_blend(folder)
        return result
    if stage == "synthesize":
        from .synthesis import synthesize

        proof = json.loads((folder / "guide-measurement.json").read_text())
        geom = proof["geometry"]
        if (
            proof["locks_sha256"] != digest(folder / "locks.json")
            or geom["detached_roots"]
            or any(any(geom[key].values()) for key in ("core", "editable_cubic"))
            or geom["profiles"]["crossings_after"]
            or geom["profiles"]["interior_vertices"]
            or proof["curvature"]["abrupt_turns"]
            or proof["forehead"]["bands"]
        ):
            raise ValueError(
                "Scan guides have open attachment, clearance, curvature or forehead checks"
            )
        from .scan_guides import posed_guides

        moving = posed_guides(folder)
        if any(
            row["detached_roots"] or row["affected_guides"]
            for row in moving["poses"].values()
        ):
            raise ValueError(
                "Native pose contacts must be repaired before strand synthesis"
            )
        return synthesize(folder)
    if stage == "export":
        from .export import export

        return export(folder)
    if stage == "render":
        from ..trials import run_native
        from .export import qualified_inputs
        from .appearance import portrait_optics
        from .portrait_cameras import prepare as fit_portrait_cameras

        qualified_inputs(folder)
        fit_portrait_cameras(folder)
        for light in ("overcast", "raking"):
            run_native(
                None,
                "from workbench.hair_author.scan_photography import render; render(sys.argv[-2],sys.argv[-1])",
                [folder, light],
                threads=8,
                timeout=3600,
                progress_dir=folder / light,
                stall_timeout=240,
            )
        optics = portrait_optics(folder)
        save_json(folder / "portrait-optics.json", optics)
        from .scan_review import final

        return {"optics": optics, "review": str(final(folder))}
    raise ValueError("Unknown scan hair stage: " + stage)
