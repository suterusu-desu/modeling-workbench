"""Native-size photographs, coverage measurements and full-head interchange receipts."""

import html
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..strand_binding import unit
from ..strand_lss import json_file
from ..trials import fingerprint
from .registration import read
from .review import compare, load, rgba_over_gray, strip
from .volume import boundary, head_mesh, solid, sources


def crossing_depth(a, b, c, d, normal):
    """Where both finite shafts cross in their common tangent plane, measure over/under in metres."""
    u, v, r = b - a, d - c, c - a

    def oriented(p, q):
        return np.sum(np.cross(p, q) * normal, axis=-1)

    det = oriented(u, v)
    usable = abs(det) > 1e-11
    divisor = np.where(usable, det, 1.0)
    s = oriented(r, v) / divisor
    t = oriented(r, u) / divisor
    inside = usable & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    depth = ((a + s[:, None] * u - c - t[:, None] * v) * normal).sum(1)
    return inside, depth


def sections(root):
    with np.load(root / "families.npz") as source, np.load(root / "bound.npz") as data:
        guide = source["meso"]
        radial = source["radial_center"]
        paths = data["DampRibbons"]
        families = data["DampRibbons_lock"]
        widths, thickness, observed = [], [], []
        j = round(0.68 * (guide.shape[1] - 1))
        for i, line in enumerate(guide):
            c = line[j]
            tangent = unit(line[j + 1] - line[j - 1])
            transverse = unit(np.cross(c - radial, tangent))
            normal = unit(np.cross(tangent, transverse))
            p = paths[families == i]
            heights = (p - c) @ tangent
            spans = (heights[:, :-1] <= 0) & (heights[:, 1:] >= 0)
            rows = np.flatnonzero(spans.any(1))
            if len(rows) < 4:
                continue
            k = np.argmin(
                np.where(spans[rows], abs(np.arange(p.shape[1] - 1) - j), 1e4), axis=1
            )
            t = -heights[rows, k] / np.maximum(
                heights[rows, k + 1] - heights[rows, k], 1e-12
            )
            section = p[rows, k] + t[:, None] * (p[rows, k + 1] - p[rows, k])
            widths.append(np.ptp(np.percentile(section @ transverse, [5, 95])) * 1000)
            thickness.append(np.ptp(np.percentile(section @ normal, [5, 95])) * 1000)
            observed.append(i)
        a, b = guide[:, 5:-4].reshape(-1, 3), guide[:, 6:-3].reshape(-1, 3)
        mid = (a + b) / 2
        owner = np.repeat(np.arange(len(guide)), guide.shape[1] - 9)
        angle_axis = unit(b - a)
        pairs = cKDTree(mid).query_pairs(0.007, output_type="ndarray")
        x, y = pairs.T
        dots = abs(np.sum(angle_axis[x] * angle_axis[y], axis=1))
        angles = np.rad2deg(np.arccos(dots.clip(0, 1)))
        keep = (owner[x] != owner[y]) & (angles >= 20) & (angles <= 50)
        x, y, angles = x[keep], y[keep], angles[keep]
        crosses, depth = crossing_depth(
            a[x], b[x], a[y], b[y], unit(0.5 * (mid[x] + mid[y]) - radial)
        )
        gaps = (
            abs(depth) * 1000
            - (source["width"][owner[x]] + source["width"][owner[y]]) * 500
        )
        open_pairs = crosses & (gaps > 0.20) & (gaps < 4)
        return {
            "measured_meso_families": len(observed),
            "plane_at_fraction": 0.68,
            "section_width_metric": "5th–95th percentile of final damp shaft crossings in a transverse plane",
            "width_p10_median_p90_mm": np.percentile(widths, [10, 50, 90]).tolist(),
            "width_in_design_range": int(
                np.count_nonzero((np.array(widths) >= 1.5) & (np.array(widths) <= 4))
            ),
            "thickness_p10_median_p90_mm": np.percentile(
                thickness, [10, 50, 90]
            ).tolist(),
            "distinct_nearby_crossing_pairs_20_50_deg": len(
                np.unique(
                    np.sort(
                        np.column_stack((owner[x[open_pairs]], owner[y[open_pairs]])),
                        axis=1,
                    ),
                    axis=0,
                )
            ),
            "gap_measure": "Depth at an interior crossing in the local scalp tangent plane, less both designed shoulder radii. Recessed undercoat opacity is measured independently.",
            "shoulder_gap_p10_median_p90_mm": np.percentile(
                gaps[open_pairs], [10, 50, 90]
            ).tolist()
            if open_pairs.any()
            else [],
        }


def native_domains(head, signed, cam, radial):
    w, h = cam["size"]
    y, x = np.mgrid[:h, :w]
    ids, bary, pts = head.image_points(cam, np.column_stack((x.ravel(), y.ravel())))
    good = ids >= 0
    signed_at_hit = np.sum(signed[head.tri[ids]] * bary, axis=1)
    outward = ((pts - radial) * head.normal[ids]).sum(1) > 0.012
    base = good & (signed_at_hit > 0) & outward
    return {
        k: m.reshape(h, w)
        for k, m in {
            "scalp": base,
            "crown": base & (pts[:, 2] > head.xyz[:, 2].max() - 0.035),
            "nape": base & (pts[:, 0] < radial[0] - 0.02) & (pts[:, 2] < radial[2]),
        }.items()
    }


def publish(root):
    root = Path(root)
    cfg, cameras = sources(root)
    head, _ = head_mesh(cfg)
    scene_hash = fingerprint(root / "full-head.blend")
    visibility = read(root / "optical-visibility/capture.json")
    if visibility["blend"] != scene_hash:
        raise ValueError("First-hit optical evidence is from a different groom")
    out = root / "plates"
    out.mkdir(exist_ok=True)
    counts = {}
    cards = []
    macros = {
        "hairline-part": ("front", (130, 104, 475, 295)),
        "temple": ("left", (216, 234, 456, 470)),
        "nape": ("back", (174, 419, 472, 610)),
    }
    totals = {k: [] for k in ("scalp", "crown", "nape")}
    rows = []
    with np.load(root / "families.npz") as f:
        signed, center = f["scalp_signed"], f["radial_center"]
    for v in ("front", "front-left", "front-right", "left", "right", "back"):
        cam = cameras[v]
        photo = load(Path(cfg["haired"]) / (v + ".png"), cv2.IMREAD_COLOR)
        im = load(root / "renders" / (v + ".png"))
        final = rgba_over_gray(im)
        opacity = load(root / "matte" / (v + ".png"))[:, :, 3] / 255.0
        target = load(root / "volume" / (v + "-target.png"), cv2.IMREAD_GRAYSCALE) > 0
        seen = opacity >= 0.5
        counts[v] = compare(target, opacity)
        weights_path = root / "optical-visibility" / (v + "-layers.npy")
        if fingerprint(weights_path) != visibility["weights_sha256"][v]:
            raise ValueError("Stale optical visibility for " + v)
        weights = np.load(weights_path).sum(axis=(0, 1), dtype=float)
        counts[v]["first_hit_layer_shares"] = dict(
            zip(visibility["channels"], (weights / weights.sum()).tolist(), strict=True)
        )
        counts[v]["native_regions"] = {}
        for k, region in native_domains(head, signed, cam, center).items():
            if not region.any():
                continue
            n = int(region.sum())
            mass = float(opacity[region].sum())
            totals[k].append((mass, n))
            _, _, stats, _ = cv2.connectedComponentsWithStats(
                (region & ~seen).astype("u1"), 8
            )
            largest = int(stats[1:, cv2.CC_STAT_AREA].max(initial=0))
            counts[v]["native_regions"][k] = {
                "pixels": n,
                "mean_opacity": mass / n,
                "area_half_opaque": float(seen[region].mean()),
                "largest_connected_under_half_opacity_px": largest,
            }
        silhouette = photo.copy()
        for mask, col in ((target, (45, 50, 245)), (seen, (245, 220, 0))):
            silhouette[boundary(solid(mask, 1))] = col
        difference = cv2.absdiff(photo, final)
        matte = np.zeros_like(final)
        matte[seen & target] = (68, 169, 80)
        matte[target & ~seen] = (37, 58, 235)
        matte[seen & ~target] = (204, 49, 203)
        native = read(root / "renders" / (v + ".json"))
        capture = read(root / "matte" / (v + ".json"))
        if (
            capture.get("blend_sha256") != scene_hash
            or native.get("blend_sha256") != scene_hash
            or capture["image_sha256"] != fingerprint(root / "matte" / (v + ".png"))
            or capture["camera"] != cam
        ):
            raise ValueError(
                "Beauty and matte must come from the same saved scene and camera: " + v
            )
        if (
            native["device"] != "CPU"
            or native["samples"] != 384
            or native["denoised"]
            or native["filter_width"] != 0.75
            or native["image_sha256"] != fingerprint(root / "renders" / (v + ".png"))
            or native["camera"] != cam
        ):
            raise ValueError(
                "Portrait capture differs from the declared native setup: " + v
            )
        strip(out / (v + ".png"), [("Roll 02", photo), ("Full-head groom", final)])
        strip(
            out / (v + "-mattes.png"),
            [
                ("Photo outline in red / groom in cyan", silhouette),
                ("Green match / red missing / magenta extra", matte),
                ("Absolute RGB difference", difference),
            ],
        )
        core = (cv2.erode(target.astype("u1"), np.ones((9, 9), "u1")) > 0) & seen
        counts[v]["shared_hair_luma_p10_p50_p99"] = {
            k: np.percentile(
                cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[core], [10, 50, 99]
            ).tolist()
            for k, im in (("roll02", photo), ("cycles", final))
        }
        for name, (view, (l, t, r, b)) in macros.items():
            if v == view:
                strip(
                    out / (name + ".png"),
                    [
                        ("Roll 02", photo[t:b, l:r]),
                        ("Native Cycles", final[t:b, l:r]),
                        ("Matte overlap", matte[t:b, l:r]),
                    ],
                )
        cards.append(
            f'<figure><a href="plates/{v}.png"><img src="plates/{v}.png" alt="{v} reference and render"></a>'
            f'<figcaption>{v.title()} · <a href="plates/{v}-mattes.png">Matte and difference</a> · '
            f'<a href="volume/{v}-fitted-overlay.png">Fitted clay</a></figcaption></figure>'
        )
    for k, values in totals.items():
        if not values:
            raise ValueError("No visible native scalp pixels for " + k)
    opacity = {
        k: sum(m for m, n in v) / sum(n for m, n in v) for k, v in totals.items()
    }
    json_file(
        root / "coverage.json",
        {
            "native_mean_opacity": opacity,
            "views": counts,
            "domain": "First visible LOD0 triangles inside the signed 3D follicle perimeter; all pixels including the part. Photo silhouettes cover the full visible hairstyle.",
        },
    )
    measured = sections(root)
    json_file(root / "sections.json", measured)
    release = read(root / "export-check.json")
    with np.load(root / "bound.npz") as b:
        layers = {k: len(b[k]) for k in ("Undercoat", "DampRibbons", "Heroes")}
    fit = read(root / "volume/fit.json")
    hierarchy = read(root / "hierarchy.json")
    pose_receipt = read(root / "poses/clearance.json")
    pose_names = {"neutral", "turn", "tilt", "speech", "blink"}
    checks = {
        "all_six_clay_views_improved": all(
            fit["fitted"][k] > fit["rigid"][k] for k in cameras
        ),
        "fitted_source_and_camera_lock": hierarchy["source_clay_sha256"]
        == fit["fitted_sha256"]
        == fingerprint(root / "volume/fitted.glb")
        and fit["cameras_sha256"] == fingerprint(cfg["camera_file"]),
        "hierarchical_budgets": 60 <= hierarchy["macros"] <= 90
        and 400 <= hierarchy["meso"] <= 600,
        "root_independence_and_tip_gather": hierarchy["clump_at_root"] == 0
        and 0.90
        <= min(hierarchy["wet_tip_clump_range"])
        <= max(hierarchy["wet_tip_clump_range"])
        <= 0.96,
        "physical_forks": measured["distinct_nearby_crossing_pairs_20_50_deg"] > 0,
        "all_three_native_regions_95_percent": all(v >= 0.95 for v in opacity.values()),
        "all_visible_native_regions_95_percent_in_each_camera": all(
            reg["mean_opacity"] >= 0.95
            for view in counts.values()
            for reg in view["native_regions"].values()
        ),
        "five_native_poses_clear": all(
            set(pose_receipt[k]) == pose_names for k in ("poses", "simulation_guides")
        )
        and all(
            not any(
                row[n]
                for n in (
                    "centerline_penetrations",
                    "finite_radius_contacts",
                    "inward_roots",
                    "detached_roots",
                )
            )
            for k in ("poses", "simulation_guides")
            for row in pose_receipt[k].values()
        ),
        "eight_to_twelve_percent_wisps": 0.08
        <= layers["Heroes"] / sum(layers.values())
        <= 0.12,
        "native_shader_inputs_exact": read(root / "native-parity.json")[
            "shader_input_parity"
        ],
        "bureau_rtxcr_readback": release["passed"]
        and read(root / "exchange-parity.json")["material_table_exact"],
        "every_family_guided": read(root / "guide-parity.json")["unguided"] == 0,
        "six_camera_material_visibility": set(visibility["rendered_wet_class_parity"])
        == set(cameras),
    }
    for v in counts:
        rows.append(
            f"<tr><td>{v}</td><td>{fit['rigid'][v]:.3f}</td><td>{fit['fitted'][v]:.3f}</td>"
            f"<td>{counts[v]['iou']:.3f}</td><td>{counts[v]['mean_opacity_over_photo_hair']:.1%}</td></tr>"
        )
    notes = (
        read(root / "visual-inspection.json")["findings"]
        if (root / "visual-inspection.json").is_file()
        else []
    )
    html_page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Veteran · full-head 3D groom</title><style>
body{background:#1b1b1a;color:#e7e5dd;font:16px/1.5 system-ui;max-width:1330px;margin:36px auto;padding:0 20px}
h1,h2{line-height:1.15}h2{margin-top:36px}a{color:#a9d3ec}figure{margin:24px 0}img{max-width:100%;height:auto;display:block}
th,td{text-align:left;border-bottom:1px solid #555;padding:6px 18px 6px 0}figcaption{margin-top:6px}</style>
<h1>Veteran · full-head 3D groom</h1><p>Roll 02 with the approved head and facial groom. Each portrait opens at native reference scale. All six cameras use the locked upper-face registration.</p>"""
    html_page += (
        "<h2>Visual findings</h2><ul>"
        + "".join("<li>" + html.escape(n) + "</li>" for n in notes)
        + "</ul>"
        if notes
        else ""
    )
    html_page += (
        "<h2>Silhouette and scalp coverage</h2><table><tr><th>View</th><th>Rigid clay IoU</th><th>Fitted clay IoU</th><th>Final fibre IoU</th><th>Mean opacity over photo hair</th></tr>"
        + "".join(rows)
        + "</table>"
    )
    html_page += (
        "<p>Mean native opacity · "
        + " · ".join(f"{k} {v:.2%}" for k, v in opacity.items())
        + ". The nape measure includes the native nuchal scalp. The photo mattes also include the projecting tips.</p>"
    )
    relaxed = fit.get("crown_compatibility")
    if relaxed:
        strict = relaxed["trials"][0]["unreachable_crown_px"]
        html_page += f"<p>In the six fixed cameras, the strict visual hull falls {max(strict.values()):.1f} px short of the most distant photographed crown. A {relaxed['joint_crown_tolerance_px']} px symmetric tolerance accommodates the crowns at {relaxed['voxel_spacing_mm']:.0f} mm grid precision. The plates show the remaining disagreement.</p>"
    mid = measured["width_p10_median_p90_mm"][1]
    html_page += f"<p>The final damp strands measure {mid:.2f} mm at the median cross-section. Their guide paths contain {measured['distinct_nearby_crossing_pairs_20_50_deg']:,} distinct neighbouring pairs that cross at 20–50° with positive 3D clearance. The pose audit checks every fibre against the head.</p>"
    html_page += (
        "<h2>Six views</h2>"
        + "".join(cards)
        + "<h2>Native macros</h2>"
        + "".join(
            f'<figure><a href="plates/{k}.png"><img src="plates/{k}.png" alt="{k}"></a><figcaption>{k.replace("-", " ").title()}</figcaption></figure>'
            for k in macros
        )
    )
    html_page += (
        "<h2>Files and measurements</h2><p>"
        + " · ".join(
            f'<a href="{f}">{name}</a>'
            for f, name in (
                ("full-head.blend", "Blender scene"),
                ("groom.glb", "Bureau LSS"),
                ("rtxcr/DampRibbons.gltf", "RTXCR wet locks"),
                ("rtxcr/Undercoat.gltf", "RTXCR undercoat"),
                ("rtxcr/Heroes.gltf", "RTXCR wisps"),
                ("volume/fitted.glb", "Fitted clay"),
                ("poses/clearance.json", "Five native poses"),
                ("sections.json", "3D cross sections"),
                ("coverage.json", "Matte measurements"),
                ("volume/fit.json", "Six-view shell fit"),
                ("hierarchy.json", "Scalp hierarchy"),
                ("native-parity.json", "Blender reopen"),
                ("optical-visibility/capture.json", "Rendered material classes"),
                ("exchange-parity.json", "Optical and LSS readback"),
                ("gate.json", "Gate checks"),
            )
        )
        + "</p>"
    )
    for f, label in (
        ("calibration/measurements.json", "Fixed-geometry Cycles swatches"),
        ("verification/release.json", "Build and test receipt"),
    ):
        if (root / f).is_file():
            html_page += f'<p><a href="{f}">{label}</a></p>'
    html_page += "</html>"
    (root / "review.html").write_text(html_page, encoding="utf8")
    gate = {
        "passed": all(checks.values()),
        "checks": checks,
        "accepted_by_owner": False,
        "layers": layers,
        "review": str(root / "review.html"),
        "blend_sha256": fingerprint(root / "full-head.blend"),
        "groom_sha256": fingerprint(root / "groom.glb"),
        "cpu_only": True,
    }
    json_file(root / "gate.json", gate)
    return gate
