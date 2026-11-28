"""Native-pixel phase comparison of a stationary-camera render and aligned reference film."""

from pathlib import Path
import json
import numpy as np
from PIL import Image
from .video_motion import decode, dense_flow
import cv2


def orthographic(scale, offset, angle, crop):
    """Translate native camera pixels and a square ROI to the workbench camera convention."""
    left, top, size = crop
    a = np.deg2rad(angle)
    right = np.array([np.cos(a), np.sin(a), 0.0])
    center = right * ((left + size / 2 - offset[0]) / scale)
    center[2] = (offset[1] - top - size / 2) / scale
    return dict(angle=angle, width=size / scale, center=center.tolist())


def calibrate(world, pixels):
    world = np.asarray(world, float)
    pixels = np.asarray(pixels, float)
    centered = world - world.mean(0)
    other = pixels - pixels.mean(0)
    scale = np.sum(centered * other) / np.sum(centered**2)
    if scale <= 0:
        raise ValueError("Degenerate stationary camera calibration")
    offset = pixels.mean(0) - scale * world.mean(0)
    return dict(
        scale=float(scale),
        offset=offset.tolist(),
        residual_px=np.linalg.norm(scale * world + offset - pixels, axis=1).tolist(),
    )


def compare_pair(
    rest_source, source, rest_render, render, crop, *, flow_scale=5.0, color_scale=0.25
):
    """Red encodes photometric error and blue optical-flow error relative to neutral."""
    rect = tuple(crop[:2]) + tuple(np.array(crop[:2]) + crop[2])

    def image(path, cut):
        with Image.open(path) as im:
            a = im.crop(rect) if cut else im
            return np.array(a.convert("RGBA"))

    s0, s, r0, r = (
        image(rest_source, True),
        image(source, True),
        image(rest_render, False),
        image(render, False),
    )
    if s.shape != r.shape:
        raise ValueError("Review must compare equal native pixel grids")
    # The actor is the foreground mask. Drop its changing silhouette for flow measurements.
    take = r[:, :, 3] > 250
    valid = take & (r0[:, :, 3] > 250)
    gray = lambda a: cv2.cvtColor(a[:, :, :3], cv2.COLOR_RGB2GRAY)
    fs = dense_flow(gray(s0), gray(s))
    fr = dense_flow(gray(r0), gray(r))
    pixel = np.abs(s[:, :, :3].astype(float) - r[:, :, :3]).mean(2) / 255
    flow = np.linalg.norm(fs - fr, axis=2)
    heat = np.stack(
        [
            np.clip(pixel / color_scale, 0, 1) * take,
            np.zeros_like(flow),
            np.clip(flow / flow_scale, 0, 1) * valid,
        ],
        axis=2,
    )
    report = dict(
        pixels=int(take.sum()),
        rgb_mae=float(pixel[take].mean()),
        flow_median_px=float(np.median(flow[valid])),
        flow_p95_px=float(np.quantile(flow[valid], 0.95)),
    )
    source_image = Image.fromarray(s[:, :, :3])
    background = Image.new("RGB", source_image.size, (142, 142, 146))
    background.paste(Image.fromarray(r[:, :, :3]), mask=Image.fromarray(r[:, :, 3]))
    return (
        source_image,
        background,
        Image.fromarray(np.rint(heat * 255).astype("u1")),
        report,
    )


def reference_sequence(
    path, measurement, phases, output, *, reopening=False, size=None
):
    """Select actual chronological exposures on the specified branch by measured phase."""
    d = np.load(measurement)
    stop = d["indices"][-1]
    progress = (
        np.maximum.accumulate(d["closure"][stop:][::-1])
        if reopening
        else d["closure"][: stop + 1]
    )
    lookup = np.array([int(np.abs(progress - phase).argmin()) for phase in phases])
    if reopening:
        lookup = len(d["closure"]) - 1 - lookup
    lookup[-1] = stop
    # Keep the measured sharpest selected stations for the five static review rows.
    for h, j in zip(d["phases"], d["indices"]):
        if not reopening and np.any(np.isclose(phases, h)):
            lookup[np.argmin(abs(phases - h))] = j
    out = Path(output)
    out.mkdir(exist_ok=True, parents=True)
    for i, frame in enumerate(decode(path)):
        if i not in lookup:
            continue
        aligned = cv2.warpAffine(
            frame,
            d["transforms"][i],
            (frame.shape[1], frame.shape[0]),
            borderMode=cv2.BORDER_REPLICATE,
        )
        image = Image.fromarray(aligned)
        if size and image.size != tuple(size):
            image = image.resize(tuple(size), Image.Resampling.LANCZOS)
        image.save(out / f"{i}.png")
    return lookup


def margin_error(points, edge, camera, chart_x, target, *, profile=False):
    """Compare the visible material margin vertically over common chart columns."""
    line = points[edge]
    if profile:
        # In left profile only the near temporal branch leading away from the apex is visible.
        apex = line[:, 1].argmin()
        line = line[apex:] if line[-1, 0] > line[0, 0] else line[apex::-1]
    axis = 1 if profile else 0
    x = line[:, axis] * camera["scale"] + camera["offset"][0]
    y = -line[:, 2] * camera["scale"] + camera["offset"][1]
    order = np.argsort(x)
    take = (chart_x >= min(x)) & (chart_x <= max(x))
    if take.sum() < 3:
        raise ValueError("Insufficient overlapping material margin")
    delta = np.interp(chart_x[take], x[order], y[order]) - target[take]
    return dict(
        columns=int(take.sum()),
        mae_px=float(np.mean(abs(delta))),
        p95_px=float(np.quantile(abs(delta), 0.95)),
        bias_px=float(delta.mean()),
    )


def fit_illumination(reference, environment, key, patches):
    """Estimate environment and key intensities in linear light from neutral skin patches."""
    from scipy.optimize import lsq_linear

    def values(im):
        rgb = np.asarray(im, dtype=float)[:, :, :3] / 255.0
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        return np.array(
            [np.median(linear[t:b, l:r], axis=(0, 1)) for l, t, r, b in patches]
        ).ravel()

    y = values(reference)
    basis = np.column_stack([values(environment), values(key)])
    solution = lsq_linear(basis, y, bounds=(0, np.inf), method="bvls")
    return dict(
        environment=float(solution.x[0]),
        key_scale=float(solution.x[1]),
        linear_rgb_rmse=float(np.sqrt(np.mean((basis @ solution.x - y) ** 2))),
    )


def publish(
    root, views, cameras, phases, positions, margins, *, findings, evidence, timing
):
    """Publish synchronized native crops, actual frame identities, and independent curve errors."""
    from .motion import encode
    from .portrait_parity import write_review

    root = Path(root)
    phases = np.asarray(phases)
    samples = {}
    galleries = []
    movies = []
    evidence = list(evidence)
    table = []
    clip_receipts = {}
    for label, spec in views.items():
        measured = root / spec["video"]
        track = np.load(measured / "motion.npz")
        meta = json.loads((measured / "measurement.json").read_text())
        source_frames = root / "frames" / spec["video"]
        lookup = reference_sequence(
            meta["source"], measured / "motion.npz", phases, source_frames
        )
        arm = root / "comparison" / label
        arm.mkdir(exist_ok=True, parents=True)
        columns = {
            "Reference video": [],
            "Fitted ICT": [],
            "Pixel and flow difference": [],
        }
        rows = []
        scores = []
        cam = cameras[spec["camera"]]
        reference = lambda i: source_frames / f"{lookup[i]}.png"

        def render(i):
            found = list((root / "renders" / label).glob(f"*/{label}-ict-{i}.png"))
            if len(found) != 1:
                raise ValueError(f"Expected a single render for {label} phase {i}")
            return found[0]

        for i, h in enumerate(phases):
            source, actor, heat, stats = compare_pair(
                reference(0), reference(i), render(0), render(i), spec["crop"]
            )
            stats.update(
                requested_phase=float(h),
                observed_frame=int(lookup[i]),
                observed_phase=float(track["closure"][lookup[i]]),
            )
            for j, edge in enumerate(["upper", "lower"]):
                stats[edge] = margin_error(
                    positions[i],
                    margins[edge],
                    cam,
                    track["x"],
                    track["all_curves"][lookup[i], j],
                    profile=spec["camera"] == "profile",
                )
            scores.append(stats)
            for (col, seq), im, suffix in zip(
                columns.items(),
                [source, actor, heat],
                ["reference", "ict", "diff"],
                strict=True,
            ):
                path = arm / f"{i:02}-{suffix}.png"
                im.save(path)
                seq.append(path)
            if np.any(np.isclose(h, [0, 0.25, 0.5, 0.75, 1])):
                rows.append(
                    (
                        f"{100 * h:g}% closure · reference frame {lookup[i]}",
                        [
                            (seq[-1].relative_to(root), caption)
                            for caption, seq in columns.items()
                        ],
                    )
                )
                table.append(
                    [
                        label,
                        f"{100 * h:g}%",
                        str(lookup[i]),
                        f"{stats['observed_phase']:.3f}",
                        f"{stats['upper']['mae_px']:.2f}",
                        f"{stats['lower']['mae_px']:.2f}",
                        f"{stats['flow_median_px']:.2f}",
                    ]
                )
        samples[label] = scores
        caption = {
            "front": "Front · full face",
            "eye-front": "Front · native eye and brow",
            "eye-profile": "Left profile · native eye silhouette",
        }.get(label, label)
        galleries.append(
            (
                caption,
                "Each image opens at its native reference pixel size. Red measures absolute RGB error on the rendered actor. Blue measures the difference in optical flow from neutral. Red saturates at 0.25 mean channel error and blue at 5 pixels.",
                rows,
            )
        )
        clip = root / (label + "-comparison.mp4")
        reopening = None
        if spec.get("reopening_video"):
            opening = root / spec["reopening_video"]
            opening_meta = json.loads((opening / "measurement.json").read_text())
            frames = root / "opening-frames" / opening.name
            ids = reference_sequence(
                opening_meta["source"],
                opening / "motion.npz",
                phases,
                frames,
                reopening=True,
                size=meta["dimensions"],
            )
            reopening = {key: [] for key in columns}
            opening_scores = []
            opening_track = np.load(opening / "motion.npz")
            for i, index in enumerate(ids):
                source, _, heat, stats = compare_pair(
                    frames / f"{ids[0]}.png",
                    frames / f"{index}.png",
                    render(0),
                    render(i),
                    spec["crop"],
                )
                stats.update(
                    frame=int(index),
                    observed_phase=float(opening_track["closure"][index]),
                    requested_phase=float(phases[i]),
                )
                opening_scores.append(stats)
                for key, seq in reopening.items():
                    if key == "Fitted ICT":
                        seq.append(columns[key][i])
                        continue
                    img = source if key == "Reference video" else heat
                    f = (
                        arm
                        / f"opening-{i:02}-{'reference' if key == 'Reference video' else 'diff'}.png"
                    )
                    img.save(f)
                    seq.append(f)
            samples[label + "-reopening"] = opening_scores
        clip_receipts[clip.name] = encode(
            columns, phases, clip, fps=50, speed=0.25, reopening=reopening, **timing
        )
        movies.append((caption + " · phase comparison at quarter speed", clip.name))
        if label == "front":
            for name, speed, fps in [("normal", 1.0, 200), ("slow", 0.25, 50)]:
                path = root / (name + ".mp4")
                clip_receipts[path.name] = encode(
                    {"Bare-head ICT": columns["Fitted ICT"]},
                    phases,
                    path,
                    fps=fps,
                    speed=speed,
                    labels=False,
                    **timing,
                )
    (root / "parity.json").write_text(json.dumps(samples, indent=2))
    (root / "movies.json").write_text(
        json.dumps(dict(timing=timing, clips=clip_receipts), indent=2)
    )
    write_review(
        root / "review.html",
        title="Veteran bare-head blink · Parity 06 · Gate 3",
        native_pixels=True,
        findings=findings,
        movies=[
            ("Real speed · 280 ms", "normal.mp4"),
            ("Quarter speed · 1.12 s", "slow.mp4"),
        ]
        + movies,
        galleries=galleries,
        tables=[
            (
                "Native pixel measurements",
                [
                    "View",
                    "ICT closure",
                    "Source frame",
                    "Source closure",
                    "Upper margin MAE in px",
                    "Lower margin MAE in px",
                    "Median flow error in px",
                ],
                table,
            )
        ],
        evidence=evidence
        + [
            ("parity.json", "Per-frame curve, pixel and optical-flow measurements"),
            ("movies.json", "Playback schedules and review encodes"),
        ],
    )
    return samples
