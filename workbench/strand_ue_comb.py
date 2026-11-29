"""Localized shaft combing on transferred native layers, preserving every follicle."""

from pathlib import Path

import numpy as np

from .strand_ue_fit import ease


def refine(source, destination):
    """Lay baby hairs along the temple, gather the authored fringe and lift its part."""
    with np.load(source) as src:
        archive = {k: src[k] for k in src}
    for group in ("HairMain", "Guides", "BabyHairFront"):
        p = archive[group]
        r = p[:, 0]
        x, y, z = r.T
        t = np.linspace(0, 1, p.shape[1], dtype="f4")[None, :]
        time = ease(t)
        if group == "BabyHairFront":
            center = ease((x - 0.049) / 0.022) * ease((0.041 - np.abs(y)) / 0.023)
            # Short, fine, staggered hairs follow the larger local part across the
            # forehead. Keeping the original downward tangent makes a blunt V.
            side = np.tanh((y - 0.013) / 0.010)
            length = np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1)
            extent = np.minimum(length, 0.010) * center
            base = p - r[:, None]
            base *= 1 - 0.56 * center[:, None, None] * time[:, :, None]
            base[:, :, 1] += side[:, None] * extent[:, None] * t**1.25
            base[:, :, 2] += 0.75 * extent[:, None] * np.sin(t * 1.45)
            p[:] = r[:, None] + base
            continue

        # The native quiff sweeps backward. Use neighboring follicles in several
        # broad locks rather than aligning every temporal strand to one centerline.
        def brush(cx, cy, sx, sy, x=x, y=y):
            return np.exp(-0.5 * ((x - cx) / sx) ** 2 - 0.5 * ((y - cy) / sy) ** 2)

        frontal = brush(0.070, -0.020, 0.016, 0.015)
        outer = brush(0.051, -0.050, 0.018, 0.014)
        w = np.maximum(frontal, outer) * ease((z - 0.165) / 0.035)
        # Preserve separations within the native locks. Smoothly route their mid
        # lengths forward and keep the shafts clear of the eye and cheek surface.
        tips = p[:, -1]
        interval = 0.5 + 0.5 * np.sin(138 * y + 57 * x)
        desired = np.column_stack(
            (
                0.079 + 0.009 * interval,
                -0.054 - 0.018 * interval,
                0.080 + 0.035 * interval,
            )
        )
        bend = (desired - tips) * w[:, None]
        p += bend[:, None] * time[:, :, None]
        p[:, :, 0] += 0.016 * w[:, None] * np.maximum(0, np.sin(np.pi * t)) ** 1.25
        p[:, :, 2] += 0.013 * w[:, None] * np.sin(np.pi * t * 1.4) * ease(t / 0.22)

        # Cross the very wide native part with its own adjacent shafts and expose
        # a narrow scalp line while keeping neighboring native locks distinct.
        part_y = 0.014 - 0.045 * (x - 0.02)
        side = np.tanh((y - part_y) / 0.014)
        crown = ease((z - 0.190) / 0.035) * ease((x + 0.060) / 0.034)
        center = np.exp(-0.5 * ((y - part_y) / 0.031) ** 2) * crown
        p[:, :, 1] -= 0.007 * center[:, None] * side[:, None] * np.sin(np.pi * t * 0.95)
        wave = np.sin(150 * y + 65 * x)
        p[:, :, 2] += (
            (0.009 + 0.006 * wave)[:, None] * crown[:, None] * np.sin(np.pi * t * 0.9)
        )

        # Flyaways are the thinnest fraction of existing irregular, rim-facing
        # shafts. Leaving the roots fixed preserves the transferred attachment.
        if group == "HairMain":
            radii = archive["HairMain_radius"]
            rng = np.random.default_rng(7192)
            fly = (rng.random(len(r)) < 0.036) * ease((z - 0.130) / 0.066)
            angle = rng.uniform(0, 2 * np.pi, len(r))
            amp = rng.uniform(0.003, 0.008, len(r)) * fly
            p[:, :, 1] += (np.sign(y) * amp)[:, None] * np.sin(np.pi * t * 0.82)
            p[:, :, 0] += (np.sin(angle) * amp)[:, None] * np.sin(np.pi * t * 0.91)
            p[:, :, 2] += amp[:, None] * np.sin(np.pi * t * 0.82)
            radii[:, 1:] *= (1 - 0.15 * fly)[:, None]
    destination = Path(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    np.savez(destination, **archive)
