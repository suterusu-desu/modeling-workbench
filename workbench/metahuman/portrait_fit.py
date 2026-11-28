"""Constrain a neutral rest surface in the image planes of registered portraits."""

import numpy as np


def field(vertices, observations, cameras):
    """Fit localized displacements with orthographic depth left unconstrained."""
    from ..concept_lock import axes

    vertices = np.asarray(vertices, dtype=float)
    if not observations:
        return np.zeros_like(vertices)
    positions, rows, offsets, radii = [], [], [], []
    for mark in observations:
        if (
            mark["radius_mm"] <= 0
            or not set(mark["components"]) <= {0, 1}
            or not mark["components"]
        ):
            raise ValueError(
                "Expected a positive support radius and image-plane components"
            )
        camera = cameras[mark["view"]]
        frame = axes(camera["angle"])
        width = camera["width_m"]
        pixels = camera["size"]
        camera_xyz = (vertices - camera["center_m"]) @ frame.T
        xy = (camera_xyz[:, :2] / width + 0.5) * pixels
        origin = np.array(mark["mesh_px"])
        d = np.linalg.norm(xy - origin, axis=1)
        # Pick the visible sheet at a visible landmark or silhouette extremum.
        sample = np.flatnonzero(d <= d.min() + mark.get("footprint_px", 2))
        point = sample[np.argmax(camera_xyz[sample, 2])]
        delta = np.asarray(mark["target_px"]) - origin
        for axis in mark["components"]:
            positions.append(vertices[point])
            rows.append(frame[axis])
            offsets.append(delta[axis] * width / pixels)
            radii.append(mark["radius_mm"] / 1000)
    positions, rows, radii = map(np.asarray, (positions, rows, radii))

    def basis(query):
        distances = np.linalg.norm(query[:, None] - positions, axis=2)
        t = np.clip(distances / radii, 0, 1)
        return (1 - t) ** 4 * (4 * t + 1)

    matrix = basis(positions) * (rows @ rows.T)
    coefficient = np.linalg.lstsq(
        matrix.T @ matrix + np.eye(len(rows)) * 0.012, matrix.T @ offsets, rcond=None
    )[0]
    vectors = coefficient[:, None] * rows
    return np.concatenate(
        [basis(chunk) @ vectors for chunk in np.array_split(vertices, 12)]
    )


def orbital_roll(points, globe, fit, camera):
    """Widen the rest aperture by rotating both lid sheets around the convex globe."""
    # Iris/pupil tessellation biases the vertex centroid toward the cornea.
    # Fit the spherical surface before orbiting the thin inner and outer sheets.
    origin = globe.mean(0)
    offsets = np.asarray(globe - origin, dtype=float)
    sphere = np.c_[2 * offsets, np.ones(len(offsets))]
    center = (
        origin + np.linalg.lstsq(sphere, np.square(offsets).sum(1), rcond=None)[0][:3]
    )
    rel = points - center
    radius = np.ptp(globe[:, 1]) * 0.5
    pitch = camera["width_m"] / camera["size"]
    upper, lower = np.asarray(fit["rendered_edges_px"]) * pitch
    opening = lower - upper
    if opening <= 0 or radius <= 0:
        raise ValueError("Positive eye radius and observed aperture required")
    # Align the transition between upper and lower at the measured opening midpoint.
    z_mid = camera["center_m"][2] + camera["width_m"] / 2 - (upper + lower) / 2
    upper_weight = np.clip((points[:, 2] - z_mid) / opening + 0.5, 0, 1)
    upper_weight = upper_weight**2 * (3 - 2 * upper_weight)
    (
        upper,
        lower,
        outer_upper,
        outer_lower,
        inner_upper,
        inner_lower,
        outer_yaw,
        inner_yaw,
    ) = np.array(fit["roll_mm"]) * 0.001
    temporal = np.clip((np.sign(center[1]) * rel[:, 1] / radius - 0.04) / 0.76, 0, 1)
    temporal = temporal**2 * (3 - 2 * temporal)
    medial = np.clip((-np.sign(center[1]) * rel[:, 1] / radius - 0.04) / 0.76, 0, 1)
    medial = medial**2 * (3 - 2 * medial)
    theta = (
        upper_weight * (upper + temporal * outer_upper + medial * inner_upper)
        + (1 - upper_weight) * (lower + temporal * outer_lower + medial * inner_lower)
    ) / radius
    # Local medial slope changes diminish toward both anchored canthi and the brow bone.
    lateral = np.clip((1.48 - abs(rel[:, 1]) / radius) / 0.68, 0, 1)
    orbit = np.clip((2.0 - np.linalg.norm(rel, axis=1) / radius) / 0.65, 0, 1)
    anterior = np.clip((rel[:, 0] / radius + 0.12) / 0.65, 0, 1)
    support = lateral * orbit * anterior
    theta *= support**2 * (3 - 2 * support)
    c, s = np.cos(theta), np.sin(theta)
    delta = np.zeros_like(points)
    delta[:, 0] = (c - 1) * rel[:, 0] - s * rel[:, 2]
    delta[:, 2] = s * rel[:, 0] + (c - 1) * rel[:, 2]
    # Tangential motion along the globe fits the horizontal canthus slopes in
    # profile without lifting the lower frontal arc through the sclera.
    yaw = (
        np.sign(center[1])
        * (temporal * outer_yaw + medial * inner_yaw)
        * support
        / radius
    )
    x = rel[:, 0] + delta[:, 0]
    delta[:, 0] += (np.cos(yaw) - 1) * x - np.sin(yaw) * rel[:, 1]
    delta[:, 1] = np.sin(yaw) * x + (np.cos(yaw) - 1) * rel[:, 1]
    return delta
