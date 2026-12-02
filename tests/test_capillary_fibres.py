from types import SimpleNamespace

import numpy as np

from workbench.hair_engine.capillary_fibres import (
    BABY_BAND,
    LAYERS,
    _family,
    _section,
    frames,
    gather,
    synthesize,
)


def _flat_native_scalp():
    x, y = np.meshgrid(np.linspace(-0.045, 0.045, 31), np.linspace(-0.002, 0.055, 23))
    xyz = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    row, col = np.indices((x.shape[0] - 1, x.shape[1] - 1))
    lower = (row * x.shape[1] + col).ravel()
    upper = lower + x.shape[1]
    tri = np.vstack(
        [
            np.column_stack([lower, lower + 1, upper + 1]),
            np.column_stack([lower, upper + 1, upper]),
        ]
    )
    areas = (
        np.linalg.norm(
            np.cross(xyz[tri[:, 1]] - xyz[tri[:, 0]], xyz[tri[:, 2]] - xyz[tri[:, 0]]),
            axis=1,
        )
        / 2
    )
    normals = np.tile([0.0, 0.0, 1.0], (len(tri), 1))
    head = SimpleNamespace(xyz=xyz, tri=tri, normal=normals)
    return SimpleNamespace(
        head=head,
        weights=areas,
        eligible=np.arange(len(tri)),
        signed=xyz[:, 1],
        centroids=xyz[tri].mean(1),
    ), xyz[tri, :2]


def test_gather_preserves_independent_roots_and_bounds_the_true_packet_section():
    s = np.linspace(0, 1, 41)
    assert gather(0) == 0
    assert 0.82 < gather(0.15) < gather(0.20) < 0.92
    assert np.isclose(gather(1), 0.97)
    assert np.all(np.diff(gather(s)) >= 0)
    rng = np.random.default_rng(19)
    roots = np.c_[rng.uniform(-0.014, 0.014, (164, 2)), np.zeros(164)]
    guide = np.c_[0.15 * s, 0.002 * (1 - np.cos(np.pi * s)), 0.03 * s]
    normal = np.array([0.0, 0.0, 1.0])
    strands, basis = _family(
        guide, normal, roots, np.tile(normal, (len(roots), 1)), 0.0027, 0.0009, rng
    )
    assert np.allclose(strands[:, 0], roots)
    width, thickness = _section(strands, guide, basis, 0.5)
    assert 2.4 < width < 2.85 and 0.81 < thickness < 0.97
    tip_width, tip_thickness = _section(strands, guide, basis, 0.9)
    assert tip_width < 0.45 * width and tip_thickness < 0.45 * thickness
    assert np.min(np.diff(strands, axis=1)[:, :, 0]) > 0.0005
    t, u, v = frames(guide, normal)
    assert (
        np.max(np.abs((t * v).sum(1))) < 1e-9 and np.min((u[1:] * u[:-1]).sum(1)) > 0.99
    )


def test_layers_own_real_native_follicles_and_perimeter_babies_are_a_subset():
    scalp, uv = _flat_native_scalp()
    root = np.array(
        [
            [x, y, 0]
            for y in (0.0005, 0.024, 0.046)
            for x in np.linspace(-0.038, 0.038, 8)
        ]
    )
    normal = np.tile([0.0, 0.0, 1.0], (len(root), 1))
    s = np.linspace(0, 1, 39)
    guides = {
        "meso": root[:, None, :] + np.column_stack([0.13 * s, 0.012 * s**2, 0.020 * s]),
        "parent": np.arange(len(root)) // 2,
        "layer": np.arange(len(root)) % 4,
        "root_normal": normal,
    }
    data, report = synthesize(scalp, uv, guides, count=4800, knots=25, seed=31)
    assert report["strand_count"] == sum(len(data[name]) for name in LAYERS)
    assert report["baby_count"] == 312 and report["outer_wisp_count"] == 336
    assert (
        report["terminal_count"] == 4152 and report["root_coordinate_duplicates"] == 0
    )
    for name in LAYERS:
        host, bind = data[name + "_host"], data[name + "_bind"]
        b = np.column_stack([1 - bind[:, :2].sum(1), bind[:, :2]])
        xyz = np.einsum("ij,ijk->ik", b, scalp.head.xyz[scalp.head.tri[host]])
        np.testing.assert_allclose(data[name][:, 0], xyz, atol=1e-7)
        assert np.array_equal(data[name + "_uv"], data[name][:, 0, :2])
        assert np.all(data[name + "_optical"] == 0)
        distance = data[name + "_distance"][data[name + "_baby"]]
        assert np.all((distance >= BABY_BAND[0]) & (distance <= BABY_BAND[1]))
        assert len(np.unique(data[name + "_lock"])) == 6
    assert not np.any(data["OuterWisps_baby"])
    assert 1.5 < report["sections"]["width_mm"][3]["p10"] < 3.5
    assert 0.6 < report["sections"]["thickness_mm"][3]["p10"] < 1.2
