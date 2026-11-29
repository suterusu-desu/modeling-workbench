import numpy as np
import pytest

from workbench.strand_studio import (
    GROUPS,
    array_hash,
    overhead_clearance,
    validated_fibers,
)


def test_round_strand_data_preserves_its_physical_radius():
    points = np.arange(18).reshape(2, 3, 3) * 1e-5
    radii = np.array([[38, 32, 3], [55, 29, 2]]) * 1e-6
    silver = np.array([True, False])
    archive = {"HairMain": points, "HairMain_radius": radii, "HairMain_silver": silver}
    p, r, s = validated_fibers(archive, "HairMain")
    assert np.array_equal(r, radii) and np.array_equal(s, silver)
    assert array_hash(p) == array_hash(p.astype(">f4"))
    archive["HairMain_radius"] = 2 * radii
    with pytest.raises(ValueError, match="root radii"):
        validated_fibers(archive, "HairMain")


def test_rejects_missing_pigment_and_inverted_taper():
    data = {
        "G": np.zeros((2, 3, 3)),
        "G_radius": np.array([[35, 42, 4], [42, 24, 2]]) * 1e-6,
        "G_silver": np.array([True]),
    }
    with pytest.raises(ValueError):
        validated_fibers(data, "G")
    data["G_silver"] = np.ones(2, dtype=bool)
    with pytest.raises(ValueError):
        validated_fibers(data, "G")


def test_overhead_clip_includes_the_strand_radius():
    data = {}
    for key in GROUPS:
        data[key] = np.zeros((1, 2, 3))
        data[key][:, :, 2] = 0.1
        data[key + "_radius"] = np.full((1, 2), 42e-6)
    clearance = overhead_clearance(data)
    assert clearance > 0
    data["HairMain_radius"][0, 1] += clearance + 1e-6
    with pytest.raises(ValueError, match="cuts a hair strand"):
        overhead_clearance(data)
