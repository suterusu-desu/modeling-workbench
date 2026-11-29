"""Synthetic tests for the native groom bridge's packed arrays and core registration checks."""

import struct

import numpy as np
import pytest

from workbench.strand_ue_fit import read_curves, resample
from workbench.strand_ue_topology import read_topology


def pack_array(values):
    return struct.pack("<i", len(values)) + np.ascontiguousarray(values).tobytes()


def raw_curve(tmp_path):
    path = tmp_path / "curve.bin"
    p = np.array([[0, 0, 0], [0, 1, 0], [0, 3, 0]], dtype="<f4")
    r = np.array([0.5, 0.4, 0.1], dtype="<f4")
    path.write_bytes(
        b"GUR1"
        + pack_array(np.array([3], dtype="<u2"))
        + pack_array(p)
        + pack_array(r)
        + pack_array(np.array([[0.2, 0.5]], dtype="<f4"))
        + pack_array(np.array([[9, 2, 4]], dtype="<i4"))
    )
    return path


def test_arc_length_interpolates_native_widths_and_coordinates(tmp_path):
    path = raw_curve(tmp_path)
    counts, _, _, uv, clumps = read_curves(path)
    np.testing.assert_equal(counts, [3])
    np.testing.assert_allclose(uv, [[0.2, 0.5]])
    np.testing.assert_equal(clumps, [[9, 2, 4]])
    pts, radii = resample(path, n=4)
    np.testing.assert_allclose(pts[0, :, 1], [0, 1, 2, 3])
    np.testing.assert_allclose(radii, [[0.5, 0.4, 0.25, 0.1]], atol=1e-7)


def test_native_curve_reader_rejects_truncation_and_extra_data(tmp_path):
    path = raw_curve(tmp_path)
    source = path.read_bytes()
    for malformed in (source[:-1], source + b"?", b"GUR1" + struct.pack("<i", -1), b""):
        path.write_bytes(malformed)
        with pytest.raises(ValueError):
            read_curves(path)


def test_corner_uvs_stay_with_native_triangle_vertex_order(tmp_path):
    path = tmp_path / "target.bin.topology"
    faces = np.array([7, 8, 9], dtype="<i4")
    uv = np.array([[0.125, 0.25], [0.3, 0.4], [0.5, 0.75]], dtype="<f4")
    path.write_bytes(pack_array(faces) + pack_array(uv))
    f, tex = read_topology(path)
    np.testing.assert_equal(f[0], faces)
    np.testing.assert_array_equal(tex[0], uv)
    path.write_bytes(path.read_bytes() + b"X")
    with pytest.raises(ValueError):
        read_topology(path)
