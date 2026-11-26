"""Finite source-chart coverage measurements, never a solver or acceptance gate."""

from collections import defaultdict

import hashlib

import numpy as np

from .triangle_contact import _cross

def _digest(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str((a.shape, a.dtype.str)).encode() + a.tobytes()).hexdigest()

def _ids(value, size, name):
    a = np.asarray(value)
    if (a.ndim != 1 or not len(a) or a.dtype.kind not in 'iu' or a.min() < 0
            or a.max() >= size or len(np.unique(a)) != len(a)):
        raise ValueError(f'{name} requires distinct valid indices')
    return a.astype(np.int64)

def _edges(tri):
    owners = defaultdict(list)
    for i, t in enumerate(tri.tolist()):
        for a, b in zip(t, t[1:] + t[:1]):
            owners[tuple(sorted((a, b)))].append((i, a, b))
    boundary = {edge for edge, rows in owners.items() if len(rows) == 1}
    bad = any(len(rows) > 2 or (len(rows) == 2 and rows[0][1:] == rows[1][1:])
              for rows in owners.values())
    return boundary, bad, owners

def _area(tri):
    return _cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) / 2

def _polygon_area(p):
    return abs(float(_cross(p[1:-1] - p[0], p[2:] - p[0]).sum())) / 2 if len(p) >= 3 else 0.
