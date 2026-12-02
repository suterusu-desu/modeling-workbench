"""Measure scan landmarks in capture space and bake a registered LOD0 fit into DNA."""

import json
import re
from pathlib import Path

import numpy as np


def markers(text):
    """Read measured dense coordinates without joining neighboring T3D curves."""
    point = r"\(X=([-+\d.eE]+),Y=([-+\d.eE]+)\)"
    curves = {}
    for match in re.finditer(
        r'\("([^"]+)",\s*\(DensePoints=\(((?:\(X=[^()]+\),?)+)\)', text
    ):
        xy = np.asarray(re.findall(point, match[2]), float)
        if xy.size:
            curves[match[1]] = xy
    if not curves:
        raise ValueError("Missing measured contour points")
    return curves


def tracking_overlay(root, *, active_only=False):
    """Draw the tracker result in the original promoted-frame pixel coordinates."""
    from PIL import Image, ImageDraw

    root = Path(root)
    text = (root / "markers-tracked.t3d").read_text(encoding="utf-8-sig")
    curves = markers(text)
    if active_only:
        line = next(line for line in text.splitlines() if "FrameTrackingContourData=" in line)
        entries = re.split(r'\("([^"]+)", \(', line)
        curves = {name: curves[name] for name, data in zip(entries[1::2],entries[2::2],strict=True)
                  if name in curves and re.search(r"State=\([^)]*bActive=True",data)}
        if not curves:
            raise ValueError("The promoted frame has no active measured contours")
    with Image.open(root / "input/tracking-front.png") as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    for key, points in curves.items():
        if len(points) > 1:
            draw.line(list(map(tuple, points)), fill="#36e4b0", width=2)
        elif len(points) == 1:
            draw.point(tuple(points[0]), fill="#feb80c")
    target = root / "input" / ("tracking-active.png" if active_only else "tracking-overlay.png")
    image.save(target)
    return target


def scan_object(root):
    import bpy
    from mathutils import Matrix

    from ..blender import load_asset

    record = json.loads((root / "input/export.json").read_text())
    load_asset(Path(record["source"]))
    (scan,) = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    scan.data.transform(Matrix(record["frame"]) @ scan.matrix_world)
    scan.parent = None
    scan.matrix_world = Matrix.Identity(4)
    bpy.context.view_layer.update()
    return scan


class ScanTree:
    """Use Blender's mesh BVH directly, even on multi-million triangle donors."""

    def __init__(self, scan):
        self.scan = scan

    def ray_cast(self, origin, direction):
        hit, p, n, idx = self.scan.ray_cast(origin, direction)
        return (p, n, idx, None) if hit else (None, None, None, None)

    def find_nearest(self, p):
        hit, q, n, idx = self.scan.closest_point_on_mesh(p)
        if not hit:
            raise ValueError("No closest scan point")
        return q, n, idx, None


def landmarks(root, donor):
    record = json.loads((root / "input/export.json").read_text())
    origin = [record["camera_x_cm"] / 100, 0, record["center_z_cm"] / 100]
    curves = markers((root / "markers-tracked.t3d").read_text(encoding="utf-8-sig"))
    result = {}
    for name, xy in curves.items():
        yz = (xy / 1024 - 1) * np.tan(np.deg2rad(record["fov"] / 2))
        points = [donor.ray_cast(origin, (-1, y, -z))[0] for y, z in yz]
        result[name] = np.asarray([p[:] for p in points if p is not None])
    return result


def resources(root):
    import bpy
    from .calibration import NativePerformer

    root = Path(root)
    cfg = json.loads((root / "pass.json").read_text())
    dna = json.loads((root / "rig-ue.json").read_text())["dna"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    performer = NativePerformer(cfg["bindings"], dna, root)
    scan = scan_object(root)
    tree = ScanTree(scan)
    return root, performer, scan, tree, landmarks(root, tree)


def inspect(root):
    from ..face_fit import points

    root, p, scan, tree, curves = resources(root)
    xyz = p.rest["head"]
    receiver = np.load(root / "lookdev/receiver.npy")
    donor = points(scan)
    report = {"scan_bounds_m": [donor.min(0).tolist(), donor.max(0).tolist()]}
    for k, verts in (("rig", xyz), ("template", receiver)):
        keep = (verts[:, 2] > 0.01) & (verts[:, 2] < 0.23) & (verts[:, 0] > 0.03)
        pts = verts[keep]
        near = np.array([tree.find_nearest(v)[0] for v in pts])
        report[k] = dict(
            bounds=[verts.min(0).tolist(), verts.max(0).tolist()],
            median_offset_mm=(1000 * np.median(near - pts, axis=0)).tolist(),
            distance_mm=np.percentile(
                1000 * np.linalg.norm(near - pts, axis=1), (50, 95)
            ).tolist(),
        )
    for side, role in (("l", "eyeLeft"), ("r", "eyeRight")):
        ring = curves["crv_iris_" + side]
        report[role] = dict(
            native_center=p.rest[role].mean(0).tolist(),
            scan_iris=ring.mean(0).tolist(),
            radius_m=float(np.ptp(p.rest[role][:, 1]) / 2),
        )
    report["lip"] = curves["pt_lip_upper_inner_m"].tolist()
    (root / "capture-fit.json").write_text(json.dumps(report, indent=2))
    np.savez(root / "scan-landmarks.npz", **curves)
    print(report)
