"""Native triangle queries. All authoring coordinates are head-local metres, Z up."""

import numpy as np
import warp as wp

from ..strand_binding import unit


@wp.kernel
def _query(
    mesh: wp.uint64,
    a: wp.array(dtype=wp.vec3),
    direction: wp.array(dtype=wp.vec3),
    rays: int,
    faces: wp.array(dtype=int),
    weights: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    faces[i] = -1
    if rays == 1:
        q = wp.mesh_query_ray(mesh, a[i], direction[i], 2.0)
        if q.result:
            faces[i] = q.face
            weights[i] = wp.vec3(q.u, q.v, 1.0 - q.u - q.v)
    else:
        h = wp.mesh_query_point_no_sign(mesh, a[i], 2.0)
        if h.result:
            faces[i] = h.face
            weights[i] = wp.vec3(h.u, h.v, 1.0 - h.u - h.v)


class Surface:
    def __init__(self, xyz, tri):
        self.xyz = np.asarray(xyz, dtype="f4")
        self.tri = np.asarray(tri, dtype="i4")
        self.warp = wp.Mesh(
            wp.array(self.xyz, dtype=wp.vec3, device="cpu"),
            wp.array(self.tri.ravel(), dtype=int, device="cpu"),
        )
        pts = self.xyz[self.tri]
        self.normal = unit(np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]))

    def query(self, p, direction=None):
        p = np.ascontiguousarray(p, dtype="f4").reshape(-1, 3)
        dirs = (
            np.zeros((1, 3), "f4")
            if direction is None
            else np.ascontiguousarray(np.broadcast_to(direction, p.shape), dtype="f4")
        )
        host = wp.empty(len(p), dtype=int, device="cpu")
        bary = wp.zeros(len(p), dtype=wp.vec3, device="cpu")
        wp.launch(
            _query,
            dim=len(p),
            inputs=[
                self.warp.id,
                wp.array(p, dtype=wp.vec3, device="cpu"),
                wp.array(dirs, dtype=wp.vec3, device="cpu"),
                int(direction is not None),
                host,
                bary,
            ],
            device="cpu",
        )
        host, bc = host.numpy(), bary.numpy()
        hit = np.einsum("ij,ijk->ik", bc, self.xyz[self.tri[host]])
        return host, bc, hit

    def image_points(self, cam, pixels):
        m = np.asarray(cam["projection"])
        axis = np.asarray(cam["toward_camera"])
        plane = (np.asarray(pixels).reshape(-1, 2) - m[:, 3]) @ np.linalg.pinv(
            m[:, :3]
        ).T
        return self.query(plane + (0.65 - plane @ axis)[:, None] * axis, -axis)


def project(cam, p):
    m = np.array(cam["projection"])
    return np.asarray(p) @ m[:, :3].T + m[:, 3]
