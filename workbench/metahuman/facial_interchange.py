"""Read back the triangle-attached facial groom from its exported line primitives."""

import hashlib
from pathlib import Path
import numpy as np
from ..shape_rig import read_glb
from ..strand_validate import accessor
from ..strand_lss import yup
from ..tripo_workflow import packs


def verify(root, *, geometry="facial-hair.glb"):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    dst = root / "facial-hair"
    doc, blob = read_glb(dst / geometry)
    groups = {}
    first = 0
    with np.load(dst / "attachment.npz") as data:
        expected = {k[:-5] for k in data.files if k.endswith("_host")}
        if {m["name"] for m in doc["meshes"]} != expected:
            raise ValueError("Missing facial group")
        for mesh in doc["meshes"]:
            k = mesh["name"]
            (pr,) = mesh["primitives"]
            attrs = pr["attributes"]
            line = data[k]
            n, stations = line.shape[:2]

            def unpack(key):
                return accessor(doc, blob, attrs[key])

            for key, values in {
                "POSITION": yup(line).reshape(-1, 3),
                "_RADIUS": data[k + "_radius"].ravel(),
                "_STRAND": np.repeat(np.arange(first, first + n), stations),
                "_HOST": np.repeat(data[k + "_host"], stations),
                "_BIND": np.repeat(data[k + "_bind"], stations, axis=0),
            }.items():
                if not np.array_equal(unpack(key).reshape(values.shape), values):
                    raise ValueError(f"Facial groom readback failed for {k}/{key}")
            ix = accessor(doc, blob, pr["indices"]).reshape(n, stations - 1, 2)
            if not np.all(ix[:, :, 1] == ix[:, :, 0] + 1) or not np.array_equal(
                ix[:, :, 0], np.arange(n)[:, None] * stations + np.arange(stations - 1)
            ):
                raise ValueError("Non-contiguous LSS strand")
            length = np.linalg.norm(np.diff(line, axis=1), axis=2).sum(1) * 1000
            groups[k] = dict(
                strands=n,
                firstStrand=first,
                pointsPerStrand=stations,
                segments=n * (stations - 1),
                length_mm=[float(length.min()), float(length.max())],
            )
            first += n
    with np.load(Path(cfg["floor"]) / "lookdev/surface.npz") as s:
        tri_sha = hashlib.sha256(s["triangles"].astype("<u4").tobytes()).hexdigest()
    packs.write(
        dst / "groom.json",
        dict(
            schema="bureau.groom/1",
            geometry=geometry,
            axis="right-handed Y-up",
            units="metres",
            groups=groups,
            renderStrands=first,
            head={
                "dnaSHA256": cfg["dna_sha256"],
                "mesh": "Head",
                "lod": 0,
                "trianglesSHA256": tri_sha,
                "binding": "native triangle, barycentric coordinates and normal offset",
            },
            simulation="native triangle attachment",
            readback_passed=True,
        ),
    )
