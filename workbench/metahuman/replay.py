"""Verify the rendered control track in a standalone OpenRigLogic process."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .runtime import Runtime


def verify(bindings, dna, directory):
    root = Path(directory)
    receipt = json.loads((root / "performance.json").read_text())
    inputs = np.load(root / "performance.npz")
    rt = Runtime(bindings, dna)
    if list(inputs["names"]) != rt.names:
        raise ValueError("Control ordering differs from the rendered DNA")
    h = hashlib.sha256()
    for row in inputs["controls"]:
        for channel in rt.evaluate(dict(zip(rt.names, row, strict=True))):
            h.update(np.asarray(channel, dtype="<f4").tobytes())
    dna_hash = hashlib.sha256(Path(dna).read_bytes()).hexdigest()
    if h.hexdigest() != receipt["output_sha256"] or dna_hash != receipt["dna_sha256"]:
        raise ValueError("Raw native outputs differ from the rendered performance")
    import sys

    result = dict(
        runtime=rt.version,
        blender_loaded="bpy" in sys.modules,
        frames=len(inputs["controls"]),
        families=["joints", "PSD", "blendshapes", "animated_maps"],
        dna_sha256=dna_hash,
        output_sha256=h.hexdigest(),
    )
    (root / "native-replay.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import sys

    print(verify(*sys.argv[1:]))
