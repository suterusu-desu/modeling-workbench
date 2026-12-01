"""LevelSetUDF Chamfer operator using exact nearest neighbours and torch scatter gradients."""

import numpy as np
from scipy.spatial import cKDTree


def forward(x, y):
    import torch

    def nearest(a, b):
        ac = a.detach().cpu().numpy()
        bc = b.detach().cpu().numpy()
        i = np.stack(
            [
                cKDTree(cloud).query(query)[1]
                for query, cloud in zip(ac, bc, strict=True)
            ]
        )
        idx = torch.as_tensor(i, device=a.device, dtype=torch.long)
        delta = a - b.gather(1, idx[..., None].expand_as(a))
        return (delta * delta).sum(-1), idx.to(torch.int32)

    dx, ix = nearest(x, y)
    dy, iy = nearest(y, x)
    return dx, dy, ix, iy


def backward(x, y, ix, iy, gx, gy):
    i = ix.long()[..., None].expand_as(x)
    j = iy.long()[..., None].expand_as(y)
    a = 2 * gx[..., None] * (x - y.gather(1, i))
    b = 2 * gy[..., None] * (y - x.gather(1, j))
    return a.scatter_add(1, j, -b), b.scatter_add(1, i, -a)


def spike(levelset, destination):
    """Exercise the upstream autograd function and its required GPU rasterizer."""
    import importlib
    import sys
    from pathlib import Path

    import torch

    from ..tripo_workflow.packs import write

    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(levelset).resolve()))
    sys.modules["chamfer"] = sys.modules[__name__]
    original = importlib.import_module("extensions.chamfer_dist")
    rng = torch.Generator(device="cuda").manual_seed(764)
    x = torch.rand(2, 48, 3, device="cuda", generator=rng, requires_grad=True)
    y = torch.rand(2, 67, 3, device="cuda", generator=rng, requires_grad=True)
    value = original.ChamferDistanceL2()(x, y)
    d = torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist").square()
    gold = d.amin(-1).mean() + d.amin(-2).mean()
    da = torch.autograd.grad(value, (x, y))
    db = torch.autograd.grad(gold, (x, y))
    grad = max(float((a - b).abs().max()) for a, b in zip(da, db, strict=True))
    error = float((value - gold).detach().abs())
    if max(grad, error) > 1e-6:
        raise RuntimeError("Chamfer disagrees with torch reference")
    result = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "chamfer_error": error,
        "gradient_max_error": grad,
        "geometry_inputs": [],
    }
    try:
        from pytorch3d import _C

        result.update(status="rasterizer available", rasterizer=_C.__file__)
    except ImportError as e:
        result.update(
            status="blocked",
            stage="preprocessing/render_mesh_2d.py requires the PyTorch3D native mesh rasterizer",
            error=str(e),
        )
    write(dest / "admission.json", result)
    print(result)
