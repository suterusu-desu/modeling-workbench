"""Reference image and margin measurements."""


def rgb(path):
    from PIL import Image

    with Image.open(path) as source:
        rgba = source.convert("RGBA")
    out = Image.new("RGB", rgba.size, (59, 60, 62))
    out.paste(rgba, mask=rgba.getchannel("A"))
    return out


def margin_error(points, edge, camera, chart_x, target, *, profile=False):
    """Compare the visible material margin vertically over common chart columns."""
    import numpy as np

    line = points[edge]
    if profile:
        # In left profile only the near temporal branch leading away from the apex is visible.
        apex = line[:, 1].argmin()
        line = line[apex:] if line[-1, 0] > line[0, 0] else line[apex::-1]
    axis = 1 if profile else 0
    x = line[:, axis] * camera["scale"] + camera["offset"][0]
    y = -line[:, 2] * camera["scale"] + camera["offset"][1]
    order = np.argsort(x)
    take = (chart_x >= min(x)) & (chart_x <= max(x))
    if take.sum() < 3:
        raise ValueError("Insufficient overlapping material margin")
    delta = np.interp(chart_x[take], x[order], y[order]) - target[take]
    return dict(
        columns=int(take.sum()),
        mae_px=float(np.mean(abs(delta))),
        p95_px=float(np.quantile(abs(delta), 0.95)),
        bias_px=float(delta.mean()),
    )


def dialogue(root):
    """Use the single registered local speech recording for this performance."""
    recordings = sorted(root.glob("*.wav"))
    if len(recordings) != 1:
        raise ValueError("Expected one local WAV in the performance directory")
    return recordings[0]
