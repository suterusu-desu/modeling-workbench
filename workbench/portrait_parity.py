"""Matched-camera image measurement and review."""
import json
from pathlib import Path


def compare(source, fitted, output):
    """L1, signed channel drift and local luminance SSIM over the union silhouette."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import gaussian_filter

    def load(path):
        with Image.open(path) as im:
            if im.mode != "RGBA":
                raise ValueError("Expected RGBA renders with transparent film")
            rgba = np.asarray(im, dtype=float) / 255
        alpha = rgba[..., 3:]
        return rgba[..., :3] * alpha + 0.5 * (1 - alpha), alpha[..., 0]

    a, alpha = load(source)
    b, beta = load(fitted)
    if a.shape != b.shape:
        raise ValueError("Render dimensions differ")
    mask = np.maximum(alpha, beta) > 0
    if not mask.any() or not alpha.any() or not beta.any():
        raise ValueError("Empty portrait arm")
    ya, yb = (rgb @ [0.2126, 0.7152, 0.0722] for rgb in (a, b))
    def smooth(x):
        return gaussian_filter(x, sigma=1.5, radius=5)
    ma, mb = smooth(ya), smooth(yb)
    va, vb = smooth(ya**2) - ma**2, smooth(yb**2) - mb**2
    cov = smooth(ya * yb) - ma * mb
    ssim = ((2 * ma * mb + .01**2) * (2 * cov + .03**2) /
            ((ma**2 + mb**2 + .01**2) * (va + vb + .03**2)))
    delta = b - a
    l1 = abs(delta).mean(axis=2)
    # Fixed scale across views, black at zero and white at full-range error.
    heat = np.clip(l1[..., None] * 3 - np.array([0, 1, 2]), 0, 1)
    Image.fromarray(np.rint(255 * heat).astype("uint8")).save(output)
    return dict(foreground_pixels=int(mask.sum()), L1=float(l1[mask].mean()), SSIM=float(ssim[mask].mean()),
                mean_delta_RGB_8bit=(255 * delta[mask].mean(axis=0)).tolist())


def front_frame_from_silhouette(render, preview, center, width):
    """Calibrate an orthographic front view from paired silhouette rows in the source preview."""
    import numpy as np
    from PIL import Image
    from scipy.optimize import least_squares
    from scipy.ndimage import label

    with Image.open(render) as im:
        if im.mode != "RGBA":
            raise ValueError("Registered source render needs alpha")
        a = np.asarray(im)[..., 3] >= 128
    with Image.open(preview) as im:
        b = np.asarray(im.convert("RGB"), dtype="int16")
    if a.shape != b.shape[:2] or a.shape[0] != a.shape[1]:
        raise ValueError("Front calibration requires equal square images")
    colors, counts = np.unique(np.vstack((b[:, 0], b[:, -1])), axis=0, return_counts=True)
    background = colors[counts.argmax()]
    b = np.max(abs(b - background), axis=2) > 2
    def spans(mask):
        labels, n = label(mask)
        if not n:
            raise ValueError("Missing silhouette")
        region = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
        y = np.flatnonzero(region.any(1))
        return y, np.c_[region[y].argmax(1), mask.shape[1] - 1 - region[y, ::-1].argmax(1)]
    sy, edges = spans(a)
    ty, target = spans(b)
    def residual(params):
        scale, dx, dy = params
        rows = (ty - dy) / scale
        projected = np.column_stack([np.interp(rows, sy, side) for side in edges.T])
        return (projected * scale + dx - target).ravel()
    # Initialize from the widest head section, then fit both full contours robustly.
    sw, tw = np.ptp(edges, axis=1), np.ptp(target, axis=1)
    i, j = sw.argmax(), tw.argmax()
    scale = tw[j] / sw[i]
    initial = [scale, target[j].mean() - scale * edges[i].mean(), ty[j] - scale * sy[i]]
    fit = least_squares(residual, initial, bounds=([0.25, -a.shape[1], -a.shape[0]],
                        [4, a.shape[1], a.shape[0]]), loss="soft_l1")
    scale, dx, dy = fit.x
    side = a.shape[0]
    origin = (side - 1) / 2
    new_width = width / scale
    c = np.asarray(center).copy().astype(float)
    c[0] -= (dx + (scale - 1) * origin) * new_width / side
    c[2] += (dy + (scale - 1) * origin) * new_width / side
    return {"center": c.tolist(), "width": float(new_width),
            "silhouette_p95_pixels": float(np.quantile(abs(fit.fun), .95)),
            "silhouette_median_pixels": float(np.median(abs(fit.fun))),
            "rows": len(ty)}


def write_review(output, *, findings, galleries, tables, evidence, title, movies=(), native_pixels=False):
    """Publish diagnostic triplets and their measurements as a portable local HTML page."""
    from html import escape
    from urllib.parse import quote
    output = Path(output)
    def link(path, label):
        href = quote(str(path).replace("\\", "/"), safe="/.-")
        return f'<a href="{href}">{escape(label)}</a>'
    def panel(path, label):
        href = quote(str(path).replace("\\", "/"), safe="/.-")
        return (f'<figure><a href="{href}"><img loading="lazy" src="{href}" alt="{escape(label)}"></a>'
                f'<figcaption>{escape(label)}</figcaption></figure>')
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>'+escape(title)+'</title><style>'
            'body{font:16px/1.5 system-ui,sans-serif;background:#191b1e;color:#eee;margin:auto;max-width:1400px;padding:2rem}'
            'h1,h2,h3{line-height:1.2}h2{margin-top:2.5rem}li{margin:.35rem 0}figure{margin:0;min-width:0}'
            '.row{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(230px,100%),1fr));gap:12px}'
            'img{display:block;width:100%;background:#999}figcaption,small{color:#c5c9cb}a{color:#9bcdf4}'
            'table{border-collapse:collapse}td,th{border-bottom:1px solid #555;text-align:left;vertical-align:top;padding:.4rem .8rem}'
            '.scroll{overflow-x:auto}details{margin:1rem 0}summary{cursor:pointer;color:#9bcdf4}</style><main><h1>'+escape(title)+'</h1>']
    if native_pixels:
        html.append('<style>.row img{width:auto;max-width:100%}</style>')
    html.append('<ul>'+''.join('<li>'+escape(x)+'</li>' for x in findings)+'</ul>')
    for caption, path in movies:
        href = quote(str(path).replace(chr(92), "/"), safe="/.-")
        html.append('<h2>'+escape(caption)+'</h2><video style="width:100%;max-height:80vh" controls muted loop playsinline preload="metadata" src="'+href+'"></video>')
    if tables:
        html.append('<details><summary>Measurements and workbench audit</summary>')
    for heading, headers, rows in tables:
        html.append('<h2>'+escape(heading)+'</h2><div class="scroll"><table><thead><tr>'+
                    ''.join('<th>'+escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+
                    ''.join('<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in row)+'</tr>' for row in rows)+
                    '</tbody></table></div>')
    if tables:
        html.append("</details>")
    for heading, description, rows in galleries:
        html.append('<h2>'+escape(heading)+'</h2><p>'+escape(description)+'</p>')
        for label, images in rows:
            html.append('<h3>'+escape(label)+'</h3><div class="row">'+
                        ''.join(panel(path, caption) for path, caption in images)+'</div>')
    html.append('<h2>Evidence</h2><ul>'+''.join('<li>'+link(path,label)+'</li>' for path,label in evidence)+'</ul></main></html>')
    output.write_text("\n".join(html), encoding="utf-8")
