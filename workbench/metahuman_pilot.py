"""Export and review the two static mesh inputs for a MetaHuman Identity conform."""

import argparse
import html
import json
from pathlib import Path


def render_index(root):
    root = Path(root)
    area = root / "input"
    source = json.loads((area / "export.json").read_text())
    measurements = json.loads((area / "reopen.json").read_text())
    appearance = json.loads((area / "appearance.json").read_text())
    panels = []
    for key, values in measurements.items():
        filename = Path(source["candidates"][key]["path"]).name
        title = html.escape(key.replace("-", " ").title())
        panels.append(
            f'<h2><a href="input/{html.escape(filename)}">{title} FBX</a></h2>'
            f"<p>Reopened chin to crown {values['reopened_crown_to_nearest_menton_cm']:.2f} cm.</p>"
        )
        for view in ("front", "three-quarter", "left-profile"):
            name = key + "-" + view
            panels.append(
                f"<h3>{view.title()} · SSIM {appearance[name]['SSIM']:.4f}</h3><section>"
            )
            for stem, caption in (
                ("native-", "Native source"),
                ("", "Reopened FBX"),
                ("diff-", "Absolute pixel difference"),
            ):
                path = f"input/{stem}{name}.png"
                panels.append(
                    f'<figure><a href="{path}"><img src="{path}" alt="{caption}"></a>'
                    f"<figcaption>{caption}</figcaption></figure>"
                )
            panels.append("</section>")
    smoke = root / "ada-smoke"
    if (smoke / "living-blink.mp4").is_file():
        panels.insert(
            0,
            "<h2>Ada · LOD0</h2><p>80 ms close, 35 ms hold, 165 ms open. The right eye follows by 5 ms.</p>"
            '<video controls loop muted preload="auto" poster="ada-smoke/frames/0000.png" src="ada-smoke/living-blink.mp4"></video> '
            "<button onclick=\"document.querySelector('video').playbackRate=0.25\">¼ speed</button> "
            "<button onclick=\"document.querySelector('video').playbackRate=1\">Real time</button> "
            '<a href="ada-smoke/evaluation.json">Rig evaluation</a>',
        )
    if (area / "unreal-verified.json").is_file():
        panels.insert(
            0,
            '<p><a href="input/unreal-verified.json">Unreal static mesh verification</a> · '
            '<a href="input/reopen.json">Blender reimport and embedded textures</a></p>',
        )
    (root / "review.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>MetaHuman conform pilot</title>'
        "<style>body{font:16px system-ui;background:#222426;color:#eee;max-width:1180px;margin:auto;padding:2rem}"
        "section{display:flex;gap:8px}figure{margin:0;flex:1}img{width:100%}video{width:min(448px,100%);display:block}"
        "a{color:#a7d8ed}figcaption{margin:.4rem 0 1rem}</style><h1>MetaHuman conform pilot</h1>"
        + "".join(panels),
        encoding="utf-8",
    )


def main():
    from .conform_export import prepare_maps
    from .conform_review import compare_views
    from .trials import run_native

    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "scene",
        "fit",
        "neutral-maps",
        "optical-left",
        "optical-right",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    guide = json.loads(args.fit.read_text())["source_skin"]
    optics = {
        "L": str(args.optical_left.resolve()),
        "R": str(args.optical_right.resolve()),
    }
    prepare_maps(guide, args.neutral_maps, optics, out / "textures")
    run_native(
        None,
        "import json; from workbench.conform_export import export_pair; "
        "from workbench.conform_review import reopen,native_controls; "
        "scene,fit,optics,out,prefix,guide=sys.argv[-6:]; "
        "export_pair(scene,fit,json.loads(optics),out,prefix); "
        "reopen(out); native_controls(out,json.loads(guide))",
        [
            args.scene.resolve(),
            args.fit.resolve(),
            json.dumps(optics),
            out,
            args.prefix,
            json.dumps(guide),
        ],
        threads=8,
        timeout=600,
    )
    compare_views(out)
    if out.name == "input":
        render_index(out.parent)


if __name__ == "__main__":
    main()
