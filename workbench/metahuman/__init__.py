"""MetaHuman DNA authoring, evaluation and visual review for realistic human characters."""


def evaluate(root, dna, bindings, output):
    """Reopen DNA in the installed runtime and inspect all LOD0 output families."""
    import json
    from pathlib import Path

    from ..trials import run_native
    from ..workspace import local

    source = local(root, dna).resolve(strict=True)
    target = local(root, output)
    target.mkdir(parents=True, exist_ok=True)
    run_native(None, "from workbench.metahuman.smoke import run; run(*sys.argv[-4:], frames=[0], resolution=128, samples=1)",
               [Path(bindings).resolve(strict=True), source, target, target], threads=4, timeout=600)
    return json.loads((target / "evaluation.json").read_text())
