"""Run the live Bureau model example and its pack-aware runtime admission on CPU."""

import json
import os
import subprocess
from pathlib import Path

from .trials import fingerprint


def inspect(
    checkout,
    cache,
    pack,
    model,
    *,
    build_wrapper=None,
    target_dir=None,
    executable=None,
    who="codex-hero-export",
    require_raw_clean=False,
):
    """Run live Bureau hero_inspect on the model and pack. Reuses executable when supplied."""
    import sys

    checkout = Path(checkout).resolve(strict=True)
    cache = Path(cache).resolve()
    if executable is not None:
        exe = Path(executable).resolve(strict=True)
    else:
        target = Path(target_dir).resolve() if target_dir is not None else cache / "target"
        env = {
            **os.environ,
            "CARGO_TARGET_DIR": str(target),
            "CARGO_INCREMENTAL": "0",
            "CARGO_PROFILE_DEV_DEBUG": "0",
            "CARGO_BUILD_JOBS": "1",
        }
        command = [
            "cargo",
            "build",
            "--locked",
            "--offline",
            "-j",
            "1",
            "-p",
            "bureau_world",
            "--no-default-features",
            "--features",
            "hero",
            "--example",
            "hero_inspect",
        ]
        if build_wrapper:
            command = [
                sys.executable,
                "-I",
                str(Path(build_wrapper).resolve(strict=True)),
                "--who",
                who,
                "--label",
                "Inspect hero pack",
                "--target",
                str(target),
                "--source-guard",
                "--one-shot",
                "--",
                *command,
            ]
        subprocess.run(command, cwd=checkout, env=env, check=True, timeout=1800)
        exe = (
            target
            / "debug/examples"
            / ("hero_inspect.exe" if os.name == "nt" else "hero_inspect")
        )

    def run(path):
        return subprocess.run(
            [exe, path],
            capture_output=True,
            check=False,
            text=True,
            encoding="utf8",
            errors="replace",
            timeout=120,
        )

    meshes = run(model)
    mounted = run(pack)
    result = {
        "raw_example": meshes.stdout + meshes.stderr,
        "raw_exit": meshes.returncode,
        "pack_open": mounted.stdout + mounted.stderr,
        "pack_exit": mounted.returncode,
        "consumer_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
        ).strip(),
        "source_sha256": {
            p.relative_to(checkout).as_posix(): fingerprint(p)
            for p in [
                checkout / "crates/world/examples/hero_inspect.rs",
                *sorted((checkout / "crates/world/src/hero").glob("*.rs")),
            ]
        },
        "executable_sha256": fingerprint(exe),
        "executable": str(exe),
    }
    if (
        meshes.returncode
        or "unreadable:" in result["raw_example"]
        or (require_raw_clean and "meets the hero contract" not in result["raw_example"])
        or mounted.returncode
        or "0 refusal reasons;" not in result["pack_open"]
    ):
        raise ValueError(json.dumps(result, indent=2))
    return result


def control_map(checkout, cache, controls, source=None):
    """Prefer a private extracted declaration; otherwise use Bureau's own typed table."""
    if source:
        data = json.loads(Path(source).read_text(encoding="utf8"))
        origin = fingerprint(source)
    else:
        table = Path(checkout) / "crates/character/src/face/map.rs"
        contents = table.read_text(encoding="utf8")
        begin = contents.index("const fn both(")
        end = (
            contents.index(
                "\n];", contents.index("pub const DEFAULT_ARKIT_TO_DNA", begin)
            )
            + 3
        )
        # Compile upstream's expressions, including shared coefficients and bilateral
        # expansion. No transcription of a mapping asset enters the workbench.
        from tempfile import TemporaryDirectory

        Path(cache).mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as directory:
            program = Path(directory) / "dump.rs"
            program.write_text(
                contents[begin:end]
                + """
fn main() {
    for &(source, targets) in DEFAULT_ARKIT_TO_DNA {
        for &(target, weight) in targets { println!("{source}\\t{target}\\t{weight}"); }
    }
}
""",
                encoding="utf8",
            )
            exe = program.with_suffix(".exe" if os.name == "nt" else ".bin")
            subprocess.run(["rustc", program, "-o", exe], check=True, timeout=90)
            rows = subprocess.check_output(
                [exe], encoding="utf8", timeout=15
            ).splitlines()
        mapping = {}
        for row in rows:
            key, name, weight = row.split("\t")
            mapping.setdefault(key, {})[name] = float(weight)
        data = {
            "format": "bureau.control-map/1",
            "from": "arkit",
            "to": "dna",
            "map": mapping,
        }
        origin = "Bureau authored default / " + fingerprint(table)
    import math

    if (
        set(data) != {"format", "from", "to", "map"}
        or data["format"] != "bureau.control-map/1"
        or data["from"] != "arkit"
        or data["to"] != "dna"
        or len(data["map"]) != 52
    ):
        raise ValueError("Expected a 52-source ARKit to DNA control map")
    for weights in data["map"].values():
        if (
            not weights
            or set(weights) - set(controls)
            or not all(math.isfinite(v) for v in weights.values())
        ):
            raise ValueError(
                "A control-map target or coefficient is invalid for this DNA"
            )
    return data, origin
