import argparse
from pathlib import Path


def arguments(p):
    p.add_argument("case", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--phase", choices=("face", "full"), default="full")
    return p


def execute(args):
    from .audit import measure, read

    result = measure(read(args.case), args.output, args.baseline, args.phase)
    return {
        "passed": result["passed"],
        "report": str(args.output / "audit.json"),
        "failures": result["failures"],
    }


def main():
    args = arguments(
        argparse.ArgumentParser(description="Offline photographic likeness gate")
    ).parse_args()
    result = execute(args)
    print(
        f"{args.output / 'audit.json'}: {len(result['failures'])} failed checks",
        flush=True,
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
