import argparse
from pathlib import Path
from .audit import measure, read


def main():
    p = argparse.ArgumentParser(description="Offline photographic likeness gate")
    p.add_argument("case", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--phase", choices=("face", "full"), default="full")
    args = p.parse_args()
    result = measure(read(args.case), args.output, args.baseline, args.phase)
    print(
        f"{args.output / 'audit.json'}: {len(result['failures'])} failed checks",
        flush=True,
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
