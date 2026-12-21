"""Command-line entry point for optimization cases."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .case_runner import run_case


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="whistle-opt")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run an optimization case")
    run.add_argument("case_directory", type=Path)
    run.add_argument("--resume", action="store_true", help="Resume a trusted local checkpoint")
    args = parser.parse_args(argv)
    try:
        result = run_case(args.case_directory, resume=args.resume)
    except KeyboardInterrupt:
        print("Interrupted; resume from the last completed generation with --resume.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"whistle-opt: {exc}", file=sys.stderr)
        return 1
    print(f"Finished: {result['stop_reason']}; cost={result['snapped']['total_cost']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())