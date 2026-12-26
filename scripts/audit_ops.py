#!/usr/bin/env python3
"""Generate a Phase 0 operator inventory and weight memory report for TTNN porting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from irodori_ttnn_bench.op_audit import IRODORI_V3_ESTIMATED_MODULES, build_summary_markdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit estimated Irodori-TTS-500M-v3 modules for TTNN bring-up."
    )
    parser.add_argument(
        "--preset",
        choices=["irodori-v3"],
        default="irodori-v3",
        help="Built-in architecture preset to report.",
    )
    parser.add_argument(
        "--format",
        choices=["markdown", "json"],
        default="markdown",
        help="Output report format.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output file path. Prints to stdout if omitted.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    modules = IRODORI_V3_ESTIMATED_MODULES
    if args.format == "json":
        content = json.dumps(
            {
                "preset": args.preset,
                "estimated": True,
                "modules": [m.to_dict() for m in modules],
            },
            indent=2,
            ensure_ascii=False,
        )
    else:
        content = build_summary_markdown(
            modules,
            title="Irodori-TTS-500M-v3 — Phase 0 Operator & Memory Audit",
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
        print(f"Wrote audit report to {args.output}")
    else:
        print(content)


if __name__ == "__main__":
    main()
