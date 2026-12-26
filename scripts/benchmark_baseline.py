#!/usr/bin/env python3
"""Standardized baseline benchmark harness for Irodori-TTS-500M-v3 porting verification.

In --dry-run mode, runs a deterministic NumPy synthetic verification pass so CI and
pre-hardware environments can validate the reporting schema and PCC/RTF calculations.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from irodori_ttnn_bench.metrics import compute_rtf, evaluate_parity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run standardized TTS benchmark & PCC verification harness."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run synthetic verification pass without downloading model weights.",
    )
    parser.add_argument("--ode-steps", type=int, default=24, help="Rectified Flow ODE steps.")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size.")
    parser.add_argument("--num-cards", type=int, default=1, help="Target device count (1/2/4).")
    parser.add_argument(
        "--prompt",
        type=str,
        default="こんにちは。これはBlackhole移植検証用のテスト音声です。",
        help="Japanese test prompt.",
    )
    parser.add_argument("--output", type=Path, default=None, help="JSON output path.")
    return parser.parse_args()


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    sample_rate_hz = 48_000
    simulated_audio_sec = 4.0

    t0 = time.perf_counter()
    ref_latents = rng.standard_normal((100, 32), dtype=np.float32)
    cand_latents = ref_latents + rng.normal(0.0, 0.015, size=ref_latents.shape).astype(np.float32)
    elapsed_sec = time.perf_counter() - t0

    parity = evaluate_parity(
        module_name="synthetic_latent_check",
        reference=ref_latents,
        candidate=cand_latents,
        threshold_pcc=0.99,
    )

    return {
        "mode": "dry-run",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "config": {
            "model_id": "Aratako/Irodori-TTS-500M-v3",
            "codec_id": "Aratako/Semantic-DACVAE-Japanese-32dim",
            "sample_rate_hz": sample_rate_hz,
            "prompt_chars": len(args.prompt),
            "ode_steps": args.ode_steps,
            "batch_size": args.batch_size,
            "num_cards": args.num_cards,
        },
        "metrics": {
            "harness_overhead_sec": round(elapsed_sec, 6),
            "audio_duration_sec": simulated_audio_sec,
            "rtf_note": "Dry-run uses synthetic harness timing, not model inference timing.",
            "synthetic_rtf": round(compute_rtf(elapsed_sec, simulated_audio_sec), 6),
        },
        "parity_checks": [parity.to_dict()],
    }


def main() -> None:
    args = parse_args()
    if not args.dry_run:
        raise SystemExit(
            "Real inference requires PyTorch + Aratako/Irodori-TTS-500M-v3 weights locally.\n"
            "Pass --dry-run to validate the benchmark schema and PCC/RTF pipeline."
        )

    report = run_dry_run(args)
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
        print(f"Wrote benchmark report to {args.output}")
    else:
        print(payload)


if __name__ == "__main__":
    main()
