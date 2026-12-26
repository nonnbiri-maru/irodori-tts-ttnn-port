"""Utilities for Phase 0 verification of Irodori-TTS-500M-v3 on Tenstorrent Blackhole (TTNN)."""

from irodori_ttnn_bench.metrics import (
    ParityReport,
    compute_max_abs_error,
    compute_pcc,
    compute_rmse,
    compute_rtf,
    evaluate_parity,
)

__all__ = [
    "ParityReport",
    "compute_max_abs_error",
    "compute_pcc",
    "compute_rmse",
    "compute_rtf",
    "evaluate_parity",
]
