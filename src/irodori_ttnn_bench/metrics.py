"""Numerical parity and inference latency metrics for TTS porting verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ParityReport:
    """Summary of numerical parity between a PyTorch reference tensor and a target output."""

    module_name: str
    pcc: float
    rmse: float
    max_abs_error: float
    num_elements: int
    threshold_pcc: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_flat_float64(values: np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Input array must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input array contains NaN or Inf values.")
    return arr


def compute_pcc(reference: np.ndarray | list[float], candidate: np.ndarray | list[float]) -> float:
    """Compute Pearson Correlation Coefficient (PCC), matching Tenstorrent bring-up checks."""
    ref = _to_flat_float64(reference)
    cand = _to_flat_float64(candidate)
    if ref.shape != cand.shape:
        raise ValueError(f"Shape mismatch: reference={ref.shape}, candidate={cand.shape}")

    ref_centered = ref - np.mean(ref)
    cand_centered = cand - np.mean(cand)
    denom = np.linalg.norm(ref_centered) * np.linalg.norm(cand_centered)
    if denom == 0.0:
        return 1.0 if np.allclose(ref, cand) else 0.0
    pcc = float(np.dot(ref_centered, cand_centered) / denom)
    return float(np.clip(pcc, -1.0, 1.0))


def compute_rmse(reference: np.ndarray | list[float], candidate: np.ndarray | list[float]) -> float:
    """Compute Root Mean Square Error (RMSE)."""
    ref = _to_flat_float64(reference)
    cand = _to_flat_float64(candidate)
    if ref.shape != cand.shape:
        raise ValueError(f"Shape mismatch: reference={ref.shape}, candidate={cand.shape}")
    return float(np.sqrt(np.mean((ref - cand) ** 2)))


def compute_max_abs_error(
    reference: np.ndarray | list[float], candidate: np.ndarray | list[float]
) -> float:
    """Compute maximum absolute element-wise error."""
    ref = _to_flat_float64(reference)
    cand = _to_flat_float64(candidate)
    if ref.shape != cand.shape:
        raise ValueError(f"Shape mismatch: reference={ref.shape}, candidate={cand.shape}")
    return float(np.max(np.abs(ref - cand)))


def compute_rtf(inference_time_sec: float, audio_duration_sec: float) -> float:
    """Compute Real-Time Factor (RTF = inference_time / audio_duration). Lower is faster."""
    if inference_time_sec < 0:
        raise ValueError("inference_time_sec must be non-negative.")
    if audio_duration_sec <= 0:
        raise ValueError("audio_duration_sec must be strictly positive.")
    return float(inference_time_sec / audio_duration_sec)


def evaluate_parity(
    module_name: str,
    reference: np.ndarray | list[float],
    candidate: np.ndarray | list[float],
    threshold_pcc: float = 0.99,
) -> ParityReport:
    """Evaluate numerical parity for a single model module output."""
    ref = _to_flat_float64(reference)
    cand = _to_flat_float64(candidate)
    pcc = compute_pcc(ref, cand)
    rmse = compute_rmse(ref, cand)
    max_abs = compute_max_abs_error(ref, cand)
    return ParityReport(
        module_name=module_name,
        pcc=pcc,
        rmse=rmse,
        max_abs_error=max_abs,
        num_elements=int(ref.size),
        threshold_pcc=threshold_pcc,
        passed=bool(pcc >= threshold_pcc),
    )
