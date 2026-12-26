from __future__ import annotations

import numpy as np
import pytest

from irodori_ttnn_bench.metrics import (
    compute_max_abs_error,
    compute_pcc,
    compute_rmse,
    compute_rtf,
    evaluate_parity,
)


def test_pcc_identical_arrays() -> None:
    arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    assert compute_pcc(arr, arr) == pytest.approx(1.0)


def test_pcc_linearly_scaled_arrays() -> None:
    arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    assert compute_pcc(arr, arr * 2.5 - 1.0) == pytest.approx(1.0)


def test_pcc_anti_correlated_arrays() -> None:
    arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    assert compute_pcc(arr, -arr) == pytest.approx(-1.0)


def test_rmse_and_max_abs_error() -> None:
    ref = np.array([0.0, 1.0, 2.0])
    cand = np.array([0.0, 1.5, 1.0])
    assert compute_rmse(ref, cand) == pytest.approx(np.sqrt((0.0 + 0.25 + 1.0) / 3.0))
    assert compute_max_abs_error(ref, cand) == pytest.approx(1.0)


def test_compute_rtf() -> None:
    assert compute_rtf(1.5, 3.0) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        compute_rtf(-0.1, 3.0)
    with pytest.raises(ValueError):
        compute_rtf(1.0, 0.0)


def test_evaluate_parity_pass_and_fail() -> None:
    rng = np.random.default_rng(7)
    ref = rng.standard_normal((16, 32))
    close = ref + rng.normal(0.0, 0.01, size=ref.shape)
    noisy = ref + rng.normal(0.0, 2.0, size=ref.shape)

    passed = evaluate_parity("dit_block_0", ref, close, threshold_pcc=0.99)
    failed = evaluate_parity("dacvae_decoder", ref, noisy, threshold_pcc=0.99)

    assert passed.passed is True
    assert passed.num_elements == 512
    assert failed.passed is False
