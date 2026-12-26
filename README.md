# Irodori-TTS-500M-v3 → Tenstorrent Blackhole (TTNN) Porting Prep

[![CI](https://github.com/nonnbiri-maru/irodori-tts-ttnn-port/actions/workflows/ci.yml/badge.svg)](https://github.com/nonnbiri-maru/irodori-tts-ttnn-port/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

日本語 / [English](#english)

---

## 日本語概要

日本語特化TTSモデル **`Aratako/Irodori-TTS-500M-v3`**（Rectified Flow DiT・約500Mパラメータ・MITライセンス）を **Tenstorrent Blackhole（TTNN / TT-Metalium）** へ移植し、**Blackhole p150a マルチカード構成（1→2→4枚・QSFP-DD 800G接続）** でスケーリング特性を検証するための **Phase 0（事前検証・ベースライン計測・演算監査）リポジトリ** です。

> **ステータス**: Phase 0 完了（数値検証・演算インベントリ・ベンチマーク基盤・移植計画の整備）。実機 Blackhole p150a 入手後、Phase 1（TTNN逐次移植）へ着手します。

### このリポジトリに含まれるもの

- **数値一致度（PCC）検証ユーティリティ** (`src/irodori_ttnn_bench/metrics.py`)
  - PyTorch参照実装とTTNN移植版の出力テンソル・波形を比較する Pearson Correlation Coefficient (PCC)、RMSE、Max Abs Error、RTF（Real-Time Factor）計算ツール
- **モデル構造・演算インベントリ監査スクリプト** (`scripts/audit_ops.py`)
  - 任意のPyTorchモデルまたは `safetensors` / `state_dict` チェックポイントから層別パラメータ数・想定メモリ使用量（FP32 / BF16 / INT8）・TTNN移植時の優先チェック演算（Conv1D、RMSNorm/LayerNorm、RoPE、SwiGLU 等）をJSON/Markdownで自動レポート化
- **ベンチマークハーネス** (`scripts/benchmark_baseline.py`)
  - テキスト長・ODEステップ数・ウォームアップ有無・バッチサイズを統一条件で記録し、TTFT / 総推論時間 / 音声長 / RTF / ピークメモリをJSON形式で出力（`--dry-run` モードで環境構築前にもパイプライン検証可能）
- **段階的移植計画・4枚スケーリング設計書** (`docs/ttnn-porting-plan.md`)
  - Text Encoder / Reference Latent Encoder / DiT / Duration Predictor / Semantic-DACVAE デコーダのTTNN化戦略、DACVAEの3段階フォールバック設計、および p150a × 4枚 でのデータ並列／音声対話パイプライン設計
- **ユニットテスト & GitHub Actions CI** (`tests/`, `.github/workflows/ci.yml`)

### 対象モデル情報

- **モデル**: [`Aratako/Irodori-TTS-500M-v3`](https://huggingface.co/Aratako/Irodori-TTS-500M-v3)（MIT License）
- **公式コード**: [`Aratako/Irodori-TTS`](https://github.com/Aratako/Irodori-TTS)（`main` ブランチは v5 向けのため、v3 再現時はチェックポイント・タグの対応を確認）
- **コーデック**: `Aratako/Semantic-DACVAE-Japanese-32dim`（32次元連続潜在、48kHz出力）
- **テキスト初期化**: `llm-jp/llm-jp-3-150m` ベースのトークン埋め込み + Self-Attention + SwiGLU + RoPE

### クイックスタート

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# テスト実行
pytest -v

# ベンチマークハーネス動作確認（ドライラン）
python scripts/benchmark_baseline.py --dry-run --output results/dryrun_baseline.json

# サンプル演算インベントリ監査（ダミー構成またはPyTorchモデル）
python scripts/audit_ops.py --preset irodori-v3 --output results/op_audit_irodori_v3.md
```

### 倫理的配慮

- 音声クローン機能（Zero-shot Voice Cloning）の検証は、**作成者本人の音声** または **明確な同意を得た音声** のみを使用します。
- 元のモデルカードに記載された倫理制限（無断のなりすまし・誤情報生成の禁止）を遵守し、検証時は SilentCipher 透かしの挙動も維持・記録します。

---

## English

Phase 0 preparation repository for porting **`Aratako/Irodori-TTS-500M-v3`** (a ~500M-parameter Japanese Rectified Flow DiT TTS model, MIT License) to **Tenstorrent Blackhole (TTNN / TT-Metalium)** and evaluating multi-card scaling across **Blackhole p150a (1→2→4 cards, QSFP-DD 800G)**.

### Highlights

- **PCC & Audio Metrics (`src/irodori_ttnn_bench/metrics.py`)**: Pearson Correlation Coefficient (PCC), RMSE, Max Absolute Error, and Real-Time Factor (RTF) helpers to validate numerical parity between PyTorch reference and TTNN implementations.
- **Operator Inventory Auditor (`scripts/audit_ops.py`)**: Estimates parameter footprint (FP32 / BF16 / INT8) and generates a TTNN bring-up checklist focusing on risk areas (1D convolutions in Semantic-DACVAE, RoPE/Half-RoPE, SwiGLU, Low-Rank AdaLN).
- **Reproducible Benchmark Harness (`scripts/benchmark_baseline.py`)**: Standardized measurement schema (prompt length, ODE steps, warmup, batch size, latency, audio duration, RTF) with a `--dry-run` mode for CI/pre-hardware verification.
- **Porting Roadmap (`docs/ttnn-porting-plan.md`)**: Staged bring-up plan covering single-card bring-up, 3-step DACVAE fallback strategy, multi-card p150a scaling benchmarks, and planned upstream `tt-metal` issues/PRs.

### Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
python scripts/benchmark_baseline.py --dry-run --output results/dryrun_baseline.json
python scripts/audit_ops.py --preset irodori-v3 --output results/op_audit_irodori_v3.md
```

### License

MIT License (matching `Aratako/Irodori-TTS-500M-v3`). See [LICENSE](LICENSE).
