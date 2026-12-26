# Irodori-TTS-500M-v3 Blackhole (TTNN) Porting Plan

## 1. Objective

Port **`Aratako/Irodori-TTS-500M-v3`** (MIT License, ~500M parameters, Rectified Flow DiT + `Semantic-DACVAE-Japanese-32dim` 48 kHz decoder) to **Tenstorrent Blackhole** via **TTNN / TT-Metalium**, and evaluate multi-card scaling across **1 → 2 → 4 × Blackhole p150a** (QSFP-DD 800G interconnect).

## 2. Staged Execution Roadmap (2–6 Months)

### Phase 0 (Completed in this repository)
- Numerical parity utilities (`PCC`, `RMSE`, `MaxAbsError`) and `RTF` calculation helpers.
- Estimated module-by-module memory footprint and operator risk audit (`scripts/audit_ops.py`).
- Standardized JSON benchmark schema and CI verification (`scripts/benchmark_baseline.py`).

### Phase 1 (Months 1–2): Single-Card Bring-Up (Blackhole p150a × 1)
1. Establish PyTorch FP32/BF16 reference outputs on Ubuntu 24.04/22.04 workstation (save reference tensors for each module).
2. Port modules incrementally to TTNN and assert **PCC >= 0.99** (investigate deviations immediately):
   - `TextEncoder` (Self-Attention + SwiGLU + RoPE)
   - `ReferenceLatentEncoder` (Self-Attention + SwiGLU + caching)
   - `DurationPredictor` (lightweight SwiGLU MLP)
   - `DiffusionTransformer` (Joint Attention, Low-Rank AdaLN, Half-RoPE, ODE loop)
3. **3-Stage `Semantic-DACVAE` Decoder Strategy**:
   - Stage 1: Keep decoder on host CPU to validate end-to-end audio synthesis immediately.
   - Stage 2: Fold WeightNorm and port `Conv1d` / `ConvTranspose1d` blocks and periodic activations to TTNN.
   - Stage 3: Profile and optimize bottleneck waveform kernels.

### Phase 2 (Months 3–4): Optimization & Multi-Card Scaling (1 → 2 → 4 × p150a)
- Trace/cache static ODE schedules and reference speaker latents.
- Target single-card **RTF < 1.0** (stretch goal **< 0.5**) with documented prompt length, ODE steps, and warmup conditions.
- Measure **1 → 2 → 4 card** scaling over QSFP-DD 800G:
  - Data-parallel throughput and latency under concurrent batch loads.
  - Communication overhead, memory usage, and board power draw (max 300 W/card, 12V-2x6).
  - End-to-end Japanese voice pipeline demo: **STT (Whisper) → Japanese LLM → Irodori-TTS**.

### Phase 3 (Months 5–6): Upstream Open-Source Contribution
- Publish reproducible inference scripts, benchmark logs, and consented/self-recorded audio samples.
- Submit **issues/PRs upstream to `tenstorrent/tt-metal`** (model demo, missing op reports/workarounds, and documentation improvements).
- Share Japanese technical write-ups (Zenn/Qiita) and hardware validation video reports.

## 3. Evaluation Matrix

| Metric | Target / Recording Requirement |
| --- | --- |
| Numerical parity (PCC) | `>= 0.99` per module vs. PyTorch reference |
| Real-Time Factor (RTF) | `< 1.0` baseline (stretch `< 0.5`) |
| Latency breakdown | TTFT, DiT ODE loop, DACVAE decode, total |
| Scaling efficiency | 1 → 2 → 4 × p150a throughput ratio & comm overhead |
| Hardware telemetry | Peak VRAM (32 GB/card), peak board power (W) |

## 4. Ethics & Compliance

- Zero-shot voice cloning tests use **self-recorded** or **explicitly consented** speech only.
- Follows the upstream MIT license and ethical restrictions documented in `Aratako/Irodori-TTS-500M-v3`.
