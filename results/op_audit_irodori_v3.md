# Irodori-TTS-500M-v3 — Phase 0 Operator & Memory Audit

> **Note**: Per-module parameter numbers below are Phase 0 planning estimates grounded in the public `Aratako/Irodori-TTS-500M-v3` model card (~500M backbone + separate `Semantic-DACVAE-Japanese-32dim` codec). Run with `--checkpoint` once weights are downloaded locally to record exact tensor counts.

## Module Breakdown & Weight Memory Estimates

| Module | Role | Est. Params (M) | FP32 (GiB) | BF16 (GiB) | INT8 (GiB) | TTNN Risk |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `TextEncoder` | llm-jp-3-150m-initialized embeddings + Self-Attention + SwiGLU + RoPE | 150.0 | 0.559 | 0.279 | 0.140 | Low |
| `ReferenceLatentEncoder` | Patched reference audio latent conditioning via Self-Attention + SwiGLU | 40.0 | 0.149 | 0.075 | 0.037 | Low |
| `DiffusionTransformer (RF-DiT)` | Joint-attention DiT blocks with Low-Rank AdaLN, Half-RoPE, and SwiGLU MLPs | 300.0 | 1.118 | 0.559 | 0.279 | Medium |
| `DurationPredictor` | Stacked SwiGLU MLP predicting output latent length from text + conditioning | 10.0 | 0.037 | 0.019 | 0.009 | Low |
| `SemanticDACVAEDecoder` | 32-dim continuous latent -> 48kHz waveform reconstruction (separate codec repo) | 40.0 | 0.149 | 0.075 | 0.037 | High |
| **Total** | — | **540.0** | **2.012** | **1.006** | **0.503** | — |

## Priority Operators & Bring-Up Fallback Plan

### `TextEncoder` (Risk: Low)
- **Key ops**: `Embedding`, `Linear`, `RMSNorm/LayerNorm`, `RoPE`, `SDPA`, `SwiGLU`
- **Strategy**: Direct TTNN mapping using existing Transformer primitives.

### `ReferenceLatentEncoder` (Risk: Low)
- **Key ops**: `Linear`, `RMSNorm/LayerNorm`, `RoPE`, `SDPA`, `SwiGLU`
- **Strategy**: Direct TTNN mapping; cache encoded speaker latents across requests.

### `DiffusionTransformer (RF-DiT)` (Risk: Medium)
- **Key ops**: `JointAttention`, `LowRankAdaLN`, `HalfRoPE`, `SwiGLU`, `ODE_EulerLoop`
- **Strategy**: Verify Half-RoPE rotary slicing and Low-Rank AdaLN modulation in isolation; consider trace caching across fixed ODE step schedules.

### `DurationPredictor` (Risk: Low)
- **Key ops**: `Linear`, `SiLU/SwiGLU`, `Pooling`
- **Strategy**: Host CPU acceptable during early bring-up due to tiny compute cost.

### `SemanticDACVAEDecoder` (Risk: High)
- **Key ops**: `Conv1d`, `ConvTranspose1d`, `Snake/PeriodicActivation`, `WeightNorm`
- **Strategy**: 3-stage plan: (1) CPU fallback for E2E audio validation -> (2) fold WeightNorm and port Conv1d/ConvTranspose1d blocks to TTNN -> (3) profile and optimize bottleneck waveform kernels.

## Hardware Fit Check (Blackhole p150a)

- Single **Blackhole p150a** provides **32 GB GDDR6 (512 GB/s)**, giving abundant headroom for BF16/FP32 weights (~1.0–2.1 GiB) plus KV/activation buffers.
- **4× Blackhole p150a** (128 GB GDDR6 total, QSFP-DD 800G × 4 ports) targets data-parallel batch scaling (1→2→4 cards) and a multi-model Japanese voice pipeline (STT + LLM + Irodori-TTS).
