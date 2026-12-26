"""Operator inventory and memory footprint estimation helpers for TTNN bring-up."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModuleSpec:
    """Logical architecture block for pre-hardware TTNN porting planning."""

    name: str
    role: str
    approx_params_m: float
    key_ops: list[str]
    ttnn_risk: str
    fallback_strategy: str

    def memory_gb(self, bytes_per_param: float) -> float:
        return (self.approx_params_m * 1e6 * bytes_per_param) / (1024**3)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["fp32_gib"] = round(self.memory_gb(4), 3)
        data["bf16_gib"] = round(self.memory_gb(2), 3)
        data["int8_gib"] = round(self.memory_gb(1), 3)
        return data


IRODORI_V3_ESTIMATED_MODULES: list[ModuleSpec] = [
    ModuleSpec(
        name="TextEncoder",
        role="llm-jp-3-150m-initialized embeddings + Self-Attention + SwiGLU + RoPE",
        approx_params_m=150.0,
        key_ops=["Embedding", "Linear", "RMSNorm/LayerNorm", "RoPE", "SDPA", "SwiGLU"],
        ttnn_risk="Low",
        fallback_strategy="Direct TTNN mapping using existing Transformer primitives.",
    ),
    ModuleSpec(
        name="ReferenceLatentEncoder",
        role="Patched reference audio latent conditioning via Self-Attention + SwiGLU",
        approx_params_m=40.0,
        key_ops=["Linear", "RMSNorm/LayerNorm", "RoPE", "SDPA", "SwiGLU"],
        ttnn_risk="Low",
        fallback_strategy="Direct TTNN mapping; cache encoded speaker latents across requests.",
    ),
    ModuleSpec(
        name="DiffusionTransformer (RF-DiT)",
        role="Joint-attention DiT blocks with Low-Rank AdaLN, Half-RoPE, and SwiGLU MLPs",
        approx_params_m=300.0,
        key_ops=[
            "JointAttention",
            "LowRankAdaLN",
            "HalfRoPE",
            "SwiGLU",
            "ODE_EulerLoop",
        ],
        ttnn_risk="Medium",
        fallback_strategy=(
            "Verify Half-RoPE rotary slicing and Low-Rank AdaLN modulation in isolation; "
            "consider trace caching across fixed ODE step schedules."
        ),
    ),
    ModuleSpec(
        name="DurationPredictor",
        role="Stacked SwiGLU MLP predicting output latent length from text + conditioning",
        approx_params_m=10.0,
        key_ops=["Linear", "SiLU/SwiGLU", "Pooling"],
        ttnn_risk="Low",
        fallback_strategy="Host CPU acceptable during early bring-up due to tiny compute cost.",
    ),
    ModuleSpec(
        name="SemanticDACVAEDecoder",
        role="32-dim continuous latent -> 48kHz waveform reconstruction (separate codec repo)",
        approx_params_m=40.0,
        key_ops=["Conv1d", "ConvTranspose1d", "Snake/PeriodicActivation", "WeightNorm"],
        ttnn_risk="High",
        fallback_strategy=(
            "3-stage plan: (1) CPU fallback for E2E audio validation -> "
            "(2) fold WeightNorm and port Conv1d/ConvTranspose1d blocks to TTNN -> "
            "(3) profile and optimize bottleneck waveform kernels."
        ),
    ),
]


def build_summary_markdown(modules: list[ModuleSpec], title: str) -> str:
    """Render a clean Markdown report summarizing memory estimates and TTNN risk."""
    total_m = sum(m.approx_params_m for m in modules)
    total_fp32 = sum(m.memory_gb(4) for m in modules)
    total_bf16 = sum(m.memory_gb(2) for m in modules)
    total_int8 = sum(m.memory_gb(1) for m in modules)

    lines = [
        f"# {title}",
        "",
        "> **Note**: Per-module parameter numbers below are Phase 0 planning estimates "
        "grounded in the public `Aratako/Irodori-TTS-500M-v3` model card (~500M backbone + "
        "separate `Semantic-DACVAE-Japanese-32dim` codec). Run with `--checkpoint` once "
        "weights are downloaded locally to record exact tensor counts.",
        "",
        "## Module Breakdown & Weight Memory Estimates",
        "",
        "| Module | Role | Est. Params (M) | FP32 (GiB) | BF16 (GiB) | INT8 (GiB) | TTNN Risk |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for m in modules:
        lines.append(
            f"| `{m.name}` | {m.role} | {m.approx_params_m:.1f} | "
            f"{m.memory_gb(4):.3f} | {m.memory_gb(2):.3f} | {m.memory_gb(1):.3f} | {m.ttnn_risk} |"
        )
    lines.append(
        f"| **Total** | — | **{total_m:.1f}** | **{total_fp32:.3f}** | "
        f"**{total_bf16:.3f}** | **{total_int8:.3f}** | — |"
    )
    lines.extend(
        [
            "",
            "## Priority Operators & Bring-Up Fallback Plan",
            "",
        ]
    )
    for m in modules:
        ops = ", ".join(f"`{op}`" for op in m.key_ops)
        lines.append(f"### `{m.name}` (Risk: {m.ttnn_risk})")
        lines.append(f"- **Key ops**: {ops}")
        lines.append(f"- **Strategy**: {m.fallback_strategy}")
        lines.append("")

    lines.extend(
        [
            "## Hardware Fit Check (Blackhole p150a)",
            "",
            "- Single **Blackhole p150a** provides **32 GB GDDR6 (512 GB/s)**, giving abundant "
            "headroom for BF16/FP32 weights (~1.0–2.1 GiB) plus KV/activation buffers.",
            "- **4× Blackhole p150a** (128 GB GDDR6 total, QSFP-DD 800G × 4 ports) targets "
            "data-parallel batch scaling (1→2→4 cards) and a multi-model Japanese voice pipeline "
            "(STT + LLM + Irodori-TTS).",
        ]
    )
    return "\n".join(lines) + "\n"
