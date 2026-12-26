from __future__ import annotations

from irodori_ttnn_bench.op_audit import IRODORI_V3_ESTIMATED_MODULES, build_summary_markdown


def test_estimated_modules_cover_core_components() -> None:
    names = {m.name for m in IRODORI_V3_ESTIMATED_MODULES}
    assert "TextEncoder" in names
    assert "DiffusionTransformer (RF-DiT)" in names
    assert "SemanticDACVAEDecoder" in names


def test_memory_scaling_bf16_half_of_fp32() -> None:
    module = IRODORI_V3_ESTIMATED_MODULES[0]
    assert module.memory_gb(2) == module.memory_gb(4) / 2.0
    assert module.memory_gb(1) == module.memory_gb(2) / 2.0


def test_build_summary_markdown_contains_key_sections() -> None:
    md = build_summary_markdown(IRODORI_V3_ESTIMATED_MODULES, "Audit Test")
    assert "# Audit Test" in md
    assert "Blackhole p150a" in md
    assert "SemanticDACVAEDecoder" in md
