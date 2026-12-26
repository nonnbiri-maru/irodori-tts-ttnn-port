# TTNN Operator Mapping & Upstream `tt-metal` Notes

Pre-hardware technical audit mapping the core operators of **`Aratako/Irodori-TTS-500M-v3`** + **`Aratako/Semantic-DACVAE-Japanese-32dim`** to current Tenstorrent **TTNN** APIs, grounded in official documentation and upstream `tenstorrent/tt-metal` issue history.

## Operator Mapping Summary

| PyTorch / Model Op | Module(s) | Candidate TTNN API | Risk | Key Implementation Notes |
| --- | --- | --- | --- | --- |
| `SDPA` (Bidirectional / Joint) | TextEncoder, RefEncoder, RF-DiT | `ttnn.transformer.scaled_dot_product_attention` | Low–Med | FlashAttention-2 backend; expects `[b, nqh, s, dh]`. **`is_causal` defaults to `True`** and is mutually exclusive with `attn_mask`—must pass `is_causal=False` for bidirectional/joint attention. Supports `output_concat_heads=True` and `windowed_q_token_offset_tensor` for sequence parallelism. |
| `RoPE` / `Half-RoPE` | TextEncoder, RefEncoder, RF-DiT | `ttnn.transformer.rotary_embedding` + slice/concat | Medium | Standard RoPE maps directly. **Half-RoPE** in RF-DiT should be parity-tested in isolation against PyTorch FP32 reference (`PCC >= 0.99`). |
| `Conv1d` | Semantic-DACVAE Decoder | `ttnn.conv1d` | High | Implemented internally as 2D conv with `H=1`, `W=input_length`. Input tensor format is **`[N, H, W, C]`** (differs from PyTorch `[N, C, L]`). Use `Conv2dSliceConfig` with `Conv2dDRAMSliceWidth` if DRAM slicing is needed (`DRAM_HEIGHT` slicing is unsupported). |
| `ConvTranspose1d` | Semantic-DACVAE Decoder | `ttnn.conv_transpose2d` (`H=1`) | High | Map 1D transposed conv to `ttnn.conv_transpose2d` with `H=1`, input `[N, 1, W, C]`, weight `[C, O/G, 1, K_W]`, and verify `mirror_kernel` setting vs. PyTorch reference. |
| `WeightNorm` | Semantic-DACVAE Decoder | Pre-folded offline | Low | Fold `weight_g` / `weight_v` into static weights before loading onto device. |
| `RMSNorm` / `LayerNorm` / `SwiGLU` | All Transformer blocks | Native TTNN primitives / eltwise | Low | Standard building blocks; verify `fp32_dest_acc_en` settings if chaining multiple ops in FP32. |
| `LowRankAdaLN` | RF-DiT | `ttnn.linear` + broadcast mul/add | Medium | Verify modulation broadcast shapes and precision inside the ODE Euler loop. |

## Known Upstream `tenstorrent/tt-metal` Issues to Track

- **`tt-metal#27161`**: `ttnn.conv1d` mismatch/failure when both `batch_size != 1` and `groups != 1`. Keep `batch_size=1` initially for grouped conv bring-up and add a regression test for batched decode.
- **`tt-metal#26405`**: `ttnn.conv1d` crash reported with large `padding` and `kernel_size`. Profile actual `Semantic-DACVAE` kernel/padding configs before porting full waveform decoder.
- **`tt-metal#43229`** (fixed via `#43256`, Apr 2026): Chaining more than 4 FP32 `conv1d` layers previously caused severe PCC degradation prior to the halo untilize fix. Always run **layer-by-layer and chained PCC checks** on Blackhole when bringing up the DACVAE decoder.

## References

- [ttnn.conv1d API docs](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.conv1d.html)
- [ttnn.conv_transpose2d API docs](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.conv_transpose2d.html)
- [ttnn.transformer.scaled_dot_product_attention API docs](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/api/ttnn.transformer.scaled_dot_product_attention.html)
- [tenstorrent/tt-metal#27161](https://github.com/tenstorrent/tt-metal/issues/27161)
- [tenstorrent/tt-metal#26405](https://github.com/tenstorrent/tt-metal/issues/26405)
- [tenstorrent/tt-metal#43229](https://github.com/tenstorrent/tt-metal/issues/43229)
