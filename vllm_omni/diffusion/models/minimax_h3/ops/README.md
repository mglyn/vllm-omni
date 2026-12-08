# MiniMax-H3 optimized operators

This package contains eager optimizations whose contracts are specific to the
MiniMax-H3 model implementation. Keeping them beside the model is intentional,
not an assumption that their underlying operations can never be shared.

## Why model-owned

The optimized path must preserve the H3 VAE's exact operation order, dtype and
rounding behavior, tensor layout, execution mode, and remote-code contract. A
kernel that implements a mathematically similar expression may still change the
decoded video, and a kernel that is beneficial on one platform may regress on
another. The model package therefore owns the capability checks, per-operation
input guards, reference fallbacks, numerical evidence, and performance evidence.

This placement is one point in the design space being discussed in the
[diffusion operator-boundary RFC](https://github.com/vllm-project/vllm-omni/issues/6305).
If that RFC establishes a suitable shared tier for any of these operations,
migration can be handled separately without weakening the current contract.

## Current boundary

For the existing bit-exact operator sets, the VAE installer validates the
official model structure before making any change. It then binds the selected
operator set, reuses Omni's existing
`SiluAndMul`, and materializes only the decoder-block Linear weights in the FP16
dtype already selected by decode autocast. Unsupported model contracts, tensor
inputs, execution modes, and devices retain the original implementation.

Hardware dispatch is an explicit allowlist. SM89, SM90, SM100, SM103, and SM120 are enabled;
other capabilities fall back to the reference path. Bit-exact full-decode and
operator evidence has been collected on SM89, SM90, and SM120, with independent full-decode and
stress validation on SM103. Enabling a target and claiming it as validated are
kept separate so the evidence remains clear.

Eligible native Ascend A5 decoders use the reference operators by default.
To opt into fused RMSNorm, RoPE and SwiGLU, set
`--additional-config '{"video_vae_fused_ops": true}'`. For
`minimax_h3_disaggregated_decode`, set the same key in the decoder stage's
`additional_config`. The A5 installer reads this boolean from the stage's
diffusion configuration. Fusion is independent of MXFP8 selection. Unsupported
decoder structures and RMSNorm or RoPE inputs retain the reference operations.
Set `MINIMAX_H3_VAE_DECODER_VIT_ROPE_TORCH_COMPILE=1` at startup to let the
checkpoint manage RoPE compilation while allowing the other A5 fusions.
The A5 kernels can differ from the reference in floating-point rounding.
Before enabling them by default, validate the full decoded output and agree
with maintainers on the quality criteria.

## Extending platform support

Validation and improvements for other platforms are welcome. A contribution
should keep the model-facing installation path unchanged and add a complete
operator-set entry with conservative fallback behavior. Please include:

- the GPU product, compute capability, driver, CUDA, PyTorch, and Triton versions;
- representative production shapes plus edge-shape and unsupported-input tests;
- complete decoded-output comparison against the reference path;
- direct numerical checks for every optimized operation;
- warmed latency measurements for both complete decode and individual operations;
- tests proving that unsupported targets and contracts still use the reference path.

Bitwise equality is the current numerical contract for the default path. If a
platform cannot meet it, please discuss the proposed quality contract and
validation criteria before changing the default path.

## Opt-in window-register video decoder

`ops/vae/window_register.py` provides an opt-in window-register decoding
path for the native non-causal `ViT3DDecoder` (enabled via
`additional_config.video_vae_window_register=True` or
`VLLM_OMNI_H3_VAE_WINDOW_REGISTER=1`). It replaces overlapping 256px tiling
with a single overlap-free pass combining stride-matched FP32 spatial RoPE,
clamped 16x16 local spatial windows, Exact-RoPE spatially-anchored grid registers
(default `grid_stride=12`, C^1 smoothstep 4-anchor `log(w)` softmax inside the fused
online-softmax attention kernel, eliminating both anchor-midpoint seams and
moving-object jelly artifacts), and a per-frame pure-spatial 16px patch-edge
coherent deblocking pass (`deblock_16px=True`) that removes subtle sliding-window
patch-boundary sawtooth on smooth gradients without temporal coupling or texture blur.

The 3D clamped-window attention operator is isolated in `ops/vae/win3d_attention.py`
behind a flat priority-ordered registry (`WIN3D_ATTENTION_BACKENDS`) mirroring
`ops/vae/dispatch.py`:

- Hardware-specific backends (currently `cuda_sm80_triton` for A100 SM80) and a
  conservative cross-GPU Triton fallback (`triton_generic`) sit ahead of an
  always-available, memory-safe pure-PyTorch fallback (`PYTORCH_FALLBACK_BACKEND`).
- Adding a new accelerator backend (e.g., tuned SM89/SM90/SM100/SM120 Triton/CUTLASS,
  ROCm/HIP, or Ascend NPU) only requires adding one `Win3DAttentionBackend` entry to
  `WIN3D_ATTENTION_BACKENDS` without modifying `window_register.py`.

Under multi-GPU `parallel_tiling`, `window_register.py` partitions each latent frame
across an aspect-aware 2D spatial grid (`P_h x P_w = sp_size`, e.g., `1x2`/`2x1` on 2 GPUs,
`2x2` on 4 GPUs, `2x4`/`4x2` on 8 GPUs) with a narrow seam halo (default `halo_lat=4`, 64px),
requiring zero inter-layer communication across all 36 blocks and a single `all_gather`
followed by 2D linear feather blending.

Because window-register decoding changes the receptive field from
overlapping 256px tiles to a single overlap-free pass, it follows a near-lossless
quality contract (~37–41 dB PSNR / 0.975–0.987 SSIM against tiled reference on
real 720p/1080p clips) and remains strictly opt-in.
