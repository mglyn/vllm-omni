# MiniMax-H3 WinVAE Decoder

Opt-in (`default=False`) overlap-free **WinVAE** decoding path for both
`MiniMaxH3VideoVAE` (36L `ViT3DDecoder`, enabled via `additional_config.video_vae_winvae=True`
or `VLLM_OMNI_H3_WINVAE=1`) and `MiniMaxH3ImageVAE` (24L 2D ViT decoder, enabled via
`additional_config.image_vae_winvae=True` or `VLLM_OMNI_H3_WINVAE=1`).

## Architecture

WinVAE sits alongside `lightvae/` and `vae.py` while keeping `ops/vae/` dedicated purely to
bit-exact fused operators:

- `decoder.py`: `WinVAEConfig`, fused norm/RoPE/scaled-residual kernels, single-pass
  overlap-free `ViT3DDecoder` runner, and aspect-aware 2D split-halo multi-GPU
  `parallel_tiling` (`halo_lat=4` = 64px, zero inter-layer communication).
- `image_decoder.py`: Opt-in Image WinVAE runner (`install_h3_image_winvae`, default
  `grid_stride=8`) for `MiniMaxH3ImageVAE`'s 24-layer 2D ViT decoder, reusing
  `_WinVAETransformerBlock`, 2D `t_lat=1` Triton attention, 16px deblocking, and 2D
  split-halo multi-GPU `group` parallelism.
- `attention.py`: Hardware-pluggable 3D clamped `16x16xT` sliding-window + Exact-RoPE
  4-anchor smoothstep `log(w)` grid-register attention registry (`WIN3D_ATTENTION_BACKENDS`),
  including Hopper SM90 CuTe DSL (`cuda_sm90_cute_tma`), SM80 Triton (`cuda_sm80_triton`),
  cross-GPU Triton (`triton_generic`), and a memory-safe pure-PyTorch fallback
  (`PYTORCH_FALLBACK_BACKEND`).
- `attention_sm90.py`: Self-contained optional Hopper SM90 (`sm_90a`) JIT-compiled CuTe DSL
  3-warpgroup warp-specialized `WGMMA + 4D TMA` backend (`cuda_sm90_cute_tma`, 0 spills,
  dual-overlapped FA3 pipelining, Exact-RoPE 4-anchor smoothstep `log2(w)` registers).
  Automatically skipped when `nvidia-cutlass-dsl` is absent or
  `VLLM_OMNI_DISABLE_H3_SM90_CUTE=1`, and falls through cleanly to Triton for `t_lat == 1`
  2D chunks or unsupported layouts.
- `deblock.py`: Pure-spatial, per-frame vectorized `16px` patch-edge coherent deblocking
  (`deblock_patch_edges_2d`, `deblock_16px=True`) with automatic `transform_rev.std` scale
  alignment and zero temporal mixing across frames.

Because WinVAE replaces overlapping 256px tiling with a single overlap-free pass, it follows
a near-lossless visual quality contract (~36–43 dB PSNR / 0.982–0.992 SSIM against tiled
reference on 50-step hard-case videos) and remains strictly opt-in.
