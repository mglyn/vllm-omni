# MiniMax-H3 WinVAE Decoder

Opt-in (`default=False`) overlap-free **WinVAE** decoding path for the native non-causal
`ViT3DDecoder` in `MiniMaxH3VideoVAE` (enabled via `additional_config.video_vae_winvae=True`
or `VLLM_OMNI_H3_WINVAE=1`).

## Architecture

WinVAE sits alongside `lightvae/` and `vae.py` while keeping `ops/vae/` dedicated purely to
bit-exact fused operators:

- `decoder.py`: `WinVAEConfig`, fused norm/RoPE/scaled-residual kernels, single-pass
  overlap-free `ViT3DDecoder` runner, and aspect-aware 2D split-halo multi-GPU
  `parallel_tiling` (`halo_lat=4` = 64px, zero inter-layer communication).
- `attention.py`: Hardware-pluggable 3D clamped `16x16xT` sliding-window + Exact-RoPE
  4-anchor smoothstep `log(w)` grid-register attention registry (`WIN3D_ATTENTION_BACKENDS`),
  including Blackwell SM120 CuTe DSL (`cuda_sm120_cute_tma`), SM80 Triton (`cuda_sm80_triton`),
  cross-GPU Triton (`triton_generic`), and a memory-safe pure-PyTorch fallback
  (`PYTORCH_FALLBACK_BACKEND`).
- `sm120.py`: Optional JIT-compiled Blackwell SM120 (`sm_120a`) CuTe DSL Strip-TMA +
  warp-level `mma.sync.m16n8k16` backend (`cuda_sm120_cute_tma`, disable via
  `VLLM_OMNI_DISABLE_H3_SM120_CUTE=1`), using exact-union `(1,1,16,64)` + `(1,16,1,64)`
  4D TMA strips (`bh=4, bw=2`), 0-spill 1xM/2xM warp specialization, and `17.4 KB` SMEM
  (4–5 CTAs/SM).
- `deblock.py`: Pure-spatial, per-frame vectorized `16px` patch-edge coherent deblocking
  (`deblock_patch_edges_2d`, `deblock_16px=True`) with automatic `transform_rev.std` scale
  alignment and zero temporal mixing across frames.

Because WinVAE replaces overlapping 256px tiling with a single overlap-free pass, it follows
a near-lossless visual quality contract (~36–43 dB PSNR / 0.982–0.992 SSIM against tiled
reference on 50-step hard-case videos) and remains strictly opt-in.
