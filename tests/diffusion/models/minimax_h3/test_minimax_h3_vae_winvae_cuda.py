# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CUDA Triton kernel parity and torch.compile tests for MiniMax-H3 WinVAE."""

from __future__ import annotations

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3.image_vae import MiniMaxH3ImageVAE
from vllm_omni.diffusion.models.minimax_h3.winvae.attention import (
    resolve_win3d_attention_backend,
    win3d_clamped_gridreg_attn_into,
)
from vllm_omni.diffusion.models.minimax_h3.winvae.decoder import (
    WinVAEConfig,
    build_grid_anchors,
    win3d_clamped_gridreg_op,
    win3d_clamped_gridreg_reference,
)
from vllm_omni.diffusion.models.minimax_h3.winvae.image_decoder import _WinVAEImageRunner
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": ["L4", "H100", "B200"]}, num_cards=1),
]


def _require_cuda_triton() -> torch.device:
    if not HAS_TRITON or not current_omni_platform.is_available() or not current_omni_platform.is_cuda_alike():
        pytest.skip("CUDA + Triton is required")
    return current_omni_platform.get_torch_device()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bilinear", [True, False])
@pytest.mark.parametrize(("t_lat", "h_lat", "w_lat", "grid_stride"), [(2, 18, 22, 8), (2, 30, 34, 12), (1, 24, 28, 12)])
def test_triton_win3d_clamped_gridreg_matches_reference(
    dtype: torch.dtype,
    bilinear: bool,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    grid_stride: int,
):
    device = _require_cuda_triton()
    torch.manual_seed(42)

    heads, dim = 4, 64
    n_p = t_lat * h_lat * w_lat
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=grid_stride, tile_lat=16, device=device)
    gh, gw = len(gy), len(gx)

    qp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=dtype) * 0.5
    kp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=dtype) * 0.5
    vp = torch.randn(1, heads, n_p, dim, device=device, dtype=dtype) * 0.5
    kr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=dtype) * 0.5
    vr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=dtype) * 0.5

    with torch.inference_mode():
        actual = win3d_clamped_gridreg_op(
            qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx, t_lat, h_lat, w_lat, 16, bilinear
        )
        expected = win3d_clamped_gridreg_reference(
            qp_rot,
            kp_rot,
            vp,
            kr_grid,
            vr_grid,
            gy,
            gx,
            t_lat=t_lat,
            h_lat=h_lat,
            w_lat=w_lat,
            win_w=16,
            bilinear=bilinear,
        )

    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    assert actual.shape == expected.shape
    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()
    assert (actual.float() - expected.float()).abs().max().item() < tol


def test_custom_op_torch_compile_fullgraph():
    device = _require_cuda_triton()
    torch.manual_seed(7)

    t_lat, h_lat, w_lat, heads, dim = 2, 18, 20, 4, 64
    n_p = t_lat * h_lat * w_lat
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=12, tile_lat=16, device=device)
    gh, gw = len(gy), len(gx)

    qp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.bfloat16)
    kp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.bfloat16)
    vp = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.bfloat16)
    kr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=torch.bfloat16)
    vr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=torch.bfloat16)

    @torch.compile(fullgraph=True)
    def _fn(a, c, d, e, f, y, x):
        return win3d_clamped_gridreg_op(a, c, d, e, f, y, x, t_lat, h_lat, w_lat, 16, True)

    with torch.inference_mode():
        out_c = _fn(qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx)
        out_e = win3d_clamped_gridreg_op(qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx, t_lat, h_lat, w_lat, 16, True)
    assert torch.allclose(out_c.float(), out_e.float(), atol=1e-2, rtol=1e-2)


def test_cuda_backend_resolution_into_and_fp32_fallback():
    device = _require_cuda_triton()
    backend = resolve_win3d_attention_backend(device)
    assert backend.is_accelerated
    assert backend.name in ("cuda_sm90_triton", "cuda_sm80_triton", "triton_generic")

    torch.manual_seed(11)
    t_lat, h_lat, w_lat, heads, dim = 2, 18, 20, 4, 64
    n_p = t_lat * h_lat * w_lat
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=12, tile_lat=16, device=device)
    gh, gw = len(gy), len(gx)

    # Zero-copy `_into` write on FP16 matches reference transpose.
    qp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.float16) * 0.5
    kp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.float16) * 0.5
    vp = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.float16) * 0.5
    kr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=torch.float16) * 0.5
    vr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=torch.float16) * 0.5

    out_bnhd = torch.empty((1, n_p, heads, dim), device=device, dtype=torch.float16)
    with torch.inference_mode():
        win3d_clamped_gridreg_attn_into(
            qp_rot,
            kp_rot,
            vp,
            kr_grid,
            vr_grid,
            gy,
            gx,
            out_bnhd,
            t_lat=t_lat,
            h_lat=h_lat,
            w_lat=w_lat,
            win_w=16,
            bilinear=True,
        )
        expected = win3d_clamped_gridreg_reference(
            qp_rot,
            kp_rot,
            vp,
            kr_grid,
            vr_grid,
            gy,
            gx,
            t_lat=t_lat,
            h_lat=h_lat,
            w_lat=w_lat,
            win_w=16,
            bilinear=True,
        )
    assert (out_bnhd.float() - expected.transpose(1, 2).float()).abs().max().item() < 5e-3

    # Unsupported FP32 on CUDA falls through Triton cleanly to the default PyTorch fallback.
    with torch.inference_mode():
        out_fp32 = win3d_clamped_gridreg_op(
            qp_rot.float(),
            kp_rot.float(),
            vp.float(),
            kr_grid.float(),
            vr_grid.float(),
            gy,
            gx,
            t_lat,
            h_lat,
            w_lat,
            16,
            True,
        )
        ref_fp32 = win3d_clamped_gridreg_reference(
            qp_rot.float(),
            kp_rot.float(),
            vp.float(),
            kr_grid.float(),
            vr_grid.float(),
            gy,
            gx,
            t_lat=t_lat,
            h_lat=h_lat,
            w_lat=w_lat,
            win_w=16,
            bilinear=True,
        )
    assert out_fp32.dtype == torch.float32
    assert torch.allclose(out_fp32, ref_fp32, atol=1e-5, rtol=1e-5)


def test_image_winvae_single_tile_exact_parity():
    device = _require_cuda_triton()
    torch.manual_seed(17)
    cfg = {
        "_class_name": "MiniMaxH3ImageVAE",
        "vit_decoder_2d": True,
        "latent_channels": 8,
        "latents_mean": [0.0] * 8,
        "latents_std": [1.0] * 8,
        "vae_token_drop": 0,
        "vae_decoder_tiling": 1,
        "vae_tile_size": 256,
        "vae_tile_overlap_min": 64,
        "vit_decoder_kwargs": {
            "heads": 4,
            "dim_head": 64,
            "num_layers": 2,
            "rope_dim_ratio": 0.5,
            "rope_theta": 100.0,
            "eps": 1e-5,
            "num_register_tokens": 4,
        },
    }
    vae = MiniMaxH3ImageVAE(cfg).eval().to(device)
    with torch.no_grad():
        for blk in vae.decoder.transformer_blocks:
            blk.scale1.fill_(0.1)
            blk.scale2.fill_(0.1)
    runner = _WinVAEImageRunner(vae, vae.decode_latent, WinVAEConfig(grid_stride=8, deblock_16px=False))
    z = torch.randn(1, 8, 1, 16, 16, device=device, dtype=torch.float32) * 0.5
    with torch.inference_mode():
        ref = vae.decode_latent(z, use_cuda_graph=False)
        vae.prepare_decoder_weights(torch.bfloat16)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            raw_dec = runner._decode_single_frame(z.squeeze(2))
            actual = (raw_dec * vae.pixel_std.to(raw_dec.dtype) + vae.pixel_mean.to(raw_dec.dtype)).float().clamp_(0, 1)
    assert actual.shape == ref.shape
    assert (actual - ref).abs().max().item() < 5e-2
    assert (actual - ref).abs().mean().item() < 5e-3


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(("t_lat", "h_lat", "w_lat"), [(5, 20, 22), (6, 20, 22), (7, 20, 22), (1, 20, 22)])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_sm90_triton_interior_first_parity_and_disable_env(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    batch_size: int,
):
    from vllm_omni.diffusion.models.minimax_h3.winvae.attention_sm90 import (
        supports_cuda_sm90_triton,
        win3d_sm90_triton_forward,
        win3d_sm90_triton_forward_into,
    )

    device = _require_cuda_triton()
    if not supports_cuda_sm90_triton(device):
        pytest.skip("Hopper SM90 CUDA device is required")

    torch.manual_seed(123)
    heads, dim = 4, 64
    n_p = t_lat * h_lat * w_lat
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=12, tile_lat=16, device=device)
    gh, gw = len(gy), len(gx)

    qp_rot = torch.randn(batch_size, heads, n_p, dim, device=device, dtype=dtype) * 0.5
    kp_rot = torch.randn(batch_size, heads, n_p, dim, device=device, dtype=dtype) * 0.5
    vp = torch.randn(batch_size, heads, n_p, dim, device=device, dtype=dtype) * 0.5
    kr_grid = torch.randn(batch_size, heads, gh, gw, 5, dim, device=device, dtype=dtype) * 0.5
    vr_grid = torch.randn(batch_size, heads, gh, gw, 5, dim, device=device, dtype=dtype) * 0.5

    if t_lat == 1:
        assert (
            win3d_sm90_triton_forward(qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx, t_lat, h_lat, w_lat, 16, True)
            is None
        )
        return

    with torch.inference_mode():
        actual = win3d_sm90_triton_forward(qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx, t_lat, h_lat, w_lat, 16, True)
        assert actual is not None
        out_bnhd = torch.empty((batch_size, n_p, heads, dim), device=device, dtype=dtype)
        ok_into = win3d_sm90_triton_forward_into(
            qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx, out_bnhd, t_lat, h_lat, w_lat, 16, True
        )
        assert ok_into
        expected = win3d_clamped_gridreg_reference(
            qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx, t_lat=t_lat, h_lat=h_lat, w_lat=w_lat, win_w=16, bilinear=True
        )

    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    assert (actual.float() - expected.float()).abs().max().item() < tol
    assert (out_bnhd.float() - expected.transpose(1, 2).float()).abs().max().item() < tol

    if batch_size == 1 and t_lat == 7 and dtype == torch.float16:
        monkeypatch.setenv("VLLM_OMNI_DISABLE_H3_SM90_TRITON", "1")
        assert not supports_cuda_sm90_triton(device)
        assert resolve_win3d_attention_backend(device).name == "triton_generic"
