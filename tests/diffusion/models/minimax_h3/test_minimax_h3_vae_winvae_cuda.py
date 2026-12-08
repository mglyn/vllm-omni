# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CUDA Triton kernel parity and torch.compile tests for MiniMax-H3 WinVAE."""

from __future__ import annotations

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3.winvae.attention import (
    resolve_win3d_attention_backend,
    win3d_clamped_gridreg_attn_into,
)
from vllm_omni.diffusion.models.minimax_h3.winvae.decoder import (
    build_grid_anchors,
    win3d_clamped_gridreg_op,
    win3d_clamped_gridreg_reference,
)
from vllm_omni.diffusion.models.minimax_h3.winvae.sm120 import (
    supports_cuda_sm120_cute,
    win3d_sm120_cute_forward,
    win3d_sm120_cute_forward_into,
)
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
    assert backend.name in ("cuda_sm120_cute_tma", "cuda_sm80_triton", "triton_generic")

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


def _require_sm120_cute() -> torch.device:
    device = _require_cuda_triton()
    if not supports_cuda_sm120_cute(device):
        pytest.skip("SM120 CuTe DSL backend is required")
    return device


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bilinear", [True, False])
@pytest.mark.parametrize(
    ("t_lat", "h_lat", "w_lat", "grid_stride"),
    [
        (2, 18, 22, 8),  # 3D 1xM w=1
        (4, 18, 20, 12),  # 3D 1xM w=2
        (6, 16, 16, 12),  # 3D 1xM w=3, exact border kw=16
        (6, 20, 22, 12),  # 3D 1xM w=3, interior kw=17
        (7, 18, 20, 12),  # 3D 2xM w=2 (production MiniMax-H3 t_lat=7)
        (8, 18, 20, 12),  # 3D 2xM w=2 full 64-row M-tile
    ],
)
def test_sm120_cute_schedules_match_reference(
    dtype: torch.dtype,
    bilinear: bool,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    grid_stride: int,
):
    device = _require_sm120_cute()
    torch.manual_seed(101)

    heads, dim = 4, 64
    n_p = t_lat * h_lat * w_lat
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=grid_stride, tile_lat=16, device=device)
    gh, gw = len(gy), len(gx)

    qp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=dtype) * 0.5
    kp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=dtype) * 0.5
    vp = torch.randn(1, heads, n_p, dim, device=device, dtype=dtype) * 0.5
    kr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=dtype) * 0.5
    vr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=dtype) * 0.5

    out_bnhd = torch.empty((1, n_p, heads, dim), device=device, dtype=dtype)
    with torch.inference_mode():
        actual = win3d_sm120_cute_forward(
            qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx, t_lat, h_lat, w_lat, 16, bilinear
        )
        ok_into = win3d_sm120_cute_forward_into(
            qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx, out_bnhd, t_lat, h_lat, w_lat, 16, bilinear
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
    assert actual is not None
    assert ok_into is True
    assert actual.shape == expected.shape
    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()
    assert (actual.float() - expected.float()).abs().max().item() < tol
    assert (out_bnhd.float() - expected.transpose(1, 2).float()).abs().max().item() < tol


@pytest.mark.parametrize("t_lat", [6, 7])
def test_sm120_cute_batch_and_chunked_register_loop(t_lat: int):
    """Exercise B > 1 and chunked register prologue (n_reg_tot > 32) on both 1xM and 2xM."""
    device = _require_sm120_cute()
    torch.manual_seed(202)

    bsz, heads, h_lat, w_lat, n_reg, dim = 2, 2, 18, 20, 10, 64
    n_p = t_lat * h_lat * w_lat
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=6, tile_lat=16, device=device)
    gh, gw = len(gy), len(gx)

    qp_rot = torch.randn(bsz, heads, n_p, dim, device=device, dtype=torch.float16) * 0.5
    kp_rot = torch.randn(bsz, heads, n_p, dim, device=device, dtype=torch.float16) * 0.5
    vp = torch.randn(bsz, heads, n_p, dim, device=device, dtype=torch.float16) * 0.5
    kr_grid = torch.randn(bsz, heads, gh, gw, n_reg, dim, device=device, dtype=torch.float16) * 0.5
    vr_grid = torch.randn(bsz, heads, gh, gw, n_reg, dim, device=device, dtype=torch.float16) * 0.5

    with torch.inference_mode():
        actual = win3d_sm120_cute_forward(qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx, t_lat, h_lat, w_lat, 16, True)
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

    assert actual is not None
    assert (actual.float() - expected.float()).abs().max().item() < 5e-3


def test_sm120_cute_fallback_and_disable_env(monkeypatch):
    device = _require_sm120_cute()
    assert resolve_win3d_attention_backend(device).name == "cuda_sm120_cute_tma"

    torch.manual_seed(303)
    # Unsupported h_lat < 16 declines SM120 CuTe cleanly and falls through to Triton.
    t_lat, h_lat, w_lat, heads, dim = 2, 12, 16, 2, 64
    n_p = t_lat * h_lat * w_lat
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=8, tile_lat=16, device=device)
    gh, gw = len(gy), len(gx)
    qp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.float16) * 0.5
    kp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.float16) * 0.5
    vp = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.float16) * 0.5
    kr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=torch.float16) * 0.5
    vr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=torch.float16) * 0.5

    with torch.inference_mode():
        assert (
            win3d_sm120_cute_forward(qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx, t_lat, h_lat, w_lat, 16, True)
            is None
        )
        out_fallback = win3d_clamped_gridreg_op(
            qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx, t_lat, h_lat, w_lat, 16, True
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
    assert (out_fallback.float() - expected.float()).abs().max().item() < 5e-3

    # Single-frame 2D (t_lat == 1) also declines SM120 CuTe cleanly to use Triton's 8x8 2D schedule.
    t1_np = 18 * 20
    _, _, gy1, gx1 = build_grid_anchors(18, 20, grid_stride=12, tile_lat=16, device=device)
    qp1 = torch.randn(1, 2, t1_np, 64, device=device, dtype=torch.float16) * 0.5
    kp1 = torch.randn_like(qp1)
    vp1 = torch.randn_like(qp1)
    kr1 = torch.randn(1, 2, len(gy1), len(gx1), 5, 64, device=device, dtype=torch.float16) * 0.5
    vr1 = torch.randn_like(kr1)
    with torch.inference_mode():
        assert win3d_sm120_cute_forward(qp1, kp1, vp1, kr1, vr1, gy1, gx1, 1, 18, 20, 16, True) is None
        out_t1 = win3d_clamped_gridreg_op(qp1, kp1, vp1, kr1, vr1, gy1, gx1, 1, 18, 20, 16, True)
        ref_t1 = win3d_clamped_gridreg_reference(
            qp1, kp1, vp1, kr1, vr1, gy1, gx1, t_lat=1, h_lat=18, w_lat=20, win_w=16, bilinear=True
        )
    assert (out_t1.float() - ref_t1.float()).abs().max().item() < 5e-3

    # Escape hatch disables SM120 CuTe cleanly without affecting Triton fallback.
    monkeypatch.setenv("VLLM_OMNI_DISABLE_H3_SM120_CUTE", "1")
    assert not supports_cuda_sm120_cute(device)
    assert resolve_win3d_attention_backend(device).name in ("cuda_sm80_triton", "triton_generic")
