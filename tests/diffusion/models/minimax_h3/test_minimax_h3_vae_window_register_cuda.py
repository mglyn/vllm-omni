# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CUDA Triton kernel parity and torch.compile tests for MiniMax-H3 window-register VAE."""

from __future__ import annotations

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3.ops.vae.win3d_attention import (
    resolve_win3d_attention_backend,
    win3d_clamped_gridreg_attn_into,
)
from vllm_omni.diffusion.models.minimax_h3.ops.vae.window_register import (
    build_grid_anchors,
    win3d_clamped_gridreg_op,
    win3d_clamped_gridreg_reference,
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
def test_triton_win3d_clamped_gridreg_matches_reference(dtype: torch.dtype, bilinear: bool):
    device = _require_cuda_triton()
    torch.manual_seed(42)

    t_lat, h_lat, w_lat, heads, dim = 2, 18, 22, 4, 64
    n_p = t_lat * h_lat * w_lat
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=8, tile_lat=16, device=device)
    gh, gw = len(gy), len(gx)

    qp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=dtype) * 0.5
    qp_reg = torch.randn(1, heads, n_p, dim, device=device, dtype=dtype) * 0.5
    kp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=dtype) * 0.5
    vp = torch.randn(1, heads, n_p, dim, device=device, dtype=dtype) * 0.5
    kr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=dtype) * 0.5
    vr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=dtype) * 0.5

    with torch.inference_mode():
        actual = win3d_clamped_gridreg_op(
            qp_rot, qp_reg, kp_rot, vp, kr_grid, vr_grid, gy, gx, t_lat, h_lat, w_lat, 16, bilinear
        )
        expected = win3d_clamped_gridreg_reference(
            qp_rot,
            qp_reg,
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
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=16, tile_lat=16, device=device)
    gh, gw = len(gy), len(gx)

    qp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.bfloat16)
    qp_reg = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.bfloat16)
    kp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.bfloat16)
    vp = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.bfloat16)
    kr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=torch.bfloat16)
    vr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=torch.bfloat16)

    @torch.compile(fullgraph=True)
    def _fn(a, b, c, d, e, f, y, x):
        return win3d_clamped_gridreg_op(a, b, c, d, e, f, y, x, t_lat, h_lat, w_lat, 16, True)

    with torch.inference_mode():
        out_c = _fn(qp_rot, qp_reg, kp_rot, vp, kr_grid, vr_grid, gy, gx)
        out_e = win3d_clamped_gridreg_op(
            qp_rot, qp_reg, kp_rot, vp, kr_grid, vr_grid, gy, gx, t_lat, h_lat, w_lat, 16, True
        )
    assert torch.allclose(out_c.float(), out_e.float(), atol=1e-2, rtol=1e-2)


def test_cuda_backend_resolution_into_and_fp32_fallback():
    device = _require_cuda_triton()
    backend = resolve_win3d_attention_backend(device)
    assert backend.is_accelerated
    assert backend.name in ("cuda_sm80_triton", "triton_generic")

    torch.manual_seed(11)
    t_lat, h_lat, w_lat, heads, dim = 2, 18, 20, 4, 64
    n_p = t_lat * h_lat * w_lat
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=16, tile_lat=16, device=device)
    gh, gw = len(gy), len(gx)

    # Zero-copy `_into` write on FP16 matches reference transpose.
    qp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.float16) * 0.5
    qp_reg = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.float16) * 0.5
    kp_rot = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.float16) * 0.5
    vp = torch.randn(1, heads, n_p, dim, device=device, dtype=torch.float16) * 0.5
    kr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=torch.float16) * 0.5
    vr_grid = torch.randn(1, heads, gh, gw, 5, dim, device=device, dtype=torch.float16) * 0.5

    out_bnhd = torch.empty((1, n_p, heads, dim), device=device, dtype=torch.float16)
    with torch.inference_mode():
        win3d_clamped_gridreg_attn_into(
            qp_rot,
            qp_reg,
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
            qp_reg,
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
            qp_reg.float(),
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
            qp_reg.float(),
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
