# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in untiled shift-equivariant window-register decoder for MiniMax-H3 Video VAE.

MiniMax-H3's 36-layer 2.42B ViT3DDecoder is trained on 256x256 (16x16 latent) tiles
with length-normalized [-1, 1] 3D RoPE and 5 suffix tokens (4 register + 1 zero cls)
anchored at coordinate (0, 0, 0). High-resolution decoding therefore falls back to
overlapping 256px tiling (64px overlap), repeating ~1.88x-1.99x FFN and QKV compute
across 15-60 tiles per clip.

This module provides an opt-in, zero-training untiled decoding path that eliminates
overlapping tile compute while preserving near-lossless visual fidelity:
  1. Stride-matched FP32 spatial RoPE (step = 2/16) preserves local relative phase.
  2. Exact-cardinality clamped WxW sliding window attention gives every interior and
     border patch an identical WxW spatial receptive field (default 16x16 = 256 keys).
  3. Axis-selective spatially-anchored Grid Registers preserve in-distribution temporal
     RoPE while anchoring spatial register context to local 16x16 regions with smooth
     bilinear interpolation inside a fused online-softmax Triton kernel.
  4. Multi-GPU parallel_tiling splits along the horizontal axis with a narrow halo
     instead of tiling every 256px window, requiring zero inter-layer communication.

Because untiled window-register decoding is near-lossless (~37-41 dB PSNR vs tiled)
rather than bitwise-identical to overlapping 256px tiling, it is strictly opt-in via
``additional_config.video_vae_untiled_window=True`` or
``VLLM_OMNI_H3_VAE_UNTILED_WINDOW=1``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MethodType
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.diffusion.layers.activation import SiluAndMul
from vllm_omni.platforms import current_omni_platform

from .scaled_residual import try_scaled_residual_exact

logger = init_logger(__name__)

_DEFAULT_TILE_LATENT = 16
_SUPPORTED_HEAD_DIM = 64
_SUPPORTED_MAX_REGISTERS = 16
_RCP_LN2 = 1.4426950408889634


@dataclass(frozen=True)
class UntiledWindowConfig:
    """Configuration for opt-in untiled shift-equivariant MiniMax-H3 video VAE decode."""

    window_size: int = 16
    grid_stride: int = 16
    bilinear: bool = True
    halo_lat: int = 8
    compile_blocks: bool = False

    def __post_init__(self) -> None:
        if self.window_size <= 0:
            raise ValueError(f"window_size must be positive, got {self.window_size}")
        if self.grid_stride <= 0:
            raise ValueError(f"grid_stride must be positive, got {self.grid_stride}")
        if self.halo_lat < 0 or self.halo_lat % 2 != 0:
            raise ValueError(f"halo_lat must be a non-negative even integer, got {self.halo_lat}")


if HAS_TRITON:

    @triton.jit
    def _win3d_clamped_gridreg_fwd_kernel(
        q_rot_ptr,
        q_reg_ptr,
        k_rot_ptr,
        v_p_ptr,
        k_reg_grid_ptr,
        v_reg_grid_ptr,
        gy_centers_ptr,
        gx_centers_ptr,
        out_ptr,
        stride_qb,
        stride_qh,
        stride_qn,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_gb,
        stride_gh,
        stride_ggy,
        stride_ggx,
        stride_gr,
        stride_gd,
        stride_ob,
        stride_oh,
        stride_on,
        stride_od,
        t_lat,
        h_lat,
        w_lat,
        gh,
        gw,
        sm_scale_log2,
        win_w: tl.constexpr,
        n_reg: tl.constexpr,
        bt: tl.constexpr,
        bh: tl.constexpr,
        bw: tl.constexpr,
        block_k: tl.constexpr,
        head_dim: tl.constexpr,
        bilinear: tl.constexpr,
    ):
        """Fused 3D clamped-window + bilinear grid-register online-softmax attention.

        When ``bt > 1`` (3D video chunks), ``bt`` frames of a compact ``bh x bw`` spatial
        tile share one CTA and reuse the same loaded K/V stream across all temporal slices.
        """
        pid_tile = tl.program_id(0)
        pid_bh = tl.program_id(1)
        n_tiles_y = tl.cdiv(h_lat, bh)
        n_tiles_x = tl.cdiv(w_lat, bw)
        tiles_per_frame = n_tiles_y * n_tiles_x

        tb = pid_tile // tiles_per_frame
        rem = pid_tile % tiles_per_frame
        ty = rem // n_tiles_x
        tx = rem % n_tiles_x

        bhbw: tl.constexpr = bh * bw
        offs_q = tl.arange(0, bt * bh * bw)
        qt = tb * bt + (offs_q // bhbw)
        sp = offs_q % bhbw
        qy = ty * bh + (sp // bw)
        qx = tx * bw + (sp % bw)
        q_valid = (qt < t_lat) & (qy < h_lat) & (qx < w_lat)
        hw = h_lat * w_lat
        q_idx = qt * hw + qy * w_lat + qx

        offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, head_dim), head_dim), head_dim)
        stride_qn_a = tl.multiple_of(stride_qn, 64)
        stride_kn_a = tl.multiple_of(stride_kn, 64)
        stride_on_a = tl.multiple_of(stride_on, 64)
        q_base = tl.multiple_of(pid_bh * stride_qh, 64)
        k_base = tl.multiple_of(pid_bh * stride_kh, 64)
        g_base = tl.multiple_of(pid_bh * stride_gh, 64)
        o_base = tl.multiple_of(pid_bh * stride_oh, 64)

        # Load q_reg first and consume it before loading q_rot to halve live Q register pressure.
        q_reg = tl.load(
            q_reg_ptr + q_base + q_idx[:, None] * stride_qn_a + offs_d[None, :] * stride_qd,
            mask=q_valid[:, None],
            other=0.0,
        )

        # Tile-center lookup into the coarse [gh, gw, n_reg, head_dim] grid-register table.
        cy_tile = (ty * bh + 0.5 * (bh - 1)).to(tl.float32)
        cx_tile = (tx * bw + 0.5 * (bw - 1)).to(tl.float32)
        c0_y = tl.load(gy_centers_ptr + 0)
        c1_y = tl.load(gy_centers_ptr + tl.maximum(gh - 1, 0))
        c0_x = tl.load(gx_centers_ptr + 0)
        c1_x = tl.load(gx_centers_ptr + tl.maximum(gw - 1, 0))
        gh_m1 = (gh - 1) * 1.0
        gw_m1 = (gw - 1) * 1.0
        uy = tl.where(
            gh > 1,
            tl.minimum(tl.maximum((cy_tile - c0_y) / tl.maximum(c1_y - c0_y, 1e-5) * gh_m1, 0.0), gh_m1),
            0.0,
        )
        ux = tl.where(
            gw > 1,
            tl.minimum(tl.maximum((cx_tile - c0_x) / tl.maximum(c1_x - c0_x, 1e-5) * gw_m1, 0.0), gw_m1),
            0.0,
        )

        offs_r = tl.arange(0, 16)
        r_valid = offs_r < n_reg
        reg_inner = offs_r[:, None] * stride_gr + offs_d[None, :] * stride_gd
        if bilinear:
            gy0 = tl.minimum(tl.floor(uy).to(tl.int32), tl.maximum(gh - 1, 0))
            gx0 = tl.minimum(tl.floor(ux).to(tl.int32), tl.maximum(gw - 1, 0))
            gy1 = tl.minimum(gy0 + 1, gh - 1)
            gx1 = tl.minimum(gx0 + 1, gw - 1)
            wy = uy - gy0.to(tl.float32)
            wx = ux - gx0.to(tl.float32)
            w00 = (1.0 - wy) * (1.0 - wx)
            w01 = (1.0 - wy) * wx
            w10 = wy * (1.0 - wx)
            w11 = wy * wx
            o00 = g_base + gy0 * stride_ggy + gx0 * stride_ggx + reg_inner
            o01 = g_base + gy0 * stride_ggy + gx1 * stride_ggx + reg_inner
            o10 = g_base + gy1 * stride_ggy + gx0 * stride_ggx + reg_inner
            o11 = g_base + gy1 * stride_ggy + gx1 * stride_ggx + reg_inner
            kr = (
                w00 * tl.load(k_reg_grid_ptr + o00, mask=r_valid[:, None], other=0.0).to(tl.float32)
                + w01 * tl.load(k_reg_grid_ptr + o01, mask=r_valid[:, None], other=0.0).to(tl.float32)
                + w10 * tl.load(k_reg_grid_ptr + o10, mask=r_valid[:, None], other=0.0).to(tl.float32)
                + w11 * tl.load(k_reg_grid_ptr + o11, mask=r_valid[:, None], other=0.0).to(tl.float32)
            ).to(q_reg.dtype)
            vr = (
                w00 * tl.load(v_reg_grid_ptr + o00, mask=r_valid[:, None], other=0.0).to(tl.float32)
                + w01 * tl.load(v_reg_grid_ptr + o01, mask=r_valid[:, None], other=0.0).to(tl.float32)
                + w10 * tl.load(v_reg_grid_ptr + o10, mask=r_valid[:, None], other=0.0).to(tl.float32)
                + w11 * tl.load(v_reg_grid_ptr + o11, mask=r_valid[:, None], other=0.0).to(tl.float32)
            ).to(q_reg.dtype)
        else:
            gy = tl.minimum(tl.maximum(tl.floor(uy + 0.5).to(tl.int32), 0), gh - 1)
            gx = tl.minimum(tl.maximum(tl.floor(ux + 0.5).to(tl.int32), 0), gw - 1)
            og = g_base + gy * stride_ggy + gx * stride_ggx + reg_inner
            kr = tl.load(k_reg_grid_ptr + og, mask=r_valid[:, None], other=0.0)
            vr = tl.load(v_reg_grid_ptr + og, mask=r_valid[:, None], other=0.0)

        # Register-sink contribution (initialized into online-softmax state in log2 domain).
        qk_r = tl.dot(q_reg, tl.trans(kr)).to(tl.float32) * sm_scale_log2
        qk_r = tl.where(r_valid[None, :], qk_r, -float("inf"))
        m_i = tl.max(qk_r, axis=1)
        p_r = tl.math.exp2(qk_r - m_i[:, None])
        l_i = tl.sum(p_r, axis=1)
        acc = tl.dot(p_r.to(vr.dtype), vr).to(tl.float32)

        # Load q_rot and pre-scale once by sm_scale_log2 so the inner loop skips per-step scaling.
        q_rot = tl.load(
            q_rot_ptr + q_base + q_idx[:, None] * stride_qn_a + offs_d[None, :] * stride_qd,
            mask=q_valid[:, None],
            other=0.0,
        )
        q_rot = (q_rot.to(tl.float32) * sm_scale_log2).to(q_rot.dtype)

        # Clamped exact-cardinality [y0_q, y0_q + win_w) x [x0_q, x0_q + win_w) box per query.
        half_lo: tl.constexpr = (win_w - 1) // 2
        max_y0 = tl.maximum(0, h_lat - win_w)
        max_x0 = tl.maximum(0, w_lat - win_w)
        y0_q = tl.minimum(tl.maximum(qy - half_lo, 0), max_y0)
        x0_q = tl.minimum(tl.maximum(qx - half_lo, 0), max_x0)

        # Union spatial bounding box of patch keys required by this bh x bw query tile.
        ky0 = tl.minimum(tl.maximum(ty * bh - half_lo, 0), max_y0)
        ky1 = tl.minimum(tl.minimum(tl.maximum((ty + 1) * bh - 1 - half_lo, 0), max_y0) + win_w, h_lat)
        kx0 = tl.minimum(tl.maximum(tx * bw - half_lo, 0), max_x0)
        kx1 = tl.minimum(tl.minimum(tl.maximum((tx + 1) * bw - 1 - half_lo, 0), max_x0) + win_w, w_lat)
        kw = kx1 - kx0
        kh = ky1 - ky0
        spatial_k = kh * kw

        offs_k = tl.arange(0, block_k)
        k_head_ptr = k_rot_ptr + k_base
        v_head_ptr = v_p_ptr + k_base
        hw_stride = hw * stride_kn_a

        # Outer loop over spatial blocks (integer division hoisted outside temporal loop);
        # inner loop steps across frames with a single add and accumulates into acc in-place.
        for sp_start in range(0, spatial_k, block_k):
            sp_lin = sp_start + offs_k
            sp_in = sp_lin < spatial_k
            ky = ky0 + (sp_lin // kw)
            kx = kx0 + (sp_lin % kw)
            row_off = (ky * w_lat + kx) * stride_kn_a

            for _kt in range(0, t_lat):
                k_row_off = row_off[:, None] + offs_d[None, :] * stride_kd
                k_blk = tl.load(
                    k_head_ptr + k_row_off,
                    mask=sp_in[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                qk = tl.dot(q_rot, tl.trans(k_blk))
                dy = (ky[None, :] - y0_q[:, None]).to(tl.uint32)
                dx = (kx[None, :] - x0_q[:, None]).to(tl.uint32)
                allowed = sp_in[None, :] & (dy < win_w) & (dx < win_w)
                qk = tl.where(allowed, qk, -float("inf"))

                m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                alpha = tl.math.exp2(m_i - m_ij)
                p = tl.math.exp2(qk - m_ij[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc *= alpha[:, None]
                v_blk = tl.load(
                    v_head_ptr + k_row_off,
                    mask=sp_in[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                acc = tl.dot(p.to(v_blk.dtype), v_blk, acc)
                m_i = m_ij
                row_off += hw_stride

        out_val = (acc / l_i[:, None]).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + o_base + q_idx[:, None] * stride_on_a + offs_d[None, :] * stride_od,
            out_val,
            mask=q_valid[:, None],
        )

    @triton.jit
    def _qkv_patch_qk_norm_rope_kernel(
        qkv_ptr,
        cos_full_ptr,
        sin_full_ptr,
        cos_qreg_ptr,
        sin_qreg_ptr,
        qp_rot_ptr,
        qp_reg_ptr,
        kp_rot_ptr,
        vp_ptr,
        kp_norm_ptr,
        stride_qkv_n,
        stride_qkv_h,
        stride_cos_n,
        stride_out_h,
        stride_out_n,
        stride_kn_n,
        stride_kn_h,
        n_p,
        eps_q,
        eps_k,
        block_n: tl.constexpr,
        head_dim: tl.constexpr,
        rot_half: tl.constexpr,
        rot_pow2: tl.constexpr,
        pass_dim: tl.constexpr,
        pass_pow2: tl.constexpr,
        has_pass: tl.constexpr,
    ):
        """Fused QK unit-RMSNorm + full/qreg half-split RoPE + [B,N,H,D]->[B,H,N,D] layout split."""
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_n = pid_n * block_n + tl.arange(0, block_n)
        n_valid = offs_n < n_p

        offs_r = tl.arange(0, rot_pow2)
        r_valid = offs_r < rot_half
        mr = n_valid[:, None] & r_valid[None, :]

        base_qkv = offs_n[:, None] * stride_qkv_n + pid_h * stride_qkv_h
        q1_raw = tl.load(qkv_ptr + base_qkv + offs_r[None, :], mask=mr, other=0.0).to(tl.float32)
        q2_raw = tl.load(qkv_ptr + base_qkv + (rot_half + offs_r[None, :]), mask=mr, other=0.0).to(tl.float32)
        k1_raw = tl.load(qkv_ptr + base_qkv + (head_dim + offs_r[None, :]), mask=mr, other=0.0).to(tl.float32)
        k2_raw = tl.load(qkv_ptr + base_qkv + (head_dim + rot_half + offs_r[None, :]), mask=mr, other=0.0).to(
            tl.float32
        )

        q_ss = tl.sum(q1_raw * q1_raw, axis=1) + tl.sum(q2_raw * q2_raw, axis=1)
        k_ss = tl.sum(k1_raw * k1_raw, axis=1) + tl.sum(k2_raw * k2_raw, axis=1)

        if has_pass:
            offs_p = tl.arange(0, pass_pow2)
            p_valid = offs_p < pass_dim
            mp = n_valid[:, None] & p_valid[None, :]
            rot_dim = 2 * rot_half
            qp_raw = tl.load(qkv_ptr + base_qkv + (rot_dim + offs_p[None, :]), mask=mp, other=0.0).to(tl.float32)
            kp_raw = tl.load(qkv_ptr + base_qkv + (head_dim + rot_dim + offs_p[None, :]), mask=mp, other=0.0).to(
                tl.float32
            )
            q_ss += tl.sum(qp_raw * qp_raw, axis=1)
            k_ss += tl.sum(kp_raw * kp_raw, axis=1)

        q_rstd = tl.rsqrt(q_ss / head_dim + eps_q)[:, None]
        k_rstd = tl.rsqrt(k_ss / head_dim + eps_k)[:, None]
        out_ty = qp_rot_ptr.dtype.element_ty

        q1 = (q1_raw * q_rstd).to(out_ty).to(tl.float32)
        q2 = (q2_raw * q_rstd).to(out_ty).to(tl.float32)
        k1 = (k1_raw * k_rstd).to(out_ty).to(tl.float32)
        k2 = (k2_raw * k_rstd).to(out_ty).to(tl.float32)

        # Store unrotated normalized K for the local register-box gather.
        base_kn = offs_n[:, None] * stride_kn_n + pid_h * stride_kn_h
        tl.store(kp_norm_ptr + base_kn + offs_r[None, :], k1.to(out_ty), mask=mr)
        tl.store(kp_norm_ptr + base_kn + (rot_half + offs_r[None, :]), k2.to(out_ty), mask=mr)

        base_cos = offs_n[:, None] * stride_cos_n
        cf1 = tl.load(cos_full_ptr + base_cos + offs_r[None, :], mask=mr, other=1.0).to(out_ty).to(tl.float32)
        cf2 = (
            tl.load(cos_full_ptr + base_cos + (rot_half + offs_r[None, :]), mask=mr, other=1.0)
            .to(out_ty)
            .to(tl.float32)
        )
        sf1 = tl.load(sin_full_ptr + base_cos + offs_r[None, :], mask=mr, other=0.0).to(out_ty).to(tl.float32)
        sf2 = (
            tl.load(sin_full_ptr + base_cos + (rot_half + offs_r[None, :]), mask=mr, other=0.0)
            .to(out_ty)
            .to(tl.float32)
        )

        base_out = pid_h * stride_out_h + offs_n[:, None] * stride_out_n
        tl.store(qp_rot_ptr + base_out + offs_r[None, :], (q1 * cf1 - q2 * sf1).to(out_ty), mask=mr)
        tl.store(qp_rot_ptr + base_out + (rot_half + offs_r[None, :]), (q2 * cf2 + q1 * sf2).to(out_ty), mask=mr)
        tl.store(kp_rot_ptr + base_out + offs_r[None, :], (k1 * cf1 - k2 * sf1).to(out_ty), mask=mr)
        tl.store(kp_rot_ptr + base_out + (rot_half + offs_r[None, :]), (k2 * cf2 + k1 * sf2).to(out_ty), mask=mr)

        cr1 = tl.load(cos_qreg_ptr + base_cos + offs_r[None, :], mask=mr, other=1.0).to(out_ty).to(tl.float32)
        cr2 = (
            tl.load(cos_qreg_ptr + base_cos + (rot_half + offs_r[None, :]), mask=mr, other=1.0)
            .to(out_ty)
            .to(tl.float32)
        )
        sr1 = tl.load(sin_qreg_ptr + base_cos + offs_r[None, :], mask=mr, other=0.0).to(out_ty).to(tl.float32)
        sr2 = (
            tl.load(sin_qreg_ptr + base_cos + (rot_half + offs_r[None, :]), mask=mr, other=0.0)
            .to(out_ty)
            .to(tl.float32)
        )
        tl.store(qp_reg_ptr + base_out + offs_r[None, :], (q1 * cr1 - q2 * sr1).to(out_ty), mask=mr)
        tl.store(qp_reg_ptr + base_out + (rot_half + offs_r[None, :]), (q2 * cr2 + q1 * sr2).to(out_ty), mask=mr)

        if has_pass:
            rot_dim = 2 * rot_half
            q_pass = (qp_raw * q_rstd).to(out_ty)
            k_pass = (kp_raw * k_rstd).to(out_ty)
            tl.store(kp_norm_ptr + base_kn + (rot_dim + offs_p[None, :]), k_pass, mask=mp)
            tl.store(qp_rot_ptr + base_out + (rot_dim + offs_p[None, :]), q_pass, mask=mp)
            tl.store(qp_reg_ptr + base_out + (rot_dim + offs_p[None, :]), q_pass, mask=mp)
            tl.store(kp_rot_ptr + base_out + (rot_dim + offs_p[None, :]), k_pass, mask=mp)

        # Copy V directly into [B, H, N_p, D] coalesced layout.
        offs_d = tl.arange(0, head_dim)
        v_raw = tl.load(qkv_ptr + base_qkv + (2 * head_dim + offs_d[None, :]), mask=n_valid[:, None], other=0.0)
        tl.store(vp_ptr + base_out + offs_d[None, :], v_raw, mask=n_valid[:, None])

    @triton.jit
    def _qkv_reg_norm_grid_kernel(
        qkv_reg_ptr,
        qr_sdpa_ptr,
        kr_grid_ptr,
        vr_grid_ptr,
        k_sdpa_ptr,
        v_sdpa_ptr,
        stride_qkv_n,
        stride_qkv_h,
        stride_qr_g,
        stride_qr_h,
        stride_qr_r,
        stride_gr_h,
        stride_gr_g,
        stride_gr_r,
        stride_ks_g,
        stride_ks_h,
        stride_ks_n,
        n_box,
        n_s,
        eps_q,
        eps_k,
        r_pow2: tl.constexpr,
        head_dim: tl.constexpr,
    ):
        """Fuse register Q/K unit-RMSNorm, grid layout pack, and SDPA tail fill in one launch."""
        pid_g = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_r = tl.arange(0, r_pow2)
        r_valid = offs_r < n_s
        offs_d = tl.arange(0, head_dim)
        m = r_valid[:, None]

        tok_idx = pid_g * n_s + offs_r
        base_qkv = tok_idx[:, None] * stride_qkv_n + pid_h * stride_qkv_h
        q_raw = tl.load(qkv_reg_ptr + base_qkv + offs_d[None, :], mask=m, other=0.0).to(tl.float32)
        k_raw = tl.load(qkv_reg_ptr + base_qkv + (head_dim + offs_d[None, :]), mask=m, other=0.0).to(tl.float32)
        v_raw = tl.load(qkv_reg_ptr + base_qkv + (2 * head_dim + offs_d[None, :]), mask=m, other=0.0)

        out_ty = qr_sdpa_ptr.dtype.element_ty
        q_rstd = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) / head_dim + eps_q)[:, None]
        k_rstd = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) / head_dim + eps_k)[:, None]
        q_norm = (q_raw * q_rstd).to(out_ty)
        k_norm = (k_raw * k_rstd).to(out_ty)

        tl.store(
            qr_sdpa_ptr + pid_g * stride_qr_g + pid_h * stride_qr_h + offs_r[:, None] * stride_qr_r + offs_d[None, :],
            q_norm,
            mask=m,
        )
        gr_offs = pid_h * stride_gr_h + pid_g * stride_gr_g + offs_r[:, None] * stride_gr_r + offs_d[None, :]
        tl.store(kr_grid_ptr + gr_offs, k_norm, mask=m)
        tl.store(vr_grid_ptr + gr_offs, v_raw, mask=m)

        sdpa_offs = (
            pid_g * stride_ks_g + pid_h * stride_ks_h + (n_box + offs_r[:, None]) * stride_ks_n + offs_d[None, :]
        )
        tl.store(k_sdpa_ptr + sdpa_offs, k_norm, mask=m)
        tl.store(v_sdpa_ptr + sdpa_offs, v_raw, mask=m)

    @triton.jit
    def _reg_box_gather_rope_kernel(
        kp_norm_ptr,
        vp_ptr,
        flat_box_idx_ptr,
        cos_tile_ptr,
        sin_tile_ptr,
        k_sdpa_ptr,
        v_sdpa_ptr,
        stride_kn_n,
        stride_kn_h,
        stride_vp_h,
        stride_vp_n,
        stride_cos_n,
        stride_ks_g,
        stride_ks_h,
        stride_ks_n,
        n_box,
        num_heads,
        block_b: tl.constexpr,
        head_dim: tl.constexpr,
        rot_half: tl.constexpr,
        rot_pow2: tl.constexpr,
        pass_dim: tl.constexpr,
        pass_pow2: tl.constexpr,
        has_pass: tl.constexpr,
    ):
        """Fuse local register-box gather, tile RoPE, and BHND SDPA packing into one launch."""
        pid_b = tl.program_id(0)
        pid_gh = tl.program_id(1)
        pid_g = pid_gh // num_heads
        pid_h = pid_gh % num_heads

        offs_b = pid_b * block_b + tl.arange(0, block_b)
        b_valid = offs_b < n_box
        idx = tl.load(flat_box_idx_ptr + pid_g * n_box + offs_b, mask=b_valid, other=0)

        offs_r = tl.arange(0, rot_pow2)
        r_valid = offs_r < rot_half
        mr = b_valid[:, None] & r_valid[None, :]

        out_ty = k_sdpa_ptr.dtype.element_ty
        base_kn = idx[:, None] * stride_kn_n + pid_h * stride_kn_h
        k1 = tl.load(kp_norm_ptr + base_kn + offs_r[None, :], mask=mr, other=0.0).to(tl.float32)
        k2 = tl.load(kp_norm_ptr + base_kn + (rot_half + offs_r[None, :]), mask=mr, other=0.0).to(tl.float32)

        base_cos = offs_b[:, None] * stride_cos_n
        c1 = tl.load(cos_tile_ptr + base_cos + offs_r[None, :], mask=mr, other=1.0).to(out_ty).to(tl.float32)
        c2 = (
            tl.load(cos_tile_ptr + base_cos + (rot_half + offs_r[None, :]), mask=mr, other=1.0)
            .to(out_ty)
            .to(tl.float32)
        )
        s1 = tl.load(sin_tile_ptr + base_cos + offs_r[None, :], mask=mr, other=0.0).to(out_ty).to(tl.float32)
        s2 = (
            tl.load(sin_tile_ptr + base_cos + (rot_half + offs_r[None, :]), mask=mr, other=0.0)
            .to(out_ty)
            .to(tl.float32)
        )

        base_out = pid_g * stride_ks_g + pid_h * stride_ks_h + offs_b[:, None] * stride_ks_n
        tl.store(k_sdpa_ptr + base_out + offs_r[None, :], (k1 * c1 - k2 * s1).to(out_ty), mask=mr)
        tl.store(k_sdpa_ptr + base_out + (rot_half + offs_r[None, :]), (k2 * c2 + k1 * s2).to(out_ty), mask=mr)

        if has_pass:
            offs_p = tl.arange(0, pass_pow2)
            p_valid = offs_p < pass_dim
            mp = b_valid[:, None] & p_valid[None, :]
            rot_dim = 2 * rot_half
            kp_val = tl.load(kp_norm_ptr + base_kn + (rot_dim + offs_p[None, :]), mask=mp, other=0.0)
            tl.store(k_sdpa_ptr + base_out + (rot_dim + offs_p[None, :]), kp_val, mask=mp)

        offs_d = tl.arange(0, head_dim)
        v_val = tl.load(
            vp_ptr + pid_h * stride_vp_h + idx[:, None] * stride_vp_n + offs_d[None, :],
            mask=b_valid[:, None],
            other=0.0,
        )
        tl.store(v_sdpa_ptr + base_out + offs_d[None, :], v_val, mask=b_valid[:, None])

    @triton.jit
    def _fused_scaled_res_rmsnorm_kernel(
        residual_ptr,
        branch_ptr,
        scale_ptr,
        norm_w_ptr,
        out_nx_ptr,
        stride_res_row,
        stride_br_row,
        stride_out_row,
        eps,
        hidden_size: tl.constexpr,
        block_n: tl.constexpr,
        has_branch: tl.constexpr,
        has_scale: tl.constexpr,
        has_norm: tl.constexpr,
        has_norm_w: tl.constexpr,
    ):
        """Fuse in-place scaled residual update (FP32) + weighted RMSNorm + FP16/BF16 cast."""
        row = tl.program_id(0)
        cols = tl.arange(0, block_n)
        mask = cols < hidden_size

        h = tl.load(residual_ptr + row * stride_res_row + cols, mask=mask, other=0.0).to(tl.float32)
        if has_branch:
            b = tl.load(branch_ptr + row * stride_br_row + cols, mask=mask, other=0.0).to(tl.float32)
            if has_scale:
                s = tl.load(scale_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                h = h + b * s
            else:
                h = h + b
            tl.store(residual_ptr + row * stride_res_row + cols, h.to(residual_ptr.dtype.element_ty), mask=mask)

        if has_norm:
            rstd = tl.rsqrt(tl.sum(h * h, axis=0) / hidden_size + eps)
            nx = h * rstd
            if has_norm_w:
                nw = tl.load(norm_w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                nx = nx * nw
            tl.store(out_nx_ptr + row * stride_out_row + cols, nx.to(out_nx_ptr.dtype.element_ty), mask=mask)


@torch.library.custom_op("vllm_omni::minimax_h3_win3d_clamped_gridreg", mutates_args=())
def win3d_clamped_gridreg_op(
    qp_rot: torch.Tensor,
    qp_reg: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    gy_centers: torch.Tensor,
    gx_centers: torch.Tensor,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    win_w: int,
    bilinear: bool,
) -> torch.Tensor:
    """Invoke the fused Triton 3D clamped-window + grid-register attention kernel."""
    if not HAS_TRITON or not qp_rot.is_cuda or qp_rot.dtype not in (torch.float16, torch.bfloat16):
        return win3d_clamped_gridreg_reference(
            qp_rot,
            qp_reg,
            kp_rot,
            vp,
            kr_grid,
            vr_grid,
            gy_centers,
            gx_centers,
            t_lat=t_lat,
            h_lat=h_lat,
            w_lat=w_lat,
            win_w=win_w,
            bilinear=bilinear,
        )

    batch_size, num_heads, _, head_dim = qp_rot.shape
    gh, gw, n_reg = kr_grid.shape[2], kr_grid.shape[3], kr_grid.shape[4]
    out = torch.empty_like(qp_rot)
    if t_lat > 1:
        bt, bh, bw, block_k, num_stages = 8, 4, 4, 64, 2
    else:
        bt, bh, bw, block_k, num_stages = 1, 8, 8, 64, 3
    grid = (triton.cdiv(t_lat, bt) * triton.cdiv(h_lat, bh) * triton.cdiv(w_lat, bw), batch_size * num_heads)
    _win3d_clamped_gridreg_fwd_kernel[grid](
        qp_rot,
        qp_reg,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy_centers,
        gx_centers,
        out,
        qp_rot.stride(0),
        qp_rot.stride(1),
        qp_rot.stride(2),
        qp_rot.stride(3),
        kp_rot.stride(0),
        kp_rot.stride(1),
        kp_rot.stride(2),
        kp_rot.stride(3),
        kr_grid.stride(0),
        kr_grid.stride(1),
        kr_grid.stride(2),
        kr_grid.stride(3),
        kr_grid.stride(4),
        kr_grid.stride(5),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        t_lat,
        h_lat,
        w_lat,
        gh,
        gw,
        _RCP_LN2 / math.sqrt(head_dim),
        win_w=win_w,
        n_reg=n_reg,
        bt=bt,
        bh=bh,
        bw=bw,
        block_k=block_k,
        head_dim=head_dim,
        bilinear=bilinear,
        num_warps=4,
        num_stages=num_stages,
    )
    return out


def _launch_win3d_clamped_gridreg_into(
    qp_rot: torch.Tensor,
    qp_reg: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    gy_centers: torch.Tensor,
    gx_centers: torch.Tensor,
    out_bnhd: torch.Tensor,
    *,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    win_w: int,
    bilinear: bool,
) -> None:
    """Write fused 3D clamped-window attention directly into a ``[B, N_p, H, D]`` slice."""
    batch_size, num_heads, _, head_dim = qp_rot.shape
    gh, gw, n_reg = kr_grid.shape[2], kr_grid.shape[3], kr_grid.shape[4]
    if t_lat > 1:
        bt, bh, bw, block_k, num_stages = 8, 4, 4, 64, 2
    else:
        bt, bh, bw, block_k, num_stages = 1, 8, 8, 64, 3
    grid = (triton.cdiv(t_lat, bt) * triton.cdiv(h_lat, bh) * triton.cdiv(w_lat, bw), batch_size * num_heads)
    _win3d_clamped_gridreg_fwd_kernel[grid](
        qp_rot,
        qp_reg,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy_centers,
        gx_centers,
        out_bnhd,
        qp_rot.stride(0),
        qp_rot.stride(1),
        qp_rot.stride(2),
        qp_rot.stride(3),
        kp_rot.stride(0),
        kp_rot.stride(1),
        kp_rot.stride(2),
        kp_rot.stride(3),
        kr_grid.stride(0),
        kr_grid.stride(1),
        kr_grid.stride(2),
        kr_grid.stride(3),
        kr_grid.stride(4),
        kr_grid.stride(5),
        out_bnhd.stride(0),
        out_bnhd.stride(2),
        out_bnhd.stride(1),
        out_bnhd.stride(3),
        t_lat,
        h_lat,
        w_lat,
        gh,
        gw,
        _RCP_LN2 / math.sqrt(head_dim),
        win_w=win_w,
        n_reg=n_reg,
        bt=bt,
        bh=bh,
        bw=bw,
        block_k=block_k,
        head_dim=head_dim,
        bilinear=bilinear,
        num_warps=4,
        num_stages=num_stages,
    )


def _try_fused_qkv_patch_prep(
    qkv: torch.Tensor,
    cos_full_2d: torch.Tensor,
    sin_full_2d: torch.Tensor,
    cos_qreg_2d: torch.Tensor,
    sin_qreg_2d: torch.Tensor,
    *,
    n_p: int,
    eps_q: float,
    eps_k: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fused QK unit-RMSNorm + full/qreg RoPE + BHND transpose for patch tokens."""
    if (
        not HAS_TRITON
        or not qkv.is_cuda
        or qkv.dtype not in (torch.float16, torch.bfloat16)
        or qkv.shape[0] != 1
        or qkv.stride(-1) != 1
    ):
        return None
    _, _, num_heads, three_d = qkv.shape
    head_dim = three_d // 3
    rot_dim = cos_full_2d.shape[-1]
    if head_dim not in (64, 128) or rot_dim <= 0 or rot_dim > head_dim or rot_dim % 2 != 0:
        return None

    rot_half = rot_dim // 2
    rot_pow2 = 1 << (rot_half - 1).bit_length()
    pass_dim = head_dim - rot_dim
    has_pass = pass_dim > 0
    pass_pow2 = 1 << (pass_dim - 1).bit_length() if has_pass else 1

    qp_rot = torch.empty((1, num_heads, n_p, head_dim), device=qkv.device, dtype=qkv.dtype)
    qp_reg = torch.empty_like(qp_rot)
    kp_rot = torch.empty_like(qp_rot)
    vp = torch.empty_like(qp_rot)
    kp_norm = torch.empty((1, n_p, num_heads, head_dim), device=qkv.device, dtype=qkv.dtype)

    block_n = 16
    grid = (triton.cdiv(n_p, block_n), num_heads)
    _qkv_patch_qk_norm_rope_kernel[grid](
        qkv,
        cos_full_2d,
        sin_full_2d,
        cos_qreg_2d,
        sin_qreg_2d,
        qp_rot,
        qp_reg,
        kp_rot,
        vp,
        kp_norm,
        qkv.stride(1),
        qkv.stride(2),
        cos_full_2d.stride(0),
        qp_rot.stride(1),
        qp_rot.stride(2),
        kp_norm.stride(1),
        kp_norm.stride(2),
        n_p,
        eps_q,
        eps_k,
        block_n=block_n,
        head_dim=head_dim,
        rot_half=rot_half,
        rot_pow2=rot_pow2,
        pass_dim=pass_dim,
        pass_pow2=pass_pow2,
        has_pass=has_pass,
        num_warps=4,
    )
    return qp_rot, qp_reg, kp_rot, vp, kp_norm


def _try_fused_reg_prep(
    qkv: torch.Tensor,
    *,
    n_p: int,
    gh: int,
    gw: int,
    n_s: int,
    n_box: int,
    eps_q: float,
    eps_k: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fuse register Q/K unit-RMSNorm, grid layout pack, and SDPA tail fill."""
    if (
        not HAS_TRITON
        or not qkv.is_cuda
        or qkv.dtype not in (torch.float16, torch.bfloat16)
        or qkv.shape[0] != 1
        or qkv.stride(-1) != 1
        or n_s <= 0
        or n_s > _SUPPORTED_MAX_REGISTERS
    ):
        return None
    _, _, num_heads, three_d = qkv.shape
    head_dim = three_d // 3
    if head_dim not in (64, 128):
        return None

    n_g = gh * gw
    r_pow2 = max(2, 1 << (n_s - 1).bit_length())
    qkv_reg = qkv[0, n_p:]
    qr_sdpa = torch.empty((n_g, num_heads, n_s, head_dim), device=qkv.device, dtype=qkv.dtype)
    kr_grid = torch.empty((1, num_heads, gh, gw, n_s, head_dim), device=qkv.device, dtype=qkv.dtype)
    vr_grid = torch.empty_like(kr_grid)
    k_sdpa = torch.empty((n_g, num_heads, n_box + n_s, head_dim), device=qkv.device, dtype=qkv.dtype)
    v_sdpa = torch.empty_like(k_sdpa)

    kr_flat = kr_grid.view(num_heads, n_g, n_s, head_dim)
    vr_flat = vr_grid.view(num_heads, n_g, n_s, head_dim)
    _qkv_reg_norm_grid_kernel[(n_g, num_heads)](
        qkv_reg,
        qr_sdpa,
        kr_flat,
        vr_flat,
        k_sdpa,
        v_sdpa,
        qkv_reg.stride(0),
        qkv_reg.stride(1),
        qr_sdpa.stride(0),
        qr_sdpa.stride(1),
        qr_sdpa.stride(2),
        kr_flat.stride(0),
        kr_flat.stride(1),
        kr_flat.stride(2),
        k_sdpa.stride(0),
        k_sdpa.stride(1),
        k_sdpa.stride(2),
        n_box,
        n_s,
        eps_q,
        eps_k,
        r_pow2=r_pow2,
        head_dim=head_dim,
        num_warps=2,
    )
    return qr_sdpa, kr_grid, vr_grid, k_sdpa, v_sdpa


def _try_fused_reg_box_gather_rope(
    kp_norm: torch.Tensor,
    vp: torch.Tensor,
    flat_box_idx: torch.Tensor,
    cos_tile_2d: torch.Tensor,
    sin_tile_2d: torch.Tensor,
    k_sdpa: torch.Tensor,
    v_sdpa: torch.Tensor,
    *,
    n_g: int,
    n_box: int,
) -> bool:
    """Fill the patch portion of ``k_sdpa`` and ``v_sdpa`` via one fused gather+RoPE kernel."""
    if (
        not HAS_TRITON
        or not kp_norm.is_cuda
        or kp_norm.dtype not in (torch.float16, torch.bfloat16)
        or kp_norm.shape[0] != 1
        or vp.shape[0] != 1
    ):
        return False
    _, num_heads, _, head_dim = vp.shape
    rot_dim = cos_tile_2d.shape[-1]
    if head_dim not in (64, 128) or rot_dim <= 0 or rot_dim > head_dim or rot_dim % 2 != 0:
        return False

    rot_half = rot_dim // 2
    rot_pow2 = 1 << (rot_half - 1).bit_length()
    pass_dim = head_dim - rot_dim
    has_pass = pass_dim > 0
    pass_pow2 = 1 << (pass_dim - 1).bit_length() if has_pass else 1
    block_b = 32
    grid = (triton.cdiv(n_box, block_b), n_g * num_heads)
    _reg_box_gather_rope_kernel[grid](
        kp_norm,
        vp,
        flat_box_idx,
        cos_tile_2d,
        sin_tile_2d,
        k_sdpa,
        v_sdpa,
        kp_norm.stride(1),
        kp_norm.stride(2),
        vp.stride(1),
        vp.stride(2),
        cos_tile_2d.stride(0),
        k_sdpa.stride(0),
        k_sdpa.stride(1),
        k_sdpa.stride(2),
        n_box,
        num_heads,
        block_b=block_b,
        head_dim=head_dim,
        rot_half=rot_half,
        rot_pow2=rot_pow2,
        pass_dim=pass_dim,
        pass_pow2=pass_pow2,
        has_pass=has_pass,
        num_warps=4,
    )
    return True


def _try_fused_scaled_res_rmsnorm(
    residual: torch.Tensor,
    branch: torch.Tensor | None,
    scale: torch.Tensor | None,
    norm: nn.Module | None,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor | None:
    """In-place FP32 scaled residual add + fused RMSNorm + cast to ``out_dtype``."""
    if not HAS_TRITON or not residual.is_cuda or not residual.is_contiguous() or residual.ndim < 2:
        return None
    hidden_size = int(residual.shape[-1])
    if hidden_size <= 0 or hidden_size > 8192:
        return None
    if branch is not None and (not branch.is_cuda or not branch.is_contiguous() or branch.shape != residual.shape):
        return None
    if scale is not None and (not scale.is_cuda or scale.numel() != hidden_size):
        return None
    if norm is not None and (not isinstance(norm, nn.RMSNorm) or tuple(norm.normalized_shape) != (hidden_size,)):
        return None

    res_2d = residual.reshape(-1, hidden_size)
    rows = res_2d.shape[0]
    br_2d = branch.reshape(rows, hidden_size) if branch is not None else res_2d
    scale_1d = scale.reshape(hidden_size).contiguous() if scale is not None else res_2d
    has_norm = norm is not None
    norm_w = getattr(norm, "weight", None) if has_norm else None
    has_norm_w = norm_w is not None
    norm_w_1d = norm_w.reshape(hidden_size).contiguous() if has_norm_w else res_2d
    eps = float(norm.eps if (has_norm and norm.eps is not None) else 1e-6)

    out_nx = torch.empty(residual.shape, device=residual.device, dtype=out_dtype) if has_norm else residual
    out_2d = out_nx.reshape(rows, hidden_size)
    block_n = triton.next_power_of_2(hidden_size)
    num_warps = 8 if block_n >= 2048 else 4
    _fused_scaled_res_rmsnorm_kernel[(rows,)](
        res_2d,
        br_2d,
        scale_1d,
        norm_w_1d,
        out_2d,
        res_2d.stride(0),
        br_2d.stride(0),
        out_2d.stride(0),
        eps,
        hidden_size=hidden_size,
        block_n=block_n,
        has_branch=branch is not None,
        has_scale=scale is not None,
        has_norm=has_norm,
        has_norm_w=has_norm_w,
        num_warps=num_warps,
    )
    return out_nx if has_norm else residual


@win3d_clamped_gridreg_op.register_fake
def _win3d_clamped_gridreg_fake(
    qp_rot: torch.Tensor,
    qp_reg: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    gy_centers: torch.Tensor,
    gx_centers: torch.Tensor,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    win_w: int,
    bilinear: bool,
) -> torch.Tensor:
    return torch.empty_like(qp_rot)


def win3d_clamped_gridreg_reference(
    qp_rot: torch.Tensor,
    qp_reg: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    gy_centers: torch.Tensor,
    gx_centers: torch.Tensor,
    *,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    win_w: int,
    bilinear: bool,
    tile_bh: int | None = None,
    tile_bw: int | None = None,
) -> torch.Tensor:
    """Exact PyTorch FP32-accumulated reference matching ``_win3d_clamped_gridreg_fwd_kernel``."""
    if tile_bh is None:
        tile_bh = 4 if t_lat > 1 else 8
    if tile_bw is None:
        tile_bw = 4 if t_lat > 1 else 8
    batch_size, num_heads, n_p, head_dim = qp_rot.shape
    gh, gw = kr_grid.shape[2], kr_grid.shape[3]
    sm_scale = 1.0 / math.sqrt(head_dim)
    half_lo = (win_w - 1) // 2
    max_y0 = max(0, h_lat - win_w)
    max_x0 = max(0, w_lat - win_w)
    device = qp_rot.device

    yy = torch.arange(h_lat, device=device)
    xx = torch.arange(w_lat, device=device)
    y0_all = torch.clamp(yy - half_lo, 0, max_y0)
    x0_all = torch.clamp(xx - half_lo, 0, max_x0)
    y1_all = torch.clamp(y0_all + win_w, max=h_lat)
    x1_all = torch.clamp(x0_all + win_w, max=w_lat)

    ky_grid = yy.view(1, h_lat, 1).expand(t_lat, h_lat, w_lat).reshape(n_p)
    kx_grid = xx.view(1, 1, w_lat).expand(t_lat, h_lat, w_lat).reshape(n_p)

    qy_grid = ky_grid
    qx_grid = kx_grid
    y0_q = y0_all[qy_grid]
    y1_q = y1_all[qy_grid]
    x0_q = x0_all[qx_grid]
    x1_q = x1_all[qx_grid]

    allowed = (
        (ky_grid[None, :] >= y0_q[:, None])
        & (ky_grid[None, :] < y1_q[:, None])
        & (kx_grid[None, :] >= x0_q[:, None])
        & (kx_grid[None, :] < x1_q[:, None])
    )  # [N_p, N_p]

    scores_pp = torch.matmul(qp_rot.float(), kp_rot.float().transpose(-1, -2)) * sm_scale
    scores_pp = scores_pp.masked_fill(~allowed[None, None, :, :], float("-inf"))

    # Match the kernel's BH x BW tile-center grid-register lookup per query.
    ty_q = qy_grid // tile_bh
    tx_q = qx_grid // tile_bw
    cy_tile = ty_q.float() * tile_bh + 0.5 * (tile_bh - 1)
    cx_tile = tx_q.float() * tile_bw + 0.5 * (tile_bw - 1)
    c0_y, c1_y = gy_centers[0].float(), gy_centers[max(gh - 1, 0)].float()
    c0_x, c1_x = gx_centers[0].float(), gx_centers[max(gw - 1, 0)].float()
    uy = (
        torch.clamp((cy_tile - c0_y) / max(float((c1_y - c0_y).item()), 1e-5) * (gh - 1), 0.0, float(gh - 1))
        if gh > 1
        else torch.zeros_like(cy_tile)
    )
    ux = (
        torch.clamp((cx_tile - c0_x) / max(float((c1_x - c0_x).item()), 1e-5) * (gw - 1), 0.0, float(gw - 1))
        if gw > 1
        else torch.zeros_like(cx_tile)
    )

    if bilinear:
        gy0 = torch.clamp(torch.floor(uy).long(), 0, max(gh - 1, 0))
        gx0 = torch.clamp(torch.floor(ux).long(), 0, max(gw - 1, 0))
        gy1 = torch.clamp(gy0 + 1, max=gh - 1)
        gx1 = torch.clamp(gx0 + 1, max=gw - 1)
        wy = (uy - gy0.float()).view(1, 1, n_p, 1, 1)
        wx = (ux - gx0.float()).view(1, 1, n_p, 1, 1)
        kr_q = (
            (1.0 - wy) * (1.0 - wx) * kr_grid[:, :, gy0, gx0].float()
            + (1.0 - wy) * wx * kr_grid[:, :, gy0, gx1].float()
            + wy * (1.0 - wx) * kr_grid[:, :, gy1, gx0].float()
            + wy * wx * kr_grid[:, :, gy1, gx1].float()
        ).to(qp_reg.dtype)
        vr_q = (
            (1.0 - wy) * (1.0 - wx) * vr_grid[:, :, gy0, gx0].float()
            + (1.0 - wy) * wx * vr_grid[:, :, gy0, gx1].float()
            + wy * (1.0 - wx) * vr_grid[:, :, gy1, gx0].float()
            + wy * wx * vr_grid[:, :, gy1, gx1].float()
        ).to(qp_reg.dtype)
    else:
        gy = torch.clamp(torch.floor(uy + 0.5).long(), 0, gh - 1)
        gx = torch.clamp(torch.floor(ux + 0.5).long(), 0, gw - 1)
        kr_q = kr_grid[:, :, gy, gx]
        vr_q = vr_grid[:, :, gy, gx]

    scores_pr = torch.einsum("bhnd,bhnrd->bhnr", qp_reg.float(), kr_q.float()) * sm_scale
    scores = torch.cat([scores_pr, scores_pp], dim=-1)
    probs = torch.softmax(scores, dim=-1)
    p_reg = probs[..., : kr_grid.shape[4]]
    p_patch = probs[..., kr_grid.shape[4] :]
    out_reg = torch.einsum("bhnr,bhnrd->bhnd", p_reg, vr_q.float())
    out_patch = torch.matmul(p_patch, vp.float())
    return (out_reg + out_patch).to(qp_rot.dtype)


def build_grid_anchors(
    h_lat: int,
    w_lat: int,
    grid_stride: int,
    *,
    tile_lat: int = _DEFAULT_TILE_LATENT,
    device: torch.device | str = "cpu",
) -> tuple[list[int], list[int], torch.Tensor, torch.Tensor]:
    """Compute evenly spaced ``tile_lat x tile_lat`` register anchor boxes inside ``(h_lat, w_lat)``."""

    def _axis_starts(length: int) -> list[int]:
        if length <= tile_lat:
            return [0]
        count = max(2, math.ceil((length - tile_lat) / grid_stride) + 1)
        return [int(round(i * (length - tile_lat) / (count - 1))) for i in range(count)]

    ys = _axis_starts(h_lat)
    xs = _axis_starts(w_lat)
    gy_centers = torch.tensor(
        [y + 0.5 * (min(y + tile_lat, h_lat) - y - 1) for y in ys],
        device=device,
        dtype=torch.float32,
    )
    gx_centers = torch.tensor(
        [x + 0.5 * (min(x + tile_lat, w_lat) - x - 1) for x in xs],
        device=device,
        dtype=torch.float32,
    )
    return ys, xs, gy_centers, gx_centers


def compute_split_halo_slices(
    w_lat: int,
    world_size: int,
    halo_lat: int,
) -> tuple[list[tuple[int, int]], int, int]:
    """Compute equal-width horizontal latent slices for multi-GPU split-halo decode.

    Returns ``(slices, strip_w, pad_last)`` where each ``(start, end)`` has exact width
    ``strip_w`` so ``dist.all_gather`` uses uniform tensor shapes across all ranks.
    """
    if world_size <= 1:
        return [(0, w_lat)], w_lat, 0
    base_span = math.ceil(w_lat / world_size)
    half_h = halo_lat // 2
    strip_w = min(w_lat, base_span + halo_lat)
    if strip_w <= 0:
        raise ValueError(f"invalid strip width for w_lat={w_lat}, world_size={world_size}")

    slices: list[tuple[int, int]] = []
    for rank in range(world_size):
        if rank == 0:
            start = 0
        elif rank == world_size - 1:
            start = max(0, w_lat - strip_w)
        else:
            ideal = rank * base_span - half_h
            start = min(max(0, ideal), max(0, w_lat - strip_w))
        slices.append((start, start + strip_w))
    return slices, strip_w, 0


def merge_split_halo_strips(
    strips: list[torch.Tensor],
    slices: list[tuple[int, int]],
    vae_ratio: int,
    blend_fn: Any,
) -> torch.Tensor:
    """Feather-blend horizontally split decoded strips back to the exact full width."""
    if len(strips) == 1:
        return strips[0]
    acc = strips[0]
    acc_end_lat = slices[0][1]
    for strip, (start_lat, end_lat) in zip(strips[1:], slices[1:]):
        ov_lat = acc_end_lat - start_lat
        if ov_lat <= 0:
            acc = torch.cat([acc, strip], dim=-1)
        else:
            ov_px = ov_lat * vae_ratio
            blended = blend_fn(acc[..., -ov_px:], strip[..., :ov_px], ov_px, dim=-1)
            acc = torch.cat([acc[..., :-ov_px], blended, strip[..., ov_px:]], dim=-1)
        acc_end_lat = end_lat
    return acc


def _apply_rope_inline(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos_t = cos.to(x.dtype)
    sin_t = sin.to(x.dtype)
    rot_dim = cos_t.shape[-1]
    if rot_dim < x.shape[-1]:
        x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
        x1, x2 = x_rot.chunk(2, dim=-1)
        x_rot = x_rot * cos_t + torch.cat((-x2, x1), dim=-1) * sin_t
        return torch.cat((x_rot, x_pass), dim=-1)
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos_t + torch.cat((-x2, x1), dim=-1) * sin_t


class _UntiledTransformerBlock(nn.Module):
    """Eager-optimized and compile-friendly wrapper around one remote H3 ViT3DDecoder block."""

    def __init__(self, block: nn.Module) -> None:
        super().__init__()
        self.block = block
        ff = getattr(block, "ff", None)
        w1 = getattr(ff, "w1", None)
        w2 = getattr(ff, "w2", None)
        self._use_silu_and_mul = bool(
            isinstance(ff, nn.Module)
            and getattr(ff, "use_gated", False)
            and isinstance(getattr(ff, "act_fn", None), nn.SiLU)
            and isinstance(w1, nn.Linear)
            and isinstance(w2, nn.Linear)
            and w1.out_features == 2 * w2.in_features
        )
        self._silu_and_mul = SiluAndMul() if self._use_silu_and_mul else None
        attn = getattr(block, "attn", None)
        norm_q = getattr(attn, "norm_q", None)
        norm_k = getattr(attn, "norm_k", None)
        self._unit_qk_norm = bool(
            isinstance(norm_q, nn.RMSNorm)
            and isinstance(norm_k, nn.RMSNorm)
            and norm_q.weight is None
            and norm_k.weight is None
        )

    def _run_attention(
        self,
        hidden: torch.Tensor,
        nx_in: torch.Tensor | None,
        cos_full: torch.Tensor,
        sin_full: torch.Tensor,
        cos_qreg: torch.Tensor,
        sin_qreg: torch.Tensor,
        cos_full_2d: torch.Tensor,
        sin_full_2d: torch.Tensor,
        cos_qreg_2d: torch.Tensor,
        sin_qreg_2d: torch.Tensor,
        cos_tile: torch.Tensor,
        sin_tile: torch.Tensor,
        cos_tile_2d: torch.Tensor,
        sin_tile_2d: torch.Tensor,
        gy_centers: torch.Tensor,
        gx_centers: torch.Tensor,
        flat_box_idx: torch.Tensor,
        t_lat: int,
        h_lat: int,
        w_lat: int,
        n_p: int,
        gh: int,
        gw: int,
        n_s: int,
        win_w: int,
        bilinear: bool,
    ) -> torch.Tensor:
        batch_size = hidden.shape[0]
        n_g = gh * gw
        n_reg_total = n_g * n_s
        blk = self.block
        attn = blk.attn

        nx = nx_in if nx_in is not None else blk.norm1(hidden.float()).to(hidden.dtype)
        qkv = attn.to_qkv(nx).view(batch_size, n_p + n_reg_total, attn.heads, 3 * attn.dim_head)
        del nx

        compiling = torch.compiler.is_compiling()
        fused_prep = None
        if not compiling and self._unit_qk_norm:
            fused_prep = _try_fused_qkv_patch_prep(
                qkv,
                cos_full_2d,
                sin_full_2d,
                cos_qreg_2d,
                sin_qreg_2d,
                n_p=n_p,
                eps_q=float(attn.norm_q.eps),
                eps_k=float(attn.norm_k.eps),
            )

        if fused_prep is not None:
            qp_rot, qp_reg, kp_rot, vp, kp_n = fused_prep
            n_box = flat_box_idx.shape[0] // n_g
            reg_prep = _try_fused_reg_prep(
                qkv,
                n_p=n_p,
                gh=gh,
                gw=gw,
                n_s=n_s,
                n_box=n_box,
                eps_q=float(attn.norm_q.eps),
                eps_k=float(attn.norm_k.eps),
            )
            if reg_prep is not None:
                del qkv
                qr_sdpa, kr_grid, vr_grid, k_sdpa, v_sdpa = reg_prep
                out_bnhd = torch.empty(
                    (batch_size, n_p + n_reg_total, attn.heads, attn.dim_head),
                    device=qp_rot.device,
                    dtype=qp_rot.dtype,
                )
                _launch_win3d_clamped_gridreg_into(
                    qp_rot,
                    qp_reg,
                    kp_rot,
                    vp,
                    kr_grid,
                    vr_grid,
                    gy_centers,
                    gx_centers,
                    out_bnhd[:, :n_p],
                    t_lat=t_lat,
                    h_lat=h_lat,
                    w_lat=w_lat,
                    win_w=win_w,
                    bilinear=bilinear,
                )
                del qp_rot, qp_reg, kp_rot, kr_grid, vr_grid

                box_ok = _try_fused_reg_box_gather_rope(
                    kp_n,
                    vp,
                    flat_box_idx,
                    cos_tile_2d,
                    sin_tile_2d,
                    k_sdpa,
                    v_sdpa,
                    n_g=n_g,
                    n_box=n_box,
                )
                if box_ok:
                    del kp_n, vp
                    out_g = F.scaled_dot_product_attention(qr_sdpa, k_sdpa, v_sdpa)
                    del qr_sdpa, k_sdpa, v_sdpa
                else:
                    kp_box = _apply_rope_inline(
                        kp_n[:, flat_box_idx].view(n_g, n_box, attn.heads, attn.dim_head),
                        cos_tile,
                        sin_tile,
                    ).transpose(1, 2)
                    vp_box = vp[0, :, flat_box_idx].view(attn.heads, n_g, n_box, attn.dim_head).transpose(0, 1)
                    del kp_n, vp
                    k_sdpa[:, :, :n_box].copy_(kp_box)
                    v_sdpa[:, :, :n_box].copy_(vp_box)
                    del kp_box, vp_box
                    out_g = F.scaled_dot_product_attention(qr_sdpa, k_sdpa, v_sdpa)
                    del qr_sdpa, k_sdpa, v_sdpa
                out_bnhd[:, n_p:].copy_(
                    out_g.transpose(1, 2).reshape(batch_size, n_reg_total, attn.heads, attn.dim_head)
                )
                del out_g
                return attn.to_out(out_bnhd.reshape(batch_size, n_p + n_reg_total, -1))

            # Fallback if reg_prep contract does not match.
            reg_qkv = qkv[:, n_p:].contiguous()
            del qkv
            qr_raw, kr_raw, vr_all = torch.chunk(reg_qkv, 3, dim=-1)
            qr_n = attn.norm_q(qr_raw.float()).to(qr_raw.dtype)
            kr_n = attn.norm_k(kr_raw.float()).to(kr_raw.dtype)
            del reg_qkv, qr_raw, kr_raw

            kr_grid = (
                kr_n.view(batch_size, gh, gw, n_s, attn.heads, attn.dim_head).permute(0, 4, 1, 2, 3, 5).contiguous()
            )
            vr_grid = (
                vr_all.view(batch_size, gh, gw, n_s, attn.heads, attn.dim_head).permute(0, 4, 1, 2, 3, 5).contiguous()
            )

            out_bnhd = torch.empty(
                (batch_size, n_p + n_reg_total, attn.heads, attn.dim_head),
                device=qp_rot.device,
                dtype=qp_rot.dtype,
            )
            _launch_win3d_clamped_gridreg_into(
                qp_rot,
                qp_reg,
                kp_rot,
                vp,
                kr_grid,
                vr_grid,
                gy_centers,
                gx_centers,
                out_bnhd[:, :n_p],
                t_lat=t_lat,
                h_lat=h_lat,
                w_lat=w_lat,
                win_w=win_w,
                bilinear=bilinear,
            )
            del qp_rot, qp_reg, kp_rot, kr_grid, vr_grid

            kp_box = _apply_rope_inline(
                kp_n[:, flat_box_idx].view(batch_size * n_g, n_box, attn.heads, attn.dim_head),
                cos_tile,
                sin_tile,
            )
            del kp_n
            vp_box = vp[0, :, flat_box_idx].view(attn.heads, n_g, n_box, attn.dim_head).permute(1, 2, 0, 3)
            del vp
            qr_g = qr_n.view(batch_size * n_g, n_s, attn.heads, attn.dim_head)
            kr_g = kr_n.view(batch_size * n_g, n_s, attn.heads, attn.dim_head)
            vr_g = vr_all.view(batch_size * n_g, n_s, attn.heads, attn.dim_head)
            out_g = F.scaled_dot_product_attention(
                qr_g.transpose(1, 2),
                torch.cat([kp_box, kr_g], dim=1).transpose(1, 2),
                torch.cat([vp_box, vr_g], dim=1).transpose(1, 2),
            )
            del kp_box, vp_box, qr_g, kr_g, vr_g, qr_n, kr_n, vr_all
            out_bnhd[:, n_p:].copy_(out_g.transpose(1, 2).reshape(batch_size, n_reg_total, attn.heads, attn.dim_head))
            del out_g
            return attn.to_out(out_bnhd.reshape(batch_size, n_p + n_reg_total, -1))

        q_raw, k_raw, v_all = torch.chunk(qkv, 3, dim=-1)
        q_n = attn.norm_q(q_raw.float()).to(q_raw.dtype) if attn.norm_q is not None else q_raw
        k_n = attn.norm_k(k_raw.float()).to(k_raw.dtype) if attn.norm_k is not None else k_raw

        qp_n, qr_n = q_n[:, :n_p], q_n[:, n_p:]
        kp_n, kr_n = k_n[:, :n_p], k_n[:, n_p:]
        vp_all, vr_all = v_all[:, :n_p], v_all[:, n_p:]

        qp_rot = _apply_rope_inline(qp_n, cos_full, sin_full).transpose(1, 2).contiguous()
        kp_rot = _apply_rope_inline(kp_n, cos_full, sin_full).transpose(1, 2).contiguous()
        vp = vp_all.transpose(1, 2).contiguous()
        qp_reg = _apply_rope_inline(qp_n, cos_qreg, sin_qreg).transpose(1, 2).contiguous()

        kr_grid = kr_n.view(batch_size, gh, gw, n_s, attn.heads, attn.dim_head).permute(0, 4, 1, 2, 3, 5).contiguous()
        vr_grid = vr_all.view(batch_size, gh, gw, n_s, attn.heads, attn.dim_head).permute(0, 4, 1, 2, 3, 5).contiguous()

        out_p = win3d_clamped_gridreg_op(
            qp_rot,
            qp_reg,
            kp_rot,
            vp,
            kr_grid,
            vr_grid,
            gy_centers,
            gx_centers,
            t_lat,
            h_lat,
            w_lat,
            win_w,
            bilinear,
        )

        # Batched local 16x16xT register context pooling (5 queries x 1,285 keys per grid cell).
        n_box = flat_box_idx.shape[0] // n_g
        kp_box = _apply_rope_inline(
            kp_n[:, flat_box_idx].view(batch_size * n_g, n_box, attn.heads, attn.dim_head),
            cos_tile,
            sin_tile,
        )
        vp_box = vp_all[:, flat_box_idx].view(batch_size * n_g, n_box, attn.heads, attn.dim_head)
        qr_g = qr_n.view(batch_size * n_g, n_s, attn.heads, attn.dim_head)
        kr_g = kr_n.view(batch_size * n_g, n_s, attn.heads, attn.dim_head)
        vr_g = vr_all.view(batch_size * n_g, n_s, attn.heads, attn.dim_head)
        out_g = F.scaled_dot_product_attention(
            qr_g.transpose(1, 2),
            torch.cat([kp_box, kr_g], dim=1).transpose(1, 2),
            torch.cat([vp_box, vr_g], dim=1).transpose(1, 2),
        )
        out_s = (
            out_g.view(batch_size, n_g, attn.heads, n_s, attn.dim_head)
            .permute(0, 2, 1, 3, 4)
            .reshape(batch_size, attn.heads, n_reg_total, attn.dim_head)
        )

        out = torch.cat([out_p, out_s], dim=2)
        return attn.to_out(out.transpose(1, 2).reshape(batch_size, n_p + n_reg_total, -1))

    def _run_ffn(self, hidden: torch.Tensor, nx_in: torch.Tensor | None = None) -> torch.Tensor:
        blk = self.block
        nx = nx_in if nx_in is not None else blk.norm2(hidden.float()).to(hidden.dtype)
        if self._silu_and_mul is not None and not torch.compiler.is_compiling():
            w1_out = blk.ff.w1(nx)
            del nx
            if w1_out.is_cuda and w1_out.dtype in (torch.float16, torch.bfloat16):
                act = self._silu_and_mul(w1_out)
                del w1_out
                return blk.ff.w2(act)
            gate, up = w1_out.chunk(2, dim=-1)
            return blk.ff.w2(blk.ff.act_fn(gate) * up)
        return blk.ff(nx)

    def forward(
        self,
        hidden: torch.Tensor,
        cos_full: torch.Tensor,
        sin_full: torch.Tensor,
        cos_qreg: torch.Tensor,
        sin_qreg: torch.Tensor,
        cos_full_2d: torch.Tensor,
        sin_full_2d: torch.Tensor,
        cos_qreg_2d: torch.Tensor,
        sin_qreg_2d: torch.Tensor,
        cos_tile: torch.Tensor,
        sin_tile: torch.Tensor,
        cos_tile_2d: torch.Tensor,
        sin_tile_2d: torch.Tensor,
        gy_centers: torch.Tensor,
        gx_centers: torch.Tensor,
        flat_box_idx: torch.Tensor,
        t_lat: int,
        h_lat: int,
        w_lat: int,
        n_p: int,
        gh: int,
        gw: int,
        n_s: int,
        win_w: int,
        bilinear: bool,
        nx_in: torch.Tensor | None = None,
        next_norm: nn.Module | None = None,
        compute_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        blk = self.block
        a_out = self._run_attention(
            hidden,
            nx_in,
            cos_full,
            sin_full,
            cos_qreg,
            sin_qreg,
            cos_full_2d,
            sin_full_2d,
            cos_qreg_2d,
            sin_qreg_2d,
            cos_tile,
            sin_tile,
            cos_tile_2d,
            sin_tile_2d,
            gy_centers,
            gx_centers,
            flat_box_idx,
            t_lat,
            h_lat,
            w_lat,
            n_p,
            gh,
            gw,
            n_s,
            win_w,
            bilinear,
        )
        del nx_in
        use_scale = bool(getattr(blk, "use_scale", False))
        compiling = torch.compiler.is_compiling()
        scale1 = getattr(blk, "scale1", None) if use_scale else None
        out_dt = compute_dtype if compute_dtype is not None else a_out.dtype

        nx2 = None
        if not compiling:
            nx2 = _try_fused_scaled_res_rmsnorm(hidden, a_out, scale1, blk.norm2, out_dtype=out_dt)
        if nx2 is None:
            if scale1 is not None:
                updated = None if compiling else try_scaled_residual_exact(hidden, a_out, scale1)
                if updated is not None:
                    hidden = updated
                elif compiling:
                    hidden = hidden + a_out * scale1
                else:
                    hidden.add_(a_out * scale1)
            elif compiling:
                hidden = hidden + a_out
            else:
                hidden.add_(a_out)
        del a_out

        f_out = self._run_ffn(hidden, nx2)
        del nx2
        scale2 = getattr(blk, "scale2", None) if use_scale else None
        if not compiling:
            next_nx = _try_fused_scaled_res_rmsnorm(
                hidden,
                f_out,
                scale2,
                next_norm,
                out_dtype=out_dt,
            )
            if next_nx is not None:
                del f_out
                return hidden, (next_nx if next_norm is not None else None)

        if scale2 is not None:
            updated = None if compiling else try_scaled_residual_exact(hidden, f_out, scale2)
            if updated is not None:
                return updated, None
            if compiling:
                return hidden + f_out * scale2, None
            hidden.add_(f_out * scale2)
            return hidden, None
        if compiling:
            return hidden + f_out, None
        hidden.add_(f_out)
        return hidden, None


def _validate_vit3d_decoder_contract(klvae: nn.Module) -> bool:
    """Verify the checkpoint exposes the expected non-causal ViT3DDecoder layout."""
    if not getattr(klvae, "use_vit_decoder", False):
        return False
    if not isinstance(getattr(klvae, "post_quant_conv", None), nn.Module):
        return False
    decoder = getattr(klvae, "decoder", None)
    if not isinstance(decoder, nn.Module):
        return False
    if bool(getattr(decoder, "t_causal", False)) or bool(getattr(decoder, "spatial_parallel", False)):
        return False
    blocks = getattr(decoder, "transformer_blocks", None)
    if not isinstance(blocks, nn.ModuleList) or not blocks:
        return False
    if not isinstance(getattr(decoder, "x_embedder", None), nn.Linear):
        return False
    if not isinstance(getattr(decoder, "proj_out", None), nn.Linear):
        return False
    if not callable(getattr(decoder, "pos_embed", None)):
        return False
    if not isinstance(getattr(decoder, "norm_out", None), nn.Module):
        return False
    num_reg = getattr(decoder, "num_register_tokens", None)
    if not isinstance(num_reg, int) or num_reg <= 0 or (1 + num_reg) > _SUPPORTED_MAX_REGISTERS:
        return False
    if not isinstance(getattr(decoder, "register_tokens", None), torch.Tensor):
        return False
    cfg = getattr(decoder, "config", None)
    if cfg is None or not isinstance(getattr(cfg, "patch_size", None), int):
        return False
    if not isinstance(getattr(cfg, "patch_size_t", None), int):
        return False
    for blk in blocks:
        attn = getattr(blk, "attn", None)
        if attn is None or getattr(attn, "dim_head", None) != _SUPPORTED_HEAD_DIM:
            return False
        if not isinstance(getattr(attn, "heads", None), int):
            return False
    return True


def _linear_with_weight_dtype(linear: nn.Linear, tensor: torch.Tensor) -> torch.Tensor:
    target_dtype = linear.weight.dtype
    out = linear(tensor.to(target_dtype))
    return out.to(tensor.dtype) if out.dtype != tensor.dtype else out


class _UntiledWindowRunner:
    """State holder and cached geometry table for untiled MiniMax-H3 video VAE decode."""

    def __init__(
        self,
        klvae: nn.Module,
        reference_tiled_decode: Any,
        config: UntiledWindowConfig,
        *,
        compile_blocks: bool,
    ) -> None:
        self.klvae = klvae
        self.reference_tiled_decode = reference_tiled_decode
        self.config = config
        self._blocks: list[nn.Module] = []
        for blk in klvae.decoder.transformer_blocks:
            wrapped: nn.Module = _UntiledTransformerBlock(blk)
            if compile_blocks and hasattr(torch, "compile"):
                wrapped = torch.compile(wrapped, dynamic=True)
            self._blocks.append(wrapped)
        self._geom_cache: dict[tuple[int, int, int, str, int | None], dict[str, Any]] = {}

    def _get_geometry(
        self,
        t_lat: int,
        h_lat: int,
        w_lat: int,
        device: torch.device,
    ) -> dict[str, Any]:
        key = (t_lat, h_lat, w_lat, device.type, device.index)
        cached = self._geom_cache.get(key)
        if cached is not None:
            return cached

        dec = self.klvae.decoder
        ys, xs, gy_centers, gx_centers = build_grid_anchors(
            h_lat,
            w_lat,
            self.config.grid_stride,
            tile_lat=_DEFAULT_TILE_LATENT,
            device=device,
        )
        gh, gw = len(ys), len(xs)

        # Compute 3D RoPE angles strictly in FP32 to avoid BF16/FP16 coordinate quantization.
        ct = 2.0 * (torch.arange(0.5, t_lat, dtype=torch.float32, device=device) / t_lat) - 1.0
        cy_full = (torch.arange(0.5, h_lat, dtype=torch.float32, device=device) - h_lat / 2.0) * (
            2.0 / _DEFAULT_TILE_LATENT
        )
        cx_full = (torch.arange(0.5, w_lat, dtype=torch.float32, device=device) - w_lat / 2.0) * (
            2.0 / _DEFAULT_TILE_LATENT
        )
        ids_full = torch.stack(torch.meshgrid(ct, cy_full, cx_full, indexing="ij"), dim=-1).flatten(0, 2).unsqueeze(0)
        cos_full, sin_full = dec.pos_embed(ids_full)

        yy = torch.arange(h_lat, dtype=torch.float32, device=device)
        xx = torch.arange(w_lat, dtype=torch.float32, device=device)
        ngy = torch.argmin((yy[:, None] - gy_centers[None, :]).abs(), dim=1)
        ngx = torch.argmin((xx[:, None] - gx_centers[None, :]).abs(), dim=1)
        cy_reg = (yy - gy_centers[ngy]) * (2.0 / _DEFAULT_TILE_LATENT)
        cx_reg = (xx - gx_centers[ngx]) * (2.0 / _DEFAULT_TILE_LATENT)
        ids_qreg = torch.stack(torch.meshgrid(ct, cy_reg, cx_reg, indexing="ij"), dim=-1).flatten(0, 2).unsqueeze(0)
        cos_qreg, sin_qreg = dec.pos_embed(ids_qreg)

        tile_h = min(_DEFAULT_TILE_LATENT, h_lat)
        tile_w = min(_DEFAULT_TILE_LATENT, w_lat)
        cy_t = 2.0 * (torch.arange(0.5, tile_h, dtype=torch.float32, device=device) / tile_h) - 1.0
        cx_t = 2.0 * (torch.arange(0.5, tile_w, dtype=torch.float32, device=device) / tile_w) - 1.0
        ids_tile = torch.stack(torch.meshgrid(ct, cy_t, cx_t, indexing="ij"), dim=-1).flatten(0, 2).unsqueeze(0)
        cos_tile, sin_tile = dec.pos_embed(ids_tile)

        tt = torch.arange(t_lat, device=device)[:, None, None]
        box_idx_list = [
            (
                tt * (h_lat * w_lat)
                + torch.arange(y0_g, y0_g + tile_h, device=device)[None, :, None] * w_lat
                + torch.arange(x0_g, x0_g + tile_w, device=device)[None, None, :]
            ).reshape(-1)
            for y0_g in ys
            for x0_g in xs
        ]
        flat_box_idx = torch.stack(box_idx_list, dim=0).reshape(-1)

        n_p = t_lat * h_lat * w_lat
        entry = {
            "gh": gh,
            "gw": gw,
            "gy_centers": gy_centers,
            "gx_centers": gx_centers,
            "cos_full": cos_full,
            "sin_full": sin_full,
            "cos_qreg": cos_qreg,
            "sin_qreg": sin_qreg,
            "cos_full_2d": cos_full.reshape(n_p, -1).contiguous(),
            "sin_full_2d": sin_full.reshape(n_p, -1).contiguous(),
            "cos_qreg_2d": cos_qreg.reshape(n_p, -1).contiguous(),
            "sin_qreg_2d": sin_qreg.reshape(n_p, -1).contiguous(),
            "cos_tile": cos_tile,
            "sin_tile": sin_tile,
            "cos_tile_2d": cos_tile.reshape(t_lat * tile_h * tile_w, -1).contiguous(),
            "sin_tile_2d": sin_tile.reshape(t_lat * tile_h * tile_w, -1).contiguous(),
            "flat_box_idx": flat_box_idx,
        }
        # Bound cache size so dynamic resolutions never leak device memory.
        if len(self._geom_cache) >= 8:
            self._geom_cache.clear()
        self._geom_cache[key] = entry
        return entry

    def _decode_single_chunk(self, z_chunk: torch.Tensor) -> torch.Tensor:
        klvae = self.klvae
        dec = klvae.decoder
        x = klvae.post_quant_conv(z_chunk)
        batch_size, channels, t_lat, h_lat, w_lat = x.shape
        patch_size = int(dec.config.patch_size)
        patch_size_t = int(dec.config.patch_size_t)
        n_s = 1 + int(dec.num_register_tokens)

        # Pack [B, C, T, H, W] -> [B, T*H*W, C] identically to _pack_tensors_3d(..., 1, 1).
        hidden_p = x.permute(0, 2, 3, 4, 1).reshape(batch_size, t_lat * h_lat * w_lat, channels)
        with torch.autocast(device_type=x.device.type, enabled=False):
            hidden_p = _linear_with_weight_dtype(dec.x_embedder, hidden_p)
        n_p = hidden_p.shape[1]

        geom = self._get_geometry(t_lat, h_lat, w_lat, x.device)
        gh, gw = geom["gh"], geom["gw"]
        n_g = gh * gw

        reg_tokens = dec.register_tokens.to(device=hidden_p.device, dtype=hidden_p.dtype).expand(batch_size, -1, -1)
        reg_one = torch.cat([reg_tokens, torch.zeros_like(hidden_p[:, 0:1, :])], dim=1)
        hidden = torch.cat([hidden_p, reg_one.repeat(1, n_g, 1)], dim=1)

        compute_dtype = (
            torch.get_autocast_dtype(hidden.device.type)
            if torch.is_autocast_enabled(hidden.device.type)
            else self._blocks[0].block.attn.to_qkv.weight.dtype
        )
        nx_in = (
            _try_fused_scaled_res_rmsnorm(hidden, None, None, self._blocks[0].block.norm1, out_dtype=compute_dtype)
            if not self.config.compile_blocks
            else None
        )
        n_blocks = len(self._blocks)
        for idx, blk in enumerate(self._blocks):
            next_norm = (
                self._blocks[idx + 1].block.norm1 if (idx + 1 < n_blocks and not self.config.compile_blocks) else None
            )
            hidden, nx_in = blk(
                hidden,
                geom["cos_full"],
                geom["sin_full"],
                geom["cos_qreg"],
                geom["sin_qreg"],
                geom["cos_full_2d"],
                geom["sin_full_2d"],
                geom["cos_qreg_2d"],
                geom["sin_qreg_2d"],
                geom["cos_tile"],
                geom["sin_tile"],
                geom["cos_tile_2d"],
                geom["sin_tile_2d"],
                geom["gy_centers"],
                geom["gx_centers"],
                geom["flat_box_idx"],
                t_lat,
                h_lat,
                w_lat,
                n_p,
                gh,
                gw,
                n_s,
                self.config.window_size,
                self.config.bilinear,
                nx_in=nx_in,
                next_norm=next_norm,
                compute_dtype=compute_dtype,
            )

        hidden = dec.norm_out(hidden.float()).to(hidden.dtype)
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = _linear_with_weight_dtype(dec.proj_out, hidden)[:, :n_p, :]

        # Unpack [B, T*H*W, out_ch*pst*ps*ps] -> [B, out_ch, T*pst, H*ps, W*ps].
        out_ch = out.shape[-1] // (patch_size_t * patch_size * patch_size)
        return (
            out.view(batch_size, t_lat, h_lat, w_lat, out_ch, patch_size_t, patch_size, patch_size)
            .permute(0, 4, 1, 5, 2, 6, 3, 7)
            .contiguous()
            .reshape(batch_size, out_ch, t_lat * patch_size_t, h_lat * patch_size, w_lat * patch_size)
        )

    def _parallel_state(self) -> tuple[int, int, Any]:
        if not bool(getattr(self.klvae, "parallel_tiling", False)):
            return 0, 1, None
        module_globals = getattr(self.reference_tiled_decode, "__globals__", {})
        get_state = module_globals.get("get_parallel_state")
        if not callable(get_state):
            return 0, 1, None
        state = get_state()
        sp_size = int(state.get("sp_size", 1))
        sp_rank = int(state.get("sp_rank", 0))
        group = state.get("sp_process_group")
        if sp_size <= 1 or group is None or not dist.is_initialized():
            return 0, 1, None
        return sp_rank, sp_size, group

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Drop-in replacement for ``klvae.tiled_decode(z)`` with conservative fallback."""
        dec = self.klvae.decoder
        fp32_without_autocast = (
            z.is_cuda and not torch.is_autocast_enabled(z.device.type) and dec.x_embedder.weight.dtype == torch.float32
        )
        if (
            self.klvae.training
            or z.ndim != 5
            or z.shape[0] != 1
            or not z.is_cuda
            or not HAS_TRITON
            or fp32_without_autocast
            or (z.shape[-2] <= self.config.window_size and z.shape[-1] <= self.config.window_size)
        ):
            return self.reference_tiled_decode(z)

        sp_rank, sp_size, group = self._parallel_state()
        if sp_size <= 1:
            return self._decode_single_chunk(z)

        w_lat = int(z.shape[-1])
        if w_lat < sp_size * self.config.window_size:
            return self.reference_tiled_decode(z)

        slices, _, _ = compute_split_halo_slices(w_lat, sp_size, self.config.halo_lat)
        start_lat, end_lat = slices[sp_rank]
        local_dec = self._decode_single_chunk(z[..., start_lat:end_lat].contiguous()).contiguous()
        gathered = [torch.empty_like(local_dec) for _ in range(sp_size)]
        dist.all_gather(gathered, local_dec, group=group)
        return merge_split_halo_strips(gathered, slices, int(self.klvae.vae_ratio), self.klvae.blend)


def install_h3_vae_untiled_window(
    klvae: nn.Module,
    *,
    device: torch.device,
    config: UntiledWindowConfig | None = None,
    allow_compile: bool = False,
) -> bool:
    """Install the opt-in untiled shift-equivariant window-register decoder on ``klvae``."""
    if getattr(klvae, "_omni_h3_vae_untiled_window_installed", False):
        return True
    if device.type != "cuda" or not HAS_TRITON or not current_omni_platform.is_cuda_alike():
        return False
    if not _validate_vit3d_decoder_contract(klvae):
        logger.warning(
            "Skipping MiniMax-H3 untiled window VAE decoder: checkpoint %s does not match ViT3DDecoder contract",
            type(klvae).__name__,
        )
        return False

    cfg = config or UntiledWindowConfig()
    reference_tiled_decode = klvae.tiled_decode
    runner = _UntiledWindowRunner(
        klvae,
        reference_tiled_decode,
        cfg,
        compile_blocks=bool(cfg.compile_blocks or allow_compile),
    )

    def _patched_tiled_decode(_self: nn.Module, z: torch.Tensor) -> torch.Tensor:
        return runner.decode(z)

    klvae._omni_reference_tiled_decode = reference_tiled_decode
    klvae._omni_untiled_window_runner = runner
    klvae.tiled_decode = MethodType(_patched_tiled_decode, klvae)
    klvae._omni_h3_vae_untiled_window_installed = True
    logger.info(
        "Installed MiniMax-H3 opt-in untiled window-register VAE decoder: "
        "window_size=%d grid_stride=%d bilinear=%s halo_lat=%d compile=%s device=%s",
        cfg.window_size,
        cfg.grid_stride,
        cfg.bilinear,
        cfg.halo_lat,
        bool(cfg.compile_blocks or allow_compile),
        device,
    )
    return True


__all__ = [
    "UntiledWindowConfig",
    "build_grid_anchors",
    "compute_split_halo_slices",
    "install_h3_vae_untiled_window",
    "merge_split_halo_strips",
    "win3d_clamped_gridreg_op",
    "win3d_clamped_gridreg_reference",
]
