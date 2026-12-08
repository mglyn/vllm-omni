# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Hardware-pluggable 3D clamped-window + grid-register attention backends for MiniMax-H3 VAE.

This module isolates the 3D sliding-window attention operator used by
``window_register.py`` behind a flat backend registry (mirroring ``dispatch.py``)
so new hardware targets (e.g. SM89/SM90/SM100/SM120 tuned Triton/CUTLASS,
ROCm/HIP, or Ascend NPU kernels) can be plugged in without modifying the
decoder execution path.

Resolution order in ``WIN3D_ATTENTION_BACKENDS`` is most-specific to
most-general, terminating in an always-available pure-PyTorch fallback
(``pytorch_fallback``) that never OOMs on high-resolution latents.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

_SUPPORTED_HEAD_DIM = 64
_SUPPORTED_MAX_REGISTERS = 16
_RCP_LN2 = 1.4426950408889634
# Dense O(N_p^2) reference is only used for small token counts (e.g. unit tests);
# larger shapes use the spatial-tile chunked PyTorch fallback to avoid OOM.
_DENSE_REFERENCE_MAX_TOKENS = 2048

Win3DAttentionFn = Callable[
    [
        torch.Tensor,  # qp_rot: [B, H, N_p, D]
        torch.Tensor,  # kp_rot: [B, H, N_p, D]
        torch.Tensor,  # vp: [B, H, N_p, D]
        torch.Tensor,  # kr_grid: [B, H, gh, gw, n_reg, D] (pre-rotated by anchor RoPE)
        torch.Tensor,  # vr_grid: [B, H, gh, gw, n_reg, D]
        torch.Tensor,  # gy_centers: [gh]
        torch.Tensor,  # gx_centers: [gw]
        int,  # t_lat
        int,  # h_lat
        int,  # w_lat
        int,  # win_w
        bool,  # bilinear (True: C^1 smoothstep 4-anchor log(w); False: nearest 1-anchor)
    ],
    torch.Tensor | None,
]

Win3DAttentionIntoFn = Callable[
    [
        torch.Tensor,  # qp_rot: [B, H, N_p, D]
        torch.Tensor,  # kp_rot: [B, H, N_p, D]
        torch.Tensor,  # vp: [B, H, N_p, D]
        torch.Tensor,  # kr_grid: [B, H, gh, gw, n_reg, D] (pre-rotated by anchor RoPE)
        torch.Tensor,  # vr_grid: [B, H, gh, gw, n_reg, D]
        torch.Tensor,  # gy_centers: [gh]
        torch.Tensor,  # gx_centers: [gw]
        torch.Tensor,  # out_bnhd: [B, N_p, H, D]
        int,  # t_lat
        int,  # h_lat
        int,  # w_lat
        int,  # win_w
        bool,  # bilinear
    ],
    bool,
]


@dataclass(frozen=True)
class Win3DAttentionBackend:
    """One hardware implementation of 3D clamped-window + grid-register attention.

    New hardware backends only need to implement ``forward`` (returning
    ``[B, H, N_p, D]``, or ``None`` to fall through to the next backend).
    Implementing ``forward_into`` is optional and enables zero-copy writes
    directly into ``[B, N_p, H, D]`` on the eager decoder hot path.
    """

    name: str
    supports: Callable[[torch.device], bool]
    forward: Win3DAttentionFn
    forward_into: Win3DAttentionIntoFn | None = None
    is_accelerated: bool = True


@dataclass(frozen=True)
class Win3DTritonConfig:
    """Per-architecture Triton launch schedule for the Shared-KV 3D attention kernel."""

    # 3D video chunks (t_lat > 1): spatio-temporal Shared-KV tiling.
    bt_3d: int = 8
    bh_3d: int = 4
    bw_3d: int = 4
    block_k_3d: int = 64
    num_warps_3d: int = 4
    num_stages_3d: int = 2
    # 2D single-frame / image chunks (t_lat == 1).
    bt_2d: int = 1
    bh_2d: int = 8
    bw_2d: int = 8
    block_k_2d: int = 64
    num_warps_2d: int = 4
    num_stages_2d: int = 3

    def for_t(self, t_lat: int) -> tuple[int, int, int, int, int, int]:
        if t_lat > 1:
            return (
                self.bt_3d,
                self.bh_3d,
                self.bw_3d,
                self.block_k_3d,
                self.num_warps_3d,
                self.num_stages_3d,
            )
        return (
            self.bt_2d,
            self.bh_2d,
            self.bw_2d,
            self.block_k_2d,
            self.num_warps_2d,
            self.num_stages_2d,
        )


if HAS_TRITON:

    @triton.jit
    def _win3d_clamped_gridreg_fwd_kernel(
        q_rot_ptr,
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
        full_tile: tl.constexpr,
    ):
        """Fused 3D 4-Box Overlap Mixture + Exact-RoPE 4-anchor log2(w) online-softmax attention.

        Both patch keys and anchor register keys are drawn from the same fixed ``win_w x win_w``
        anchor boxes ``B_g``, weighted per query by C^1 smoothstep ``boxoverlap`` weights ``w_g``
        (transitioning strictly across each pair's box overlap, so every active box strictly
        contains the query and interior pixels share an identical fixed 16x16 key set with zero
        sliding-window 16px patch-grid sawtooth).

        Uses the exact softmax decomposition identity
        ``sum_{g: k in B_g} exp(s_k + log w_g) == exp(s_k + log(sum_{g: k in B_g} w_g))``:
        shifting the running online-softmax maximum ``m_work = m_i - log2(w_a)`` per anchor box
        reduces each active box (register + 256 patch keys) to a flat, unmasked FlashAttention
        loop with zero 2D mask/bias operations and zero register spilling.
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

        # Load q_rot once and pre-scale by sm_scale_log2 for both register and patch dots.
        q_rot = tl.load(
            q_rot_ptr + q_base + q_idx[:, None] * stride_qn_a + offs_d[None, :] * stride_qd,
            mask=q_valid[:, None],
            other=0.0,
        )
        q_rot = (q_rot.to(tl.float32) * sm_scale_log2).to(q_rot.dtype)

        if full_tile:
            tile_h_f = float(win_w)
            tile_w_f = float(win_w)
        else:
            tile_h = tl.minimum(win_w, h_lat)
            tile_w = tl.minimum(win_w, w_lat)
            tile_h_f = tile_h.to(tl.float32)
            tile_w_f = tile_w.to(tl.float32)
        half_tile_y = 0.5 * (tile_h_f - 1.0)
        half_tile_x = 0.5 * (tile_w_f - 1.0)

        # Scalar-only bracket search + box-overlap support tightening for CTA active anchors.
        y_min = (ty * bh).to(tl.float32)
        y_max = tl.minimum((ty + 1) * bh - 1, h_lat - 1).to(tl.float32)
        x_min = (tx * bw).to(tl.float32)
        x_max = tl.minimum((tx + 1) * bw - 1, w_lat - 1).to(tl.float32)

        sy_lo = tl.zeros([], dtype=tl.int32)
        sy_hi = tl.zeros([], dtype=tl.int32)
        for idx in range(0, gh):
            c_val = tl.load(gy_centers_ptr + idx)
            sy_lo += tl.where(y_min > c_val, 1, 0)
            sy_hi += tl.where(y_max > c_val, 1, 0)
        gy_lo = tl.maximum(tl.minimum(tl.maximum(sy_lo, 1), tl.maximum(gh - 1, 0)) - 1, 0)
        gy_hi = tl.minimum(tl.maximum(sy_hi, 1), tl.maximum(gh - 1, 0))

        sx_lo = tl.zeros([], dtype=tl.int32)
        sx_hi = tl.zeros([], dtype=tl.int32)
        for idx in range(0, gw):
            c_val = tl.load(gx_centers_ptr + idx)
            sx_lo += tl.where(x_min > c_val, 1, 0)
            sx_hi += tl.where(x_max > c_val, 1, 0)
        gx_lo = tl.maximum(tl.minimum(tl.maximum(sx_lo, 1), tl.maximum(gw - 1, 0)) - 1, 0)
        gx_hi = tl.minimum(tl.maximum(sx_hi, 1), tl.maximum(gw - 1, 0))

        gy_lo_act = gy_lo
        if (gy_lo < gy_hi) & (gh > 1):
            c0 = tl.load(gy_centers_ptr + gy_lo)
            c1 = tl.load(gy_centers_ptr + gy_lo + 1)
            r_edge = 0.5 * (c0 + c1) + tl.maximum(1.0, 0.5 * (tile_h_f - (c1 - c0)))
            gy_lo_act = tl.where(y_min >= (r_edge if bilinear else 0.5 * (c0 + c1)), gy_lo + 1, gy_lo)
        gy_hi_act = gy_hi
        if (gy_hi > gy_lo_act) & (gh > 1):
            c0 = tl.load(gy_centers_ptr + gy_hi - 1)
            c1 = tl.load(gy_centers_ptr + gy_hi)
            l_edge = 0.5 * (c0 + c1) - tl.maximum(1.0, 0.5 * (tile_h_f - (c1 - c0)))
            if bilinear:
                gy_hi_act = tl.where(y_max <= l_edge, gy_hi - 1, gy_hi)
            else:
                gy_hi_act = tl.where(y_max < 0.5 * (c0 + c1), gy_hi - 1, gy_hi)

        gx_lo_act = gx_lo
        if (gx_lo < gx_hi) & (gw > 1):
            c0 = tl.load(gx_centers_ptr + gx_lo)
            c1 = tl.load(gx_centers_ptr + gx_lo + 1)
            r_edge = 0.5 * (c0 + c1) + tl.maximum(1.0, 0.5 * (tile_w_f - (c1 - c0)))
            gx_lo_act = tl.where(x_min >= (r_edge if bilinear else 0.5 * (c0 + c1)), gx_lo + 1, gx_lo)
        gx_hi_act = gx_hi
        if (gx_hi > gx_lo_act) & (gw > 1):
            c0 = tl.load(gx_centers_ptr + gx_hi - 1)
            c1 = tl.load(gx_centers_ptr + gx_hi)
            l_edge = 0.5 * (c0 + c1) - tl.maximum(1.0, 0.5 * (tile_w_f - (c1 - c0)))
            if bilinear:
                gx_hi_act = tl.where(x_max <= l_edge, gx_hi - 1, gx_hi)
            else:
                gx_hi_act = tl.where(x_max < 0.5 * (c0 + c1), gx_hi - 1, gx_hi)

        offs_r = tl.arange(0, 16)
        r_valid = offs_r < n_reg
        reg_inner = offs_r[:, None] * stride_gr + offs_d[None, :] * stride_gd

        offs_k = tl.arange(0, block_k)
        k_head_ptr = k_rot_ptr + k_base
        v_head_ptr = v_p_ptr + k_base

        if full_tile:
            spatial_c: tl.constexpr = win_w * win_w
            n_sp_blks: tl.constexpr = (spatial_c + block_k - 1) // block_k
            total_blks = t_lat * n_sp_blks
        else:
            spatial_box = tile_h * tile_w
            n_sp_blks = tl.cdiv(spatial_box, block_k)
            total_blks = t_lat * n_sp_blks

        m_i = tl.full([bt * bh * bw], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([bt * bh * bw], dtype=tl.float32)
        acc = tl.zeros([bt * bh * bw, head_dim], dtype=tl.float32)

        n_ay = gy_hi_act - gy_lo_act + 1
        n_ax = gx_hi_act - gx_lo_act + 1
        n_boxes = n_ay * n_ax

        for box_idx in range(0, n_boxes):
            ay = gy_lo_act + (box_idx // n_ax)
            ax = gx_lo_act + (box_idx % n_ax)

            # Recompute exact 1D searchsorted-consistent boxoverlap weights for (ay, ax)
            # per box so zero intermediate anchor-weight vectors are held live across the K loop.
            qy_f = (ty * bh + ((offs_q % bhbw) // bw)).to(tl.float32)
            c_ay = tl.load(gy_centers_ptr + ay)
            if gh == 1:
                w_y = tl.full([bt * bh * bw], 1.0, dtype=tl.float32)
            else:
                w_y = tl.zeros([bt * bh * bw], dtype=tl.float32)
                if ay > 0:
                    c_prev = tl.load(gy_centers_ptr + ay - 1)
                    mid_p = 0.5 * (c_prev + c_ay)
                    hov_p = tl.maximum(1.0, 0.5 * (tile_h_f - (c_ay - c_prev)))
                    u_l = tl.minimum(tl.maximum((qy_f - (mid_p - hov_p)) / (2.0 * hov_p), 0.0), 1.0)
                    w_l = (u_l * u_l * (3.0 - 2.0 * u_l)) if bilinear else tl.where(u_l >= 0.5, 1.0, 0.0)
                    in_left = ((qy_f > c_prev) | (ay == 1)) & ((qy_f <= c_ay) | (ay == gh - 1))
                    w_y = tl.where(in_left, w_l, w_y)
                if ay + 1 < gh:
                    c_next = tl.load(gy_centers_ptr + ay + 1)
                    mid_n = 0.5 * (c_ay + c_next)
                    hov_n = tl.maximum(1.0, 0.5 * (tile_h_f - (c_next - c_ay)))
                    u_r = tl.minimum(tl.maximum((qy_f - (mid_n - hov_n)) / (2.0 * hov_n), 0.0), 1.0)
                    w_r = (1.0 - u_r * u_r * (3.0 - 2.0 * u_r)) if bilinear else tl.where(u_r < 0.5, 1.0, 0.0)
                    in_right = ((qy_f > c_ay) | (ay == 0)) & ((qy_f <= c_next) | (ay + 1 == gh - 1))
                    w_y = tl.where(in_right, w_r, w_y)

            qx_f = (tx * bw + ((offs_q % bhbw) % bw)).to(tl.float32)
            c_ax = tl.load(gx_centers_ptr + ax)
            if gw == 1:
                w_x = tl.full([bt * bh * bw], 1.0, dtype=tl.float32)
            else:
                w_x = tl.zeros([bt * bh * bw], dtype=tl.float32)
                if ax > 0:
                    c_prev = tl.load(gx_centers_ptr + ax - 1)
                    mid_p = 0.5 * (c_prev + c_ax)
                    hov_p = tl.maximum(1.0, 0.5 * (tile_w_f - (c_ax - c_prev)))
                    u_l = tl.minimum(tl.maximum((qx_f - (mid_p - hov_p)) / (2.0 * hov_p), 0.0), 1.0)
                    w_l = (u_l * u_l * (3.0 - 2.0 * u_l)) if bilinear else tl.where(u_l >= 0.5, 1.0, 0.0)
                    in_left = ((qx_f > c_prev) | (ax == 1)) & ((qx_f <= c_ax) | (ax == gw - 1))
                    w_x = tl.where(in_left, w_l, w_x)
                if ax + 1 < gw:
                    c_next = tl.load(gx_centers_ptr + ax + 1)
                    mid_n = 0.5 * (c_ax + c_next)
                    hov_n = tl.maximum(1.0, 0.5 * (tile_w_f - (c_next - c_ax)))
                    u_r = tl.minimum(tl.maximum((qx_f - (mid_n - hov_n)) / (2.0 * hov_n), 0.0), 1.0)
                    w_r = (1.0 - u_r * u_r * (3.0 - 2.0 * u_r)) if bilinear else tl.where(u_r < 0.5, 1.0, 0.0)
                    in_right = ((qx_f > c_ax) | (ax == 0)) & ((qx_f <= c_next) | (ax + 1 == gw - 1))
                    w_x = tl.where(in_right, w_r, w_x)

            w_a = w_y * w_x
            active_a = w_a > 1e-12
            log2_wa = tl.math.log2(tl.maximum(w_a, 1e-12))
            by0 = tl.maximum(0, tl.floor(c_ay - half_tile_y + 0.5).to(tl.int32))
            bx0 = tl.maximum(0, tl.floor(c_ax - half_tile_x + 0.5).to(tl.int32))
            box_base_idx = by0 * w_lat + bx0

            # Shift m_i into box-local log2 frame (inactive queries use 1e20 -> alpha=1, p=0 no-op).
            m_work = tl.where(active_a, m_i - log2_wa, 1e20)

            # 1) Exact-RoPE register keys of anchor box (ay, ax).
            oa = g_base + ay * stride_ggy + ax * stride_ggx + reg_inner
            kr_a = tl.load(k_reg_grid_ptr + oa, mask=r_valid[:, None], other=0.0)
            vr_a = tl.load(v_reg_grid_ptr + oa, mask=r_valid[:, None], other=0.0)
            qk_a = tl.dot(q_rot, tl.trans(kr_a)).to(tl.float32)
            qk_a = tl.where(r_valid[None, :], qk_a, -float("inf"))
            m_new = tl.maximum(m_work, tl.max(qk_a, axis=1))
            alpha = tl.math.exp2(m_work - m_new)
            p_a = tl.math.exp2(qk_a - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p_a, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p_a.to(vr_a.dtype), vr_a).to(tl.float32)
            m_work = m_new

            # 2) Patch keys of anchor box (ay, ax): flat unmasked FlashAttention loop.
            if full_tile:
                for blk_idx in range(0, total_blks):
                    kt = blk_idx // n_sp_blks
                    sp_lin = (blk_idx % n_sp_blks) * block_k + offs_k
                    dy = sp_lin // win_w
                    dx = sp_lin % win_w
                    k_row_off = (kt * hw + box_base_idx + dy * w_lat + dx)[:, None] * stride_kn_a + offs_d[
                        None, :
                    ] * stride_kd
                    k_blk = tl.load(k_head_ptr + k_row_off, eviction_policy="evict_first")
                    qk = tl.dot(q_rot, tl.trans(k_blk))

                    m_ij = tl.maximum(m_work, tl.max(qk, axis=1))
                    alpha = tl.math.exp2(m_work - m_ij)
                    p = tl.math.exp2(qk - m_ij[:, None])
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc *= alpha[:, None]
                    v_blk = tl.load(v_head_ptr + k_row_off, eviction_policy="evict_first")
                    acc = tl.dot(p.to(v_blk.dtype), v_blk, acc)
                    m_work = m_ij
            else:
                for blk_idx in range(0, total_blks):
                    kt = blk_idx // n_sp_blks
                    sp_lin = (blk_idx % n_sp_blks) * block_k + offs_k
                    sp_in = sp_lin < spatial_box
                    dy = sp_lin // tile_w
                    dx = sp_lin % tile_w
                    k_row_off = (kt * hw + box_base_idx + dy * w_lat + dx)[:, None] * stride_kn_a + offs_d[
                        None, :
                    ] * stride_kd
                    k_blk = tl.load(
                        k_head_ptr + k_row_off,
                        mask=sp_in[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    qk = tl.dot(q_rot, tl.trans(k_blk))
                    qk = tl.where(sp_in[None, :], qk, -float("inf"))

                    m_ij = tl.maximum(m_work, tl.max(qk, axis=1))
                    alpha = tl.math.exp2(m_work - m_ij)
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
                    m_work = m_ij

            # Shift m_work back to global log2 frame (preserve m_i unchanged for inactive queries).
            m_i = tl.where(active_a, m_work + log2_wa, m_i)

        out_val = (acc / l_i[:, None]).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + o_base + q_idx[:, None] * stride_on_a + offs_d[None, :] * stride_od,
            out_val,
            mask=q_valid[:, None],
        )


def _triton_inputs_supported(
    qp_rot: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    out: torch.Tensor | None = None,
) -> bool:
    """Validate runtime tensor contract for the Triton Shared-KV kernel."""
    if not HAS_TRITON or not qp_rot.is_cuda:
        return False
    if qp_rot.dtype not in (torch.float16, torch.bfloat16):
        return False
    if qp_rot.shape[-1] != _SUPPORTED_HEAD_DIM:
        return False
    n_reg = kr_grid.shape[4]
    if n_reg <= 0 or n_reg > _SUPPORTED_MAX_REGISTERS:
        return False
    if (
        qp_rot.stride(-1) != 1
        or kp_rot.stride(-1) != 1
        or vp.stride(-1) != 1
        or kr_grid.stride(-1) != 1
        or vr_grid.stride(-1) != 1
    ):
        return False
    if out is not None and (out.stride(-1) != 1 or out.stride(1) % 64 != 0 or out.stride(2) % 64 != 0):
        return False
    # Current kernel flattens (batch, head) via pid_bh * stride_h and relies on 64-elem alignment hints.
    if (
        kp_rot.stride() != vp.stride()
        or kr_grid.stride() != vr_grid.stride()
        or qp_rot.shape[0] != 1
        or qp_rot.stride(1) % 64 != 0
        or qp_rot.stride(2) % 64 != 0
        or kp_rot.stride(1) % 64 != 0
        or kp_rot.stride(2) % 64 != 0
        or kr_grid.stride(1) % 64 != 0
    ):
        return False
    return True


def _launch_triton_win3d(
    qp_rot: torch.Tensor,
    kp_rot: torch.Tensor,
    vp: torch.Tensor,
    kr_grid: torch.Tensor,
    vr_grid: torch.Tensor,
    gy_centers: torch.Tensor,
    gx_centers: torch.Tensor,
    out: torch.Tensor,
    *,
    out_strides_bhnd: tuple[int, int, int, int],
    t_lat: int,
    h_lat: int,
    w_lat: int,
    win_w: int,
    bilinear: bool,
    config: Win3DTritonConfig,
) -> None:
    batch_size, num_heads, _, head_dim = qp_rot.shape
    gh, gw, n_reg = kr_grid.shape[2], kr_grid.shape[3], kr_grid.shape[4]
    bt, bh, bw, block_k, num_warps, num_stages = config.for_t(t_lat)
    grid = (triton.cdiv(t_lat, bt) * triton.cdiv(h_lat, bh) * triton.cdiv(w_lat, bw), batch_size * num_heads)
    full_tile = (h_lat >= win_w) and (w_lat >= win_w) and ((win_w * win_w) % block_k == 0)
    _win3d_clamped_gridreg_fwd_kernel[grid](
        qp_rot,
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
        out_strides_bhnd[0],
        out_strides_bhnd[1],
        out_strides_bhnd[2],
        out_strides_bhnd[3],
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
        full_tile=full_tile,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def make_triton_win3d_backend(
    name: str,
    supports: Callable[[torch.device], bool],
    config: Win3DTritonConfig,
) -> Win3DAttentionBackend:
    """Create a Triton ``Win3DAttentionBackend`` bound to a hardware launch schedule."""

    def _forward(
        qp_rot: torch.Tensor,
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
    ) -> torch.Tensor | None:
        if not _triton_inputs_supported(qp_rot, kp_rot, vp, kr_grid, vr_grid):
            return None
        out = torch.empty_like(qp_rot)
        _launch_triton_win3d(
            qp_rot,
            kp_rot,
            vp,
            kr_grid,
            vr_grid,
            gy_centers,
            gx_centers,
            out,
            out_strides_bhnd=(out.stride(0), out.stride(1), out.stride(2), out.stride(3)),
            t_lat=t_lat,
            h_lat=h_lat,
            w_lat=w_lat,
            win_w=win_w,
            bilinear=bilinear,
            config=config,
        )
        return out

    def _forward_into(
        qp_rot: torch.Tensor,
        kp_rot: torch.Tensor,
        vp: torch.Tensor,
        kr_grid: torch.Tensor,
        vr_grid: torch.Tensor,
        gy_centers: torch.Tensor,
        gx_centers: torch.Tensor,
        out_bnhd: torch.Tensor,
        t_lat: int,
        h_lat: int,
        w_lat: int,
        win_w: int,
        bilinear: bool,
    ) -> bool:
        if not _triton_inputs_supported(qp_rot, kp_rot, vp, kr_grid, vr_grid, out=out_bnhd):
            return False
        _launch_triton_win3d(
            qp_rot,
            kp_rot,
            vp,
            kr_grid,
            vr_grid,
            gy_centers,
            gx_centers,
            out_bnhd,
            out_strides_bhnd=(out_bnhd.stride(0), out_bnhd.stride(2), out_bnhd.stride(1), out_bnhd.stride(3)),
            t_lat=t_lat,
            h_lat=h_lat,
            w_lat=w_lat,
            win_w=win_w,
            bilinear=bilinear,
            config=config,
        )
        return True

    return Win3DAttentionBackend(
        name=name,
        supports=supports,
        forward=_forward,
        forward_into=_forward_into,
        is_accelerated=True,
    )


def _anchor_weights_1d(
    coords: torch.Tensor,
    centers: torch.Tensor,
    *,
    tile_len: int,
    bilinear: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return exact per-coordinate ``(i0, i1, w0, w1)`` using searchsorted + box-overlap smoothstep."""
    n = centers.numel()
    if n <= 1:
        z = torch.zeros_like(coords, dtype=torch.long)
        return z, z, torch.ones_like(coords, dtype=torch.float32), torch.zeros_like(coords, dtype=torch.float32)
    i1 = torch.searchsorted(centers, coords).clamp(1, n - 1)
    i0 = i1 - 1
    c0 = centers[i0]
    c1 = centers[i1]
    mid = 0.5 * (c0 + c1)
    half_ov = torch.clamp(0.5 * (float(tile_len) - (c1 - c0)), min=1.0)
    u = ((coords - (mid - half_ov)) / (2.0 * half_ov)).clamp(0.0, 1.0)
    if bilinear:
        u = u * u * (3.0 - 2.0 * u)
        return i0, i1, 1.0 - u, u
    pick1 = (u >= 0.5).to(torch.float32)
    return i0, i1, 1.0 - pick1, pick1


def _pack_4anchor_indices_and_logw(
    iy0: torch.Tensor,
    iy1: torch.Tensor,
    wy0: torch.Tensor,
    wy1: torch.Tensor,
    ix0: torch.Tensor,
    ix1: torch.Tensor,
    wx0: torch.Tensor,
    wx1: torch.Tensor,
    gw: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deduplicated 4-anchor flat indices ``[..., 4]`` and ``log(w)`` biases ``[..., 4]``."""
    g00 = iy0 * gw + ix0
    g01 = iy0 * gw + ix1
    g10 = iy1 * gw + ix0
    g11 = iy1 * gw + ix1
    w00 = wy0 * wx0
    w01 = wy0 * wx1
    w10 = wy1 * wx0
    w11 = wy1 * wx1

    same_y = iy0 == iy1
    w00 = torch.where(same_y, w00 + w10, w00)
    w01 = torch.where(same_y, w01 + w11, w01)
    w10 = torch.where(same_y, torch.zeros_like(w10), w10)
    w11 = torch.where(same_y, torch.zeros_like(w11), w11)

    same_x = ix0 == ix1
    w00 = torch.where(same_x, w00 + w01, w00)
    w10 = torch.where(same_x, w10 + w11, w10)
    w01 = torch.where(same_x, torch.zeros_like(w01), w01)
    w11 = torch.where(same_x, torch.zeros_like(w11), w11)

    g_all = torch.stack([g00, g01, g10, g11], dim=-1)
    w_all = torch.stack([w00, w01, w10, w11], dim=-1)
    eps_w = 1e-12
    log_w = torch.where(w_all > eps_w, torch.log(w_all.clamp(min=eps_w)), torch.full_like(w_all, float("-inf")))
    return g_all, log_w


def win3d_clamped_gridreg_reference(
    qp_rot: torch.Tensor,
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
) -> torch.Tensor:
    """Exact PyTorch FP32-accumulated reference matching ``_win3d_clamped_gridreg_fwd_kernel``."""
    batch_size, num_heads, n_p, head_dim = qp_rot.shape
    gh, gw, n_reg = kr_grid.shape[2], kr_grid.shape[3], kr_grid.shape[4]
    sm_scale = 1.0 / math.sqrt(head_dim)
    tile_h = min(win_w, h_lat)
    tile_w = min(win_w, w_lat)
    device = qp_rot.device
    eps_w = 1e-12

    yy = torch.arange(h_lat, device=device)
    xx = torch.arange(w_lat, device=device)
    iy0, iy1, wy0, wy1 = _anchor_weights_1d(yy.float(), gy_centers.float(), tile_len=tile_h, bilinear=bilinear)
    ix0, ix1, wx0, wx1 = _anchor_weights_1d(xx.float(), gx_centers.float(), tile_len=tile_w, bilinear=bilinear)

    ys_starts = torch.clamp(torch.floor(gy_centers.float() - 0.5 * (tile_h - 1) + 0.5).long(), min=0)
    xs_starts = torch.clamp(torch.floor(gx_centers.float() - 0.5 * (tile_w - 1) + 0.5).long(), min=0)

    # Separable 1D key weights [h_lat, h_lat] and [w_lat, w_lat]
    sy0, sy1 = ys_starts[iy0], ys_starts[iy1]
    sx0, sx1 = xs_starts[ix0], xs_starts[ix1]
    in_y0 = (yy[None, :] >= sy0[:, None]) & (yy[None, :] < sy0[:, None] + tile_h)
    in_y1 = (yy[None, :] >= sy1[:, None]) & (yy[None, :] < sy1[:, None] + tile_h)
    wy_mat = torch.where(in_y0, wy0[:, None], 0.0) + torch.where(in_y1 & (iy1 != iy0)[:, None], wy1[:, None], 0.0)

    in_x0 = (xx[None, :] >= sx0[:, None]) & (xx[None, :] < sx0[:, None] + tile_w)
    in_x1 = (xx[None, :] >= sx1[:, None]) & (xx[None, :] < sx1[:, None] + tile_w)
    wx_mat = torch.where(in_x0, wx0[:, None], 0.0) + torch.where(in_x1 & (ix1 != ix0)[:, None], wx1[:, None], 0.0)

    ky_grid = yy.view(1, h_lat, 1).expand(t_lat, h_lat, w_lat).reshape(n_p)
    kx_grid = xx.view(1, 1, w_lat).expand(t_lat, h_lat, w_lat).reshape(n_p)
    w_pp = wy_mat[ky_grid[:, None], ky_grid[None, :]] * wx_mat[kx_grid[:, None], kx_grid[None, :]]
    log_w_pp = torch.where(w_pp > eps_w, torch.log(w_pp.clamp(min=eps_w)), torch.full_like(w_pp, float("-inf")))

    scores_pp = torch.matmul(qp_rot.float(), kp_rot.float().transpose(-1, -2)) * sm_scale + log_w_pp[None, None, :, :]

    g_all, log_w = _pack_4anchor_indices_and_logw(
        iy0[ky_grid],
        iy1[ky_grid],
        wy0[ky_grid],
        wy1[ky_grid],
        ix0[kx_grid],
        ix1[kx_grid],
        wx0[kx_grid],
        wx1[kx_grid],
        gw,
    )  # [N_p, 4]

    kr_flat = kr_grid.reshape(batch_size, num_heads, gh * gw, n_reg, head_dim)
    vr_flat = vr_grid.reshape(batch_size, num_heads, gh * gw, n_reg, head_dim)
    kr_q = kr_flat[:, :, g_all, :, :].reshape(batch_size, num_heads, n_p, 4 * n_reg, head_dim)
    vr_q = vr_flat[:, :, g_all, :, :].reshape(batch_size, num_heads, n_p, 4 * n_reg, head_dim)

    log_w_rep = log_w.unsqueeze(-1).expand(n_p, 4, n_reg).reshape(1, 1, n_p, 4 * n_reg)
    scores_pr = torch.einsum("bhnd,bhnkd->bhnk", qp_rot.float(), kr_q.float()) * sm_scale + log_w_rep
    scores = torch.cat([scores_pr, scores_pp], dim=-1)
    probs = torch.softmax(scores, dim=-1)
    n_reg_4 = 4 * n_reg
    out_reg = torch.einsum("bhnk,bhnkd->bhnd", probs[..., :n_reg_4], vr_q.float())
    out_patch = torch.matmul(probs[..., n_reg_4:], vp.float())
    return (out_reg + out_patch).to(qp_rot.dtype)


def _win3d_clamped_gridreg_tiled_fallback(
    qp_rot: torch.Tensor,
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
    """Memory-safe pure-PyTorch tiled fallback matching 4-Box Overlap Mixture + Exact-RoPE semantics."""
    if tile_bh is None:
        tile_bh = 4 if t_lat > 1 else 8
    if tile_bw is None:
        tile_bw = 4 if t_lat > 1 else 8
    batch_size, num_heads, _, head_dim = qp_rot.shape
    gh, gw, n_reg = kr_grid.shape[2], kr_grid.shape[3], kr_grid.shape[4]
    n_reg_4 = 4 * n_reg
    sm_scale = 1.0 / math.sqrt(head_dim)
    tile_h = min(win_w, h_lat)
    tile_w = min(win_w, w_lat)
    device = qp_rot.device
    eps_w = 1e-12

    qp_rot_5d = qp_rot.view(batch_size, num_heads, t_lat, h_lat, w_lat, head_dim)
    kp_rot_5d = kp_rot.view(batch_size, num_heads, t_lat, h_lat, w_lat, head_dim)
    vp_5d = vp.view(batch_size, num_heads, t_lat, h_lat, w_lat, head_dim)
    kr_flat = kr_grid.reshape(batch_size, num_heads, gh * gw, n_reg, head_dim)
    vr_flat = vr_grid.reshape(batch_size, num_heads, gh * gw, n_reg, head_dim)
    out_5d = torch.empty_like(qp_rot_5d)

    yy = torch.arange(h_lat, device=device, dtype=torch.float32)
    xx = torch.arange(w_lat, device=device, dtype=torch.float32)
    iy0_all, iy1_all, wy0_all, wy1_all = _anchor_weights_1d(yy, gy_centers.float(), tile_len=tile_h, bilinear=bilinear)
    ix0_all, ix1_all, wx0_all, wx1_all = _anchor_weights_1d(xx, gx_centers.float(), tile_len=tile_w, bilinear=bilinear)
    ys_starts = torch.clamp(torch.floor(gy_centers.float() - 0.5 * (tile_h - 1) + 0.5).long(), min=0)
    xs_starts = torch.clamp(torch.floor(gx_centers.float() - 0.5 * (tile_w - 1) + 0.5).long(), min=0)

    n_tiles_y = math.ceil(h_lat / tile_bh)
    n_tiles_x = math.ceil(w_lat / tile_bw)

    for ty in range(n_tiles_y):
        qy0 = ty * tile_bh
        qy1 = min(qy0 + tile_bh, h_lat)
        th = qy1 - qy0
        qy_vec = torch.arange(qy0, qy1, device=device)

        gy_lo = int(torch.where(wy0_all[qy_vec] > eps_w, iy0_all[qy_vec], iy1_all[qy_vec]).min().item())
        gy_hi = int(torch.where(wy1_all[qy_vec] > eps_w, iy1_all[qy_vec], iy0_all[qy_vec]).max().item())
        ky0 = int(ys_starts[gy_lo].item())
        ky1 = min(h_lat, int(ys_starts[gy_hi].item()) + tile_h)
        ky_vec = torch.arange(ky0, ky1, device=device)

        sy0_v, sy1_v = ys_starts[iy0_all[qy_vec]], ys_starts[iy1_all[qy_vec]]
        in_y0 = (ky_vec[None, :] >= sy0_v[:, None]) & (ky_vec[None, :] < sy0_v[:, None] + tile_h)
        in_y1 = (ky_vec[None, :] >= sy1_v[:, None]) & (ky_vec[None, :] < sy1_v[:, None] + tile_h)
        wy_blk = torch.where(in_y0, wy0_all[qy_vec, None], 0.0) + torch.where(
            in_y1 & (iy1_all[qy_vec] != iy0_all[qy_vec])[:, None], wy1_all[qy_vec, None], 0.0
        )  # [th, kh]

        for tx in range(n_tiles_x):
            qx0 = tx * tile_bw
            qx1 = min(qx0 + tile_bw, w_lat)
            tw = qx1 - qx0
            qx_vec = torch.arange(qx0, qx1, device=device)

            gx_lo = int(torch.where(wx0_all[qx_vec] > eps_w, ix0_all[qx_vec], ix1_all[qx_vec]).min().item())
            gx_hi = int(torch.where(wx1_all[qx_vec] > eps_w, ix1_all[qx_vec], ix0_all[qx_vec]).max().item())
            kx0 = int(xs_starts[gx_lo].item())
            kx1 = min(w_lat, int(xs_starts[gx_hi].item()) + tile_w)
            kx_vec = torch.arange(kx0, kx1, device=device)

            sx0_v, sx1_v = xs_starts[ix0_all[qx_vec]], xs_starts[ix1_all[qx_vec]]
            in_x0 = (kx_vec[None, :] >= sx0_v[:, None]) & (kx_vec[None, :] < sx0_v[:, None] + tile_w)
            in_x1 = (kx_vec[None, :] >= sx1_v[:, None]) & (kx_vec[None, :] < sx1_v[:, None] + tile_w)
            wx_blk = torch.where(in_x0, wx0_all[qx_vec, None], 0.0) + torch.where(
                in_x1 & (ix1_all[qx_vec] != ix0_all[qx_vec])[:, None], wx1_all[qx_vec, None], 0.0
            )  # [tw, kw]

            kh, kw = ky1 - ky0, kx1 - kx0
            w_sp = (wy_blk[:, None, :, None] * wx_blk[None, :, None, :]).reshape(th * tw, kh * kw)
            log_w_sp = torch.where(w_sp > eps_w, torch.log(w_sp.clamp(min=eps_w)), torch.full_like(w_sp, float("-inf")))
            log_w_full = (
                log_w_sp.view(1, th * tw, 1, kh * kw)
                .expand(t_lat, th * tw, t_lat, kh * kw)
                .reshape(t_lat * th * tw, t_lat * kh * kw)
            )

            q_rot_blk = qp_rot_5d[:, :, :, qy0:qy1, qx0:qx1, :].reshape(
                batch_size, num_heads, t_lat * th * tw, head_dim
            )
            k_blk = kp_rot_5d[:, :, :, ky0:ky1, kx0:kx1, :].reshape(batch_size, num_heads, t_lat * kh * kw, head_dim)
            v_blk = vp_5d[:, :, :, ky0:ky1, kx0:kx1, :].reshape(batch_size, num_heads, t_lat * kh * kw, head_dim)

            gy_sub = qy_vec[:, None].expand(th, tw).reshape(th * tw)
            gx_sub = qx_vec[None, :].expand(th, tw).reshape(th * tw)
            g_sub, log_w_sub = _pack_4anchor_indices_and_logw(
                iy0_all[gy_sub],
                iy1_all[gy_sub],
                wy0_all[gy_sub],
                wy1_all[gy_sub],
                ix0_all[gx_sub],
                ix1_all[gx_sub],
                wx0_all[gx_sub],
                wx1_all[gx_sub],
                gw,
            )  # [th*tw, 4]
            kr_sub = kr_flat[:, :, g_sub, :, :].reshape(batch_size, num_heads, th * tw, n_reg_4, head_dim)
            vr_sub = vr_flat[:, :, g_sub, :, :].reshape(batch_size, num_heads, th * tw, n_reg_4, head_dim)
            log_w_rep = log_w_sub.unsqueeze(-1).expand(th * tw, 4, n_reg).reshape(1, 1, 1, th * tw, n_reg_4)

            q_t_sp = q_rot_blk.view(batch_size, num_heads, t_lat, th * tw, head_dim)
            scores_pr = (
                torch.einsum("bhtsd,bhskd->bhtsk", q_t_sp.float(), kr_sub.float()) * sm_scale + log_w_rep
            ).reshape(batch_size, num_heads, t_lat * th * tw, n_reg_4)
            scores_pp = (
                torch.matmul(q_rot_blk.float(), k_blk.float().transpose(-1, -2)) * sm_scale
                + log_w_full[None, None, :, :]
            )

            probs = torch.softmax(torch.cat([scores_pr, scores_pp], dim=-1), dim=-1)
            p_reg = probs[..., :n_reg_4].view(batch_size, num_heads, t_lat, th * tw, n_reg_4)
            out_reg = torch.einsum("bhtsk,bhskd->bhtsd", p_reg, vr_sub.float()).reshape(
                batch_size, num_heads, t_lat * th * tw, head_dim
            )
            out_blk = out_reg + torch.matmul(probs[..., n_reg_4:], v_blk.float())
            out_5d[:, :, :, qy0:qy1, qx0:qx1, :] = out_blk.to(qp_rot.dtype).view(
                batch_size, num_heads, t_lat, th, tw, head_dim
            )

    return out_5d.view(batch_size, num_heads, t_lat * h_lat * w_lat, head_dim)


def win3d_clamped_gridreg_fallback(
    qp_rot: torch.Tensor,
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
    """Default hardware-agnostic PyTorch fallback for 3D clamped-window attention."""
    n_p = t_lat * h_lat * w_lat
    if n_p <= _DENSE_REFERENCE_MAX_TOKENS:
        return win3d_clamped_gridreg_reference(
            qp_rot,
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
    return _win3d_clamped_gridreg_tiled_fallback(
        qp_rot,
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


def _supports_cuda_capability(device: torch.device, expected: int) -> bool:
    if (
        not HAS_TRITON
        or device.type != "cuda"
        or torch.version.hip is not None
        or not current_omni_platform.is_cuda()
        or not current_omni_platform.is_available()
    ):
        return False
    device_index = 0 if device.index is None else int(device.index)
    capability = current_omni_platform.get_device_capability(device_index)
    return capability is not None and int(capability.to_int()) == expected


def _supports_cuda_sm80(device: torch.device) -> bool:
    return _supports_cuda_capability(device, 80)


def _supports_triton_gpu(device: torch.device) -> bool:
    return (
        HAS_TRITON
        and device.type == "cuda"
        and current_omni_platform.is_available()
        and current_omni_platform.is_cuda_alike()
    )


def _supports_any_device(_device: torch.device) -> bool:
    return True


# SM80 (A100) tuned schedule: 0 register spills, 5.55 ms/L (32 heads, T=6, 48x84, Box-Shift unmasked FlashAttention).
_SM80_TRITON_CONFIG = Win3DTritonConfig(
    bt_3d=8,
    bh_3d=4,
    bw_3d=4,
    block_k_3d=64,
    num_warps_3d=4,
    num_stages_3d=2,
    bt_2d=1,
    bh_2d=8,
    bw_2d=8,
    block_k_2d=64,
    num_warps_2d=4,
    num_stages_2d=3,
)

# Conservative cross-GPU Triton fallback for non-SM80 CUDA / ROCm GPUs before arch-specific tuning.
_GENERIC_TRITON_CONFIG = Win3DTritonConfig(
    bt_3d=8,
    bh_3d=4,
    bw_3d=4,
    block_k_3d=64,
    num_warps_3d=4,
    num_stages_3d=2,
    bt_2d=1,
    bh_2d=8,
    bw_2d=8,
    block_k_2d=64,
    num_warps_2d=4,
    num_stages_2d=2,
)

PYTORCH_FALLBACK_BACKEND = Win3DAttentionBackend(
    name="pytorch_fallback",
    supports=_supports_any_device,
    forward=win3d_clamped_gridreg_fallback,
    forward_into=None,
    is_accelerated=False,
)

# Flat priority-ordered backend registry: plug in a new hardware backend (e.g. SM90/SM100/SM120
# Triton/CUTLASS, ROCm, or Ascend NPU) by inserting one Win3DAttentionBackend entry above
# triton_generic / PYTORCH_FALLBACK_BACKEND — no changes to window_register.py required.
WIN3D_ATTENTION_BACKENDS: tuple[Win3DAttentionBackend, ...] = (
    make_triton_win3d_backend("cuda_sm80_triton", _supports_cuda_sm80, _SM80_TRITON_CONFIG),
    make_triton_win3d_backend("triton_generic", _supports_triton_gpu, _GENERIC_TRITON_CONFIG),
    PYTORCH_FALLBACK_BACKEND,
)


def resolve_win3d_attention_backend(device: torch.device) -> Win3DAttentionBackend:
    """Return the highest-priority 3D window attention backend supporting ``device``."""
    for backend in WIN3D_ATTENTION_BACKENDS:
        if backend.supports(device):
            return backend
    return PYTORCH_FALLBACK_BACKEND


def has_accelerated_win3d_attention_backend(device: torch.device) -> bool:
    """Return True when ``device`` has a hardware-accelerated 3D window attention backend."""
    return resolve_win3d_attention_backend(device).is_accelerated


def win3d_clamped_gridreg_attn(
    qp_rot: torch.Tensor,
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
) -> torch.Tensor:
    """Dispatch 3D clamped-window attention across ``WIN3D_ATTENTION_BACKENDS`` with fallback."""
    device = qp_rot.device
    for backend in WIN3D_ATTENTION_BACKENDS:
        if not backend.supports(device):
            continue
        out = backend.forward(
            qp_rot,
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
        if out is not None:
            return out
    return win3d_clamped_gridreg_fallback(
        qp_rot,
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


def win3d_clamped_gridreg_attn_into(
    qp_rot: torch.Tensor,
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
    """Dispatch 3D clamped-window attention writing into a ``[B, N_p, H, D]`` output slice."""
    device = qp_rot.device
    for backend in WIN3D_ATTENTION_BACKENDS:
        if not backend.supports(device):
            continue
        if backend.forward_into is not None and backend.forward_into(
            qp_rot,
            kp_rot,
            vp,
            kr_grid,
            vr_grid,
            gy_centers,
            gx_centers,
            out_bnhd,
            t_lat,
            h_lat,
            w_lat,
            win_w,
            bilinear,
        ):
            return
        out = backend.forward(
            qp_rot,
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
        if out is not None:
            out_bnhd.copy_(out.transpose(1, 2))
            return
    out = win3d_clamped_gridreg_fallback(
        qp_rot,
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
    out_bnhd.copy_(out.transpose(1, 2))


@torch.library.custom_op("vllm_omni::minimax_h3_win3d_clamped_gridreg", mutates_args=())
def win3d_clamped_gridreg_op(
    qp_rot: torch.Tensor,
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
    """Compile-friendly custom op dispatching 3D clamped-window + Exact-RoPE 4-anchor attention."""
    return win3d_clamped_gridreg_attn(
        qp_rot,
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


@win3d_clamped_gridreg_op.register_fake
def _win3d_clamped_gridreg_fake(
    qp_rot: torch.Tensor,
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


__all__ = [
    "PYTORCH_FALLBACK_BACKEND",
    "WIN3D_ATTENTION_BACKENDS",
    "Win3DAttentionBackend",
    "Win3DAttentionFn",
    "Win3DAttentionIntoFn",
    "Win3DTritonConfig",
    "has_accelerated_win3d_attention_backend",
    "make_triton_win3d_backend",
    "resolve_win3d_attention_backend",
    "win3d_clamped_gridreg_attn",
    "win3d_clamped_gridreg_attn_into",
    "win3d_clamped_gridreg_fallback",
    "win3d_clamped_gridreg_op",
    "win3d_clamped_gridreg_reference",
]
