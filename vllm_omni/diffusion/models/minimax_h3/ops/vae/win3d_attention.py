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
        torch.Tensor,  # qp_reg: [B, H, N_p, D]
        torch.Tensor,  # kp_rot: [B, H, N_p, D]
        torch.Tensor,  # vp: [B, H, N_p, D]
        torch.Tensor,  # kr_grid: [B, H, gh, gw, n_reg, D]
        torch.Tensor,  # vr_grid: [B, H, gh, gw, n_reg, D]
        torch.Tensor,  # gy_centers: [gh]
        torch.Tensor,  # gx_centers: [gw]
        int,  # t_lat
        int,  # h_lat
        int,  # w_lat
        int,  # win_w
        bool,  # bilinear
    ],
    torch.Tensor | None,
]

Win3DAttentionIntoFn = Callable[
    [
        torch.Tensor,  # qp_rot: [B, H, N_p, D]
        torch.Tensor,  # qp_reg: [B, H, N_p, D]
        torch.Tensor,  # kp_rot: [B, H, N_p, D]
        torch.Tensor,  # vp: [B, H, N_p, D]
        torch.Tensor,  # kr_grid: [B, H, gh, gw, n_reg, D]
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


def _triton_inputs_supported(
    qp_rot: torch.Tensor,
    qp_reg: torch.Tensor,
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
        or qp_reg.stride(-1) != 1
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
        qp_rot.stride() != qp_reg.stride()
        or kp_rot.stride() != vp.stride()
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
    qp_reg: torch.Tensor,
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
    ) -> torch.Tensor | None:
        if not _triton_inputs_supported(qp_rot, qp_reg, kp_rot, vp, kr_grid, vr_grid):
            return None
        out = torch.empty_like(qp_rot)
        _launch_triton_win3d(
            qp_rot,
            qp_reg,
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
        qp_reg: torch.Tensor,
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
        if not _triton_inputs_supported(qp_rot, qp_reg, kp_rot, vp, kr_grid, vr_grid, out=out_bnhd):
            return False
        _launch_triton_win3d(
            qp_rot,
            qp_reg,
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


def _win3d_clamped_gridreg_tiled_fallback(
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
    """Memory-safe pure-PyTorch tiled fallback matching the exact clamped-window semantics.

    Operates one ``tile_bh x tile_bw`` spatial tile at a time across all ``t_lat`` frames,
    so peak memory stays O(t_lat * win_w^2) on any device (CPU, NPU, XPU, ROCm, or CUDA).
    """
    if tile_bh is None:
        tile_bh = 4 if t_lat > 1 else 8
    if tile_bw is None:
        tile_bw = 4 if t_lat > 1 else 8
    batch_size, num_heads, _, head_dim = qp_rot.shape
    gh, gw, n_reg = kr_grid.shape[2], kr_grid.shape[3], kr_grid.shape[4]
    sm_scale = 1.0 / math.sqrt(head_dim)
    half_lo = (win_w - 1) // 2
    max_y0 = max(0, h_lat - win_w)
    max_x0 = max(0, w_lat - win_w)
    device = qp_rot.device

    qp_rot_5d = qp_rot.view(batch_size, num_heads, t_lat, h_lat, w_lat, head_dim)
    qp_reg_5d = qp_reg.view(batch_size, num_heads, t_lat, h_lat, w_lat, head_dim)
    kp_rot_5d = kp_rot.view(batch_size, num_heads, t_lat, h_lat, w_lat, head_dim)
    vp_5d = vp.view(batch_size, num_heads, t_lat, h_lat, w_lat, head_dim)
    out_5d = torch.empty_like(qp_rot_5d)

    c0_y = float(gy_centers[0].item())
    c1_y = float(gy_centers[max(gh - 1, 0)].item())
    c0_x = float(gx_centers[0].item())
    c1_x = float(gx_centers[max(gw - 1, 0)].item())
    span_y = max(c1_y - c0_y, 1e-5)
    span_x = max(c1_x - c0_x, 1e-5)

    n_tiles_y = math.ceil(h_lat / tile_bh)
    n_tiles_x = math.ceil(w_lat / tile_bw)

    for ty in range(n_tiles_y):
        qy0 = ty * tile_bh
        qy1 = min(qy0 + tile_bh, h_lat)
        th = qy1 - qy0
        cy_tile = qy0 + 0.5 * (tile_bh - 1)
        uy = min(max((cy_tile - c0_y) / span_y * (gh - 1), 0.0), float(gh - 1)) if gh > 1 else 0.0

        ky0 = min(max(qy0 - half_lo, 0), max_y0)
        ky1 = min(min(max((ty + 1) * tile_bh - 1 - half_lo, 0), max_y0) + win_w, h_lat)
        ky_vec = torch.arange(ky0, ky1, device=device)
        qy_vec = torch.arange(qy0, qy1, device=device)
        y0_vec = torch.clamp(qy_vec - half_lo, 0, max_y0)
        y1_vec = torch.clamp(y0_vec + win_w, max=h_lat)

        for tx in range(n_tiles_x):
            qx0 = tx * tile_bw
            qx1 = min(qx0 + tile_bw, w_lat)
            tw = qx1 - qx0
            cx_tile = qx0 + 0.5 * (tile_bw - 1)
            ux = min(max((cx_tile - c0_x) / span_x * (gw - 1), 0.0), float(gw - 1)) if gw > 1 else 0.0

            if bilinear:
                gy0 = min(int(math.floor(uy)), max(gh - 1, 0))
                gx0 = min(int(math.floor(ux)), max(gw - 1, 0))
                gy1 = min(gy0 + 1, gh - 1)
                gx1 = min(gx0 + 1, gw - 1)
                wy = uy - gy0
                wx = ux - gx0
                kr = (
                    (1.0 - wy) * (1.0 - wx) * kr_grid[:, :, gy0, gx0].float()
                    + (1.0 - wy) * wx * kr_grid[:, :, gy0, gx1].float()
                    + wy * (1.0 - wx) * kr_grid[:, :, gy1, gx0].float()
                    + wy * wx * kr_grid[:, :, gy1, gx1].float()
                ).to(qp_reg.dtype)
                vr = (
                    (1.0 - wy) * (1.0 - wx) * vr_grid[:, :, gy0, gx0].float()
                    + (1.0 - wy) * wx * vr_grid[:, :, gy0, gx1].float()
                    + wy * (1.0 - wx) * vr_grid[:, :, gy1, gx0].float()
                    + wy * wx * vr_grid[:, :, gy1, gx1].float()
                ).to(qp_reg.dtype)
            else:
                gy = min(max(int(math.floor(uy + 0.5)), 0), gh - 1)
                gx = min(max(int(math.floor(ux + 0.5)), 0), gw - 1)
                kr = kr_grid[:, :, gy, gx]
                vr = vr_grid[:, :, gy, gx]

            kx0 = min(max(qx0 - half_lo, 0), max_x0)
            kx1 = min(min(max((tx + 1) * tile_bw - 1 - half_lo, 0), max_x0) + win_w, w_lat)
            kx_vec = torch.arange(kx0, kx1, device=device)
            qx_vec = torch.arange(qx0, qx1, device=device)
            x0_vec = torch.clamp(qx_vec - half_lo, 0, max_x0)
            x1_vec = torch.clamp(x0_vec + win_w, max=w_lat)

            # Build spatial mask [th*tw, kh*kw] and broadcast across t_lat for Q and K.
            y_ok = (ky_vec[None, :] >= y0_vec[:, None]) & (ky_vec[None, :] < y1_vec[:, None])  # [th, kh]
            x_ok = (kx_vec[None, :] >= x0_vec[:, None]) & (kx_vec[None, :] < x1_vec[:, None])  # [tw, kw]
            kh, kw = ky1 - ky0, kx1 - kx0
            sp_mask = (y_ok[:, None, :, None] & x_ok[None, :, None, :]).reshape(th * tw, kh * kw)
            full_mask = (
                sp_mask.view(1, th * tw, 1, kh * kw)
                .expand(t_lat, th * tw, t_lat, kh * kw)
                .reshape(t_lat * th * tw, t_lat * kh * kw)
            )

            q_rot_blk = qp_rot_5d[:, :, :, qy0:qy1, qx0:qx1, :].reshape(
                batch_size, num_heads, t_lat * th * tw, head_dim
            )
            q_reg_blk = qp_reg_5d[:, :, :, qy0:qy1, qx0:qx1, :].reshape(
                batch_size, num_heads, t_lat * th * tw, head_dim
            )
            k_blk = kp_rot_5d[:, :, :, ky0:ky1, kx0:kx1, :].reshape(batch_size, num_heads, t_lat * kh * kw, head_dim)
            v_blk = vp_5d[:, :, :, ky0:ky1, kx0:kx1, :].reshape(batch_size, num_heads, t_lat * kh * kw, head_dim)

            scores_pr = torch.matmul(q_reg_blk.float(), kr.float().transpose(-1, -2)) * sm_scale
            scores_pp = torch.matmul(q_rot_blk.float(), k_blk.float().transpose(-1, -2)) * sm_scale
            scores_pp = scores_pp.masked_fill(~full_mask[None, None, :, :], float("-inf"))

            probs = torch.softmax(torch.cat([scores_pr, scores_pp], dim=-1), dim=-1)
            out_blk = torch.matmul(probs[..., :n_reg], vr.float()) + torch.matmul(probs[..., n_reg:], v_blk.float())
            out_5d[:, :, :, qy0:qy1, qx0:qx1, :] = out_blk.to(qp_rot.dtype).view(
                batch_size, num_heads, t_lat, th, tw, head_dim
            )

    return out_5d.view(batch_size, num_heads, t_lat * h_lat * w_lat, head_dim)


def win3d_clamped_gridreg_fallback(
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
    """Default hardware-agnostic PyTorch fallback for 3D clamped-window attention."""
    n_p = t_lat * h_lat * w_lat
    if n_p <= _DENSE_REFERENCE_MAX_TOKENS:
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
    return _win3d_clamped_gridreg_tiled_fallback(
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


# SM80 (A100) tuned schedule: 0 register spills, 5.02 ms/L (152 TF/s, 88.9% unmasked dense Triton roofline).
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
) -> torch.Tensor:
    """Dispatch 3D clamped-window attention across ``WIN3D_ATTENTION_BACKENDS`` with fallback."""
    device = qp_rot.device
    for backend in WIN3D_ATTENTION_BACKENDS:
        if not backend.supports(device):
            continue
        out = backend.forward(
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
        if out is not None:
            return out
    return win3d_clamped_gridreg_fallback(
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


def win3d_clamped_gridreg_attn_into(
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
    """Dispatch 3D clamped-window attention writing into a ``[B, N_p, H, D]`` output slice."""
    device = qp_rot.device
    for backend in WIN3D_ATTENTION_BACKENDS:
        if not backend.supports(device):
            continue
        if backend.forward_into is not None and backend.forward_into(
            qp_rot,
            qp_reg,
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
        if out is not None:
            out_bnhd.copy_(out.transpose(1, 2))
            return
    out = win3d_clamped_gridreg_fallback(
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
    out_bnhd.copy_(out.transpose(1, 2))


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
    """Compile-friendly custom op dispatching 3D clamped-window + grid-register attention."""
    return win3d_clamped_gridreg_attn(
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
