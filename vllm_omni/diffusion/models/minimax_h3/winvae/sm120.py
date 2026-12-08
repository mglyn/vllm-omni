# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Blackwell SM120 CuTe DSL 4D-TMA + Warp-MMA backend for MiniMax-H3 WinVAE 3D attention.

This module is completely self-contained and optional: when ``nvidia-cutlass-dsl``
or ``cuda-python`` is unavailable, or on non-SM120 hardware, it exposes
``HAS_SM120_CUTE_DSL = False`` and ``supports_cuda_sm120_cute()`` returns
``False`` without affecting any other backend in ``WIN3D_ATTENTION_BACKENDS``.

Architecture summary (Blackwell GeForce/Workstation ``sm_120a``, ``head_dim=64``, ``win_w=16``):
- Exact-Union Strip-TMA schedule (``bh=4, bw=2``, ``19x17 = 323`` union keys vs
  ``20x20 = 400`` for ``4x4`` patches, cutting redundant union FLOPs by 16–19%):
    * Horizontal ``(1, 1, 16, 64)`` 4D TMA strips cover ``[ky0, ky1) x [kx0, kx0+16)``.
    * Vertical ``(1, 16, 1, 64)`` 4D TMA strips cover the single extra right column
      ``kx0 + 16`` when ``kw == 17`` (skipped automatically on border tiles).
    * Both K and V share ``K_SW128`` swizzled SMEM (``BN=32``, 2-stage async ring
      buffer in ``17.4 KB`` SMEM, fitting 4–5 CTAs/SM inside SM120's ``100 KB`` SMEM).
- Single-role async TMA + Warp-level ``mma.sync.m16n8k16`` (FP16/BF16 -> FP32 accum)
  with ``ldmatrix.x4`` (normal for Q/K, hardware transpose for V):
    * Eliminates a dedicated producer warp (SM120 lacks per-warp ``setmaxregister``),
      keeping ``Q`` permanently in RMEM and letting Warp 0 issue async 4D TMA in
      parallel with compute.
    * Dual scheduling: **1xM-per-warp** (``16`` rows/warp, 3 warps = 48 rows at
      ``100%`` M-efficiency for ``t_lat=6``, 4 CTAs/SM = 12 warps/SM, ``0`` spills)
      and **2xM-per-warp** (``32`` rows/warp, 2 warps = 64 rows for ``t_lat in {7, 8}``,
      4 CTAs/SM = 8 warps/SM, ``0`` spills, reusing every ``ldmatrix`` K/V load and
      spatial bitmask across both 16-row M-tiles to reach ~97% of dense FA2 roofline).
- Exact-RoPE 4-anchor smoothstep ``log2(w)`` register-sink prologue (matching
  PR #10 ``win3d_clamped_gridreg_reference`` semantics, supporting arbitrary
  anchor counts via chunked online-softmax reduction) + fused-FFMA ``scale_log2``
  softmax.
"""

from __future__ import annotations

import math
import os
from typing import Any

import torch

from vllm_omni.platforms import current_omni_platform

_D = 64
_BN = 32
_N_STRIPS = _BN // 16  # 2 strips of 16 keys = 32 keys
_STRIP_BYTES = 16 * _D * 2  # 2048 bytes per 16-key strip (FP16/BF16)
_TX_BYTES_PER_BLK = _N_STRIPS * 2 * _STRIP_BYTES  # 8192 bytes (2 K + 2 V strips)
_MAX_SCHEDULE_STRIPS = 192
_NEG = 1.0e30
_RCP_LN2 = 1.4426950408889634
_SUPPORTED_WIN_W = 16
_SUPPORTED_MAX_REGISTERS = 16


def _is_sm120_cuda_device(device: torch.device) -> bool:
    if (
        device.type != "cuda"
        or torch.version.hip is not None
        or not current_omni_platform.is_cuda()
        or not current_omni_platform.is_available()
    ):
        return False
    device_index = 0 if device.index is None else int(device.index)
    capability = current_omni_platform.get_device_capability(device_index)
    return capability is not None and int(capability.to_int()) == 120


def _try_import_cute_sm120() -> bool:
    if os.environ.get("VLLM_OMNI_DISABLE_H3_SM120_CUTE", "0") == "1":
        return False
    # Only default CUTE_DSL_ARCH to sm_120a when running on SM120 so importing this
    # module on SM80/SM90/SM100 hardware never overrides another backend's arch.
    if current_omni_platform.is_cuda() and current_omni_platform.is_available():
        cap = current_omni_platform.get_device_capability(0)
        if cap is not None and int(cap.to_int()) == 120:
            os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")
    try:
        import cuda.bindings.driver  # noqa: F401
        import cutlass  # noqa: F401
        import cutlass.cute  # noqa: F401
        import cutlass.memory  # noqa: F401
        from cutlass.cute.nvgpu import cpasync, warp, warpgroup  # noqa: F401
        from cutlass.cute.runtime import from_dlpack  # noqa: F401

        return True
    except Exception:
        return False


HAS_SM120_CUTE_DSL: bool = _try_import_cute_sm120()

if HAS_SM120_CUTE_DSL:
    import cuda.bindings.driver as _cuda_drv
    import cutlass
    import cutlass.cute as cute
    import cutlass.memory as cmem
    from cutlass.cute.nvgpu import cpasync, warp, warpgroup
    from cutlass.cute.runtime import from_dlpack

    _I64 = cutlass.Int64
    _I32 = cutlass.Int32

    @cute.jit
    def _soft_hint_ffma(
        acc_s,
        rp_dst,
        m_i,
        l_i,
        corr_out,
        mask_col0_r0,
        mask_col0_r1,
        slog2,
        bn: cutlass.Constexpr,
        dtype: cutlass.Constexpr,
    ):
        """Fast-path Softmax for interior horizontal 16-col strips (``bw <= 2``)."""
        f32 = cutlass.Float32
        nj: cutlass.Constexpr = bn // 8
        n_strips: cutlass.Constexpr = bn // 16
        if mask_col0_r0 != 0:
            for s in cutlass.range_constexpr(n_strips):
                acc_s[8 * s + 0] = f32(-_NEG)
        if mask_col0_r1 != 0:
            for s in cutlass.range_constexpr(n_strips):
                acc_s[8 * s + 2] = f32(-_NEG)
        for i in cutlass.range_constexpr(2):
            rs = cute.make_tensor(acc_s.iterator + 2 * i, cute.make_layout((2, nj), stride=(1, 4)))
            sv = rs.load()
            tmax_raw = sv.reduce(cute.ReductionOp.MAX, f32(-_NEG), 0)
            tmax_raw = cute.arch.warp_reduction_max(tmax_raw, threads_in_group=4)
            tmax_log2 = tmax_raw * slog2
            m_cur = m_i[i]
            mnew = cute.arch.fmax(m_cur, tmax_log2)
            corr = cute.math.exp2(m_cur - mnew, fastmath=True)
            corr_out[i] = corr
            m_i[i] = mnew
            neg_m = -mnew
            pv = cute.math.exp2(sv * slog2 + neg_m, fastmath=True)
            l_i[i] = l_i[i] * corr + pv.reduce(cute.ReductionOp.ADD, f32(0.0), 0)
            rp = cute.make_tensor(rp_dst.iterator + 2 * i, cute.make_layout((2, nj), stride=(1, 4)))
            rp.store(pv.to(dtype))

    @cute.jit
    def _soft_bitmask_ffma(
        acc_s,
        rp_dst,
        m_i,
        l_i,
        corr_out,
        msk0,
        msk1,
        slog2,
        bn: cutlass.Constexpr,
        dtype: cutlass.Constexpr,
    ):
        """Masked Softmax with compile-time bitmasks and all-valid fast path."""
        f32 = cutlass.Float32
        nj: cutlass.Constexpr = bn // 8
        all_ones: cutlass.Constexpr = -1 if bn == 128 else ((1 << (bn // 4)) - 1)
        for i in cutlass.range_constexpr(2):
            msk = msk0 if i == 0 else msk1
            if msk != cutlass.Int32(all_ones):
                for j in cutlass.range_constexpr(nj):
                    b0: cutlass.Constexpr = 1 << (2 * j)
                    b1: cutlass.Constexpr = 1 << (2 * j + 1)
                    e0: cutlass.Constexpr = 4 * j + 2 * i
                    if (msk & b0) == 0:
                        acc_s[e0] = f32(-_NEG)
                    if (msk & b1) == 0:
                        acc_s[e0 + 1] = f32(-_NEG)
            rs = cute.make_tensor(acc_s.iterator + 2 * i, cute.make_layout((2, nj), stride=(1, 4)))
            sv = rs.load()
            tmax_raw = sv.reduce(cute.ReductionOp.MAX, f32(-_NEG), 0)
            tmax_raw = cute.arch.warp_reduction_max(tmax_raw, threads_in_group=4)
            tmax_log2 = tmax_raw * slog2
            m_cur = m_i[i]
            mnew = cute.arch.fmax(m_cur, tmax_log2)
            corr = cute.math.exp2(m_cur - mnew, fastmath=True)
            corr_out[i] = corr
            m_i[i] = mnew
            neg_m = -mnew
            pv = cute.math.exp2(sv * slog2 + neg_m, fastmath=True)
            l_i[i] = l_i[i] * corr + pv.reduce(cute.ReductionOp.ADD, f32(0.0), 0)
            rp = cute.make_tensor(rp_dst.iterator + 2 * i, cute.make_layout((2, nj), stride=(1, 4)))
            rp.store(pv.to(dtype))

    @cute.jit
    def _rescale_acc_o(acc_o, corr_out):
        for i in cutlass.range_constexpr(2):
            c = corr_out[i]
            for jj in cutlass.range_constexpr(_D // 8):
                e = 4 * jj + 2 * i
                acc_o[e] = acc_o[e] * c
                acc_o[e + 1] = acc_o[e + 1] * c

    @cute.jit
    def _compute_anchor_weights(q_f, p_centers, g_lo, g_hi, g_size, bilinear: cutlass.Constexpr):
        """Exact per-query searchsorted + smoothstep / nearest-anchor weights."""
        f32 = cutlass.Float32
        s_q = g_lo
        idx = g_lo
        while idx <= g_hi:
            c_val = p_centers[idx]
            if q_f > c_val:
                s_q = idx + 1
            idx = idx + 1
        i1 = cutlass.min(cutlass.max(s_q, 1), cutlass.max(g_size - 1, 0))
        i0 = cutlass.max(i1 - 1, 0)
        c0 = p_centers[i0]
        c1 = p_centers[i1]
        u = f32(0.0)
        if g_size > 1:
            denom = cute.arch.fmax(c1 - c0, f32(1.0e-6))
            u = cute.arch.fmin(cute.arch.fmax((q_f - c0) / denom, f32(0.0)), f32(1.0))
        w1 = f32(0.0)
        if bilinear:
            if g_size > 1:
                w1 = u * u * (f32(3.0) - f32(2.0) * u)
        else:
            if g_size > 1 and u >= f32(0.5):
                w1 = f32(1.0)
        w0 = f32(1.0) - w1
        return i0, i1, w0, w1

    @cute.jit
    def _issue_hstrip_blk(
        tma_hk_atom,
        tma_hk_tensor,
        tma_hv_atom,
        tma_hv_tensor,
        sk_hp,
        sv_hp,
        mbar,
        s_t,
        s_y,
        kx0_cta,
        blk_idx,
        pt_base,
        stage,
        lane,
        n_strips: cutlass.Constexpr,
        tx_bytes: cutlass.Constexpr,
    ):
        """Branchless horizontal-only ``(1, 1, 16, 64)`` 4D TMA issue."""
        if lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(mbar, tx_bytes)
        base = blk_idx * n_strips
        for p in cutlass.range_constexpr(n_strips):
            kt_v = cutlass.Int32(s_t[base + p])
            py_v = cutlass.Int32(s_y[base + p])
            gk_tile = cute.local_tile(
                cute.domain_offset((pt_base + kt_v, py_v, kx0_cta, 0), tma_hk_tensor),
                (1, 1, 16, _D),
                (0, 0, 0, 0),
            )
            gv_tile = cute.local_tile(
                cute.domain_offset((pt_base + kt_v, py_v, kx0_cta, 0), tma_hv_tensor),
                (1, 1, 16, _D),
                (0, 0, 0, 0),
            )
            tks, tkg = cpasync.tma_partition(
                tma_hk_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sk_hp[(None, None, None, None, p, stage)], 0, 4),
                cute.group_modes(gk_tile, 0, 4),
            )
            tvs, tvg = cpasync.tma_partition(
                tma_hv_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(sv_hp[(None, None, None, None, p, stage)], 0, 4),
                cute.group_modes(gv_tile, 0, 4),
            )
            cute.copy(tma_hk_atom, tkg, tks, tma_bar_ptr=mbar)
            cute.copy(tma_hv_atom, tvg, tvs, tma_bar_ptr=mbar)

    @cute.jit
    def _issue_mixed_blk(
        tma_hk_atom,
        tma_hk_tensor,
        tma_hv_atom,
        tma_hv_tensor,
        tma_vk_atom,
        tma_vk_tensor,
        tma_vv_atom,
        tma_vv_tensor,
        sk_hp,
        sv_hp,
        sk_vp,
        sv_vp,
        mbar,
        s_t,
        s_y,
        kx0_cta,
        n_h_strips,
        n_valid_strips,
        blk_idx,
        pt_base,
        stage,
        lane,
        n_strips: cutlass.Constexpr,
        tx_bytes: cutlass.Constexpr,
    ):
        """Mixed horizontal ``(1, 1, 16, 64)`` + vertical ``(1, 16, 1, 64)`` 4D TMA issue."""
        if lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(mbar, tx_bytes)
        base = blk_idx * n_strips
        for p in cutlass.range_constexpr(n_strips):
            si = base + p
            if si < n_h_strips:
                kt_v = cutlass.Int32(s_t[si])
                py_v = cutlass.Int32(s_y[si])
                gk_tile = cute.local_tile(
                    cute.domain_offset((pt_base + kt_v, py_v, kx0_cta, 0), tma_hk_tensor),
                    (1, 1, 16, _D),
                    (0, 0, 0, 0),
                )
                gv_tile = cute.local_tile(
                    cute.domain_offset((pt_base + kt_v, py_v, kx0_cta, 0), tma_hv_tensor),
                    (1, 1, 16, _D),
                    (0, 0, 0, 0),
                )
                tks, tkg = cpasync.tma_partition(
                    tma_hk_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sk_hp[(None, None, None, None, p, stage)], 0, 4),
                    cute.group_modes(gk_tile, 0, 4),
                )
                tvs, tvg = cpasync.tma_partition(
                    tma_hv_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sv_hp[(None, None, None, None, p, stage)], 0, 4),
                    cute.group_modes(gv_tile, 0, 4),
                )
                cute.copy(tma_hk_atom, tkg, tks, tma_bar_ptr=mbar)
                cute.copy(tma_hv_atom, tvg, tvs, tma_bar_ptr=mbar)
            else:
                kt_v = cutlass.Int32(0)
                py_v = cutlass.Int32(0)
                px_v = cutlass.Int32(0)
                if si < n_valid_strips:
                    kt_v = cutlass.Int32(s_t[si])
                    py_v = cutlass.Int32(s_y[si])
                    px_v = kx0_cta + 16
                gk_tile = cute.local_tile(
                    cute.domain_offset((pt_base + kt_v, py_v, px_v, 0), tma_vk_tensor),
                    (1, 16, 1, _D),
                    (0, 0, 0, 0),
                )
                gv_tile = cute.local_tile(
                    cute.domain_offset((pt_base + kt_v, py_v, px_v, 0), tma_vv_tensor),
                    (1, 16, 1, _D),
                    (0, 0, 0, 0),
                )
                tks, tkg = cpasync.tma_partition(
                    tma_vk_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sk_vp[(None, None, None, None, p, stage)], 0, 4),
                    cute.group_modes(gk_tile, 0, 4),
                )
                tvs, tvg = cpasync.tma_partition(
                    tma_vv_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sv_vp[(None, None, None, None, p, stage)], 0, 4),
                    cute.group_modes(gv_tile, 0, 4),
                )
                cute.copy(tma_vk_atom, tkg, tks, tma_bar_ptr=mbar)
                cute.copy(tma_vv_atom, tvg, tvs, tma_bar_ptr=mbar)

    class _Win3DCuteSm120Kernel:
        """Blackwell SM120 Strip-TMA + Warp-MMA kernel supporting both 1xM (16 rows/warp)
        and 2xM (32 rows/warp) compile-time specializations.
        """

        def __init__(
            self,
            dtype: Any,
            bh: int,
            bw: int,
            n_warps: int,
            m_mult: int,
            win_w: int,
            n_reg: int,
            bilinear: bool,
            min_blocks: int,
        ):
            assert bw <= 2
            assert m_mult in (1, 2)
            self.dtype = dtype
            self.f32 = cutlass.Float32
            self.bh = bh
            self.bw = bw
            self.n_warps = n_warps
            self.m_mult = m_mult
            self.bm = n_warps * 16 * m_mult
            self.bt = self.bm // (bh * bw)
            self.bn = _BN
            self.n_strips = _N_STRIPS
            self.stages = 2
            self.win_w = win_w
            self.n_reg = n_reg
            self.bilinear = bilinear
            self.min_blocks = min_blocks
            self.scale_log2 = _RCP_LN2 / math.sqrt(_D)

        @cute.jit
        def __call__(
            self,
            gk_4d: cute.Tensor,
            gv_4d: cute.Tensor,
            pq_rot,
            pk_reg,
            pv_reg,
            pgy,
            pgx,
            pout,
            stride_qb,
            stride_qh,
            stride_qn,
            stride_gb,
            stride_gh,
            stride_ggy,
            stride_ggx,
            stride_gr,
            stride_ob,
            stride_oh,
            stride_on,
            t_lat,
            h_lat,
            w_lat,
            gh,
            gw,
            num_heads,
            batch_heads,
            grid_x,
            stream,
        ):
            dt = self.dtype
            f32 = self.f32
            bn = self.bn
            stages = self.stages
            n_strips = self.n_strips

            mma_op = warp.MmaF16BF16Op(dt, f32, (16, 8, 16))
            tiled_mma = cute.make_tiled_mma(mma_op, atom_layout_mnk=(1, 1, 1))

            sw_atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, dt)
            l_sk = cute.tile_to_shape(sw_atom, (bn, _D, stages), order=(0, 1, 2))
            l_sv_t = cute.composition(l_sk, cute.make_layout((_D, bn, stages), stride=(bn, 1, bn * _D)))
            l_sq_stage = cute.tile_to_shape(sw_atom, (self.bm, _D), order=(0, 1))

            sw = l_sk.inner
            l_hstrip_4d = cute.make_composed_layout(sw, 0, cute.make_layout((1, 1, 16, _D), stride=(1024, 1024, 64, 1)))
            l_vstrip_4d = cute.make_composed_layout(sw, 0, cute.make_layout((1, 16, 1, _D), stride=(1024, 64, 64, 1)))
            l_skv_hp = cute.make_composed_layout(
                sw, 0, cute.make_layout((1, 1, 16, _D, n_strips, stages), stride=(1024, 1024, 64, 1, 1024, bn * _D))
            )
            l_skv_vp = cute.make_composed_layout(
                sw, 0, cute.make_layout((1, 16, 1, _D, n_strips, stages), stride=(1024, 64, 64, 1, 1024, bn * _D))
            )

            tma_hk_atom, tma_hk_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), gk_4d, l_hstrip_4d, (1, 1, 16, _D)
            )
            tma_hv_atom, tma_hv_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), gv_4d, l_hstrip_4d, (1, 1, 16, _D)
            )
            tma_vk_atom, tma_vk_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), gk_4d, l_vstrip_4d, (1, 16, 1, _D)
            )
            tma_vv_atom, tma_vv_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), gv_4d, l_vstrip_4d, (1, 16, 1, _D)
            )

            ldm_n = warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4)
            ldm_t = warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4)
            copy_a = cute.make_tiled_copy_A(cute.make_copy_atom(ldm_n, dt), tiled_mma)
            copy_bk = cute.make_tiled_copy_B(cute.make_copy_atom(ldm_n, dt), tiled_mma)
            copy_bv = cute.make_tiled_copy_B(cute.make_copy_atom(ldm_t, dt), tiled_mma)

            # Metadata fits cleanly in <= 1024 B so total SMEM = 17,408 B (4-5 CTAs/SM).
            @cute.struct
            class SharedStorage:
                full_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, stages], 8]
                s_t: cute.struct.MemRange[cutlass.Int8, _MAX_SCHEDULE_STRIPS]
                s_y: cute.struct.MemRange[cutlass.Int16, _MAX_SCHEDULE_STRIPS]
                s_meta: cute.struct.MemRange[cutlass.Int32, 16]
                s_reg_ay: cute.struct.MemRange[cutlass.Int16, _BN]
                s_reg_ax: cute.struct.MemRange[cutlass.Int16, _BN]
                sk: cute.struct.Align[cute.struct.MemRange[dt, cute.cosize(l_sk)], 1024]
                sv: cute.struct.Align[cute.struct.MemRange[dt, cute.cosize(l_sk)], 1024]

            self.shared_storage = SharedStorage
            self.kernel(
                tiled_mma,
                copy_a,
                copy_bk,
                copy_bv,
                l_sk,
                l_sv_t,
                l_sq_stage,
                l_skv_hp,
                l_skv_vp,
                tma_hk_atom,
                tma_hk_tensor,
                tma_hv_atom,
                tma_hv_tensor,
                tma_vk_atom,
                tma_vk_tensor,
                tma_vv_atom,
                tma_vv_tensor,
                pq_rot,
                pk_reg,
                pv_reg,
                pgy,
                pgx,
                pout,
                stride_qb,
                stride_qh,
                stride_qn,
                stride_gb,
                stride_gh,
                stride_ggy,
                stride_ggx,
                stride_gr,
                stride_ob,
                stride_oh,
                stride_on,
                t_lat,
                h_lat,
                w_lat,
                gh,
                gw,
                num_heads,
            ).launch(
                grid=[grid_x, batch_heads, 1],
                block=[self.n_warps * 32, 1, 1],
                smem=SharedStorage.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=self.min_blocks,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma,
            copy_a,
            copy_bk,
            copy_bv,
            l_sk,
            l_sv_t,
            l_sq_stage,
            l_skv_hp,
            l_skv_vp,
            tma_hk_atom,
            tma_hk_tensor,
            tma_hv_atom,
            tma_hv_tensor,
            tma_vk_atom,
            tma_vk_tensor,
            tma_vv_atom,
            tma_vv_tensor,
            pq_rot,
            pk_reg,
            pv_reg,
            pgy,
            pgx,
            pout,
            stride_qb,
            stride_qh,
            stride_qn,
            stride_gb,
            stride_gh,
            stride_ggy,
            stride_ggx,
            stride_gr,
            stride_ob,
            stride_oh,
            stride_on,
            t_lat,
            h_lat,
            w_lat,
            gh,
            gw,
            num_heads,
        ):
            dt = self.dtype
            f32 = self.f32
            bh = self.bh
            bw = self.bw
            bhbw = bh * bw
            bt = self.bt
            n_warps = self.n_warps
            bm = self.bm
            bn = self.bn
            n_strips = self.n_strips
            stages = self.stages
            win_w = self.win_w
            half_lo = (win_w - 1) // 2
            n_reg = self.n_reg
            bilinear = self.bilinear
            slog2 = f32(self.scale_log2)
            valid_rows = bt * bhbw
            total_threads = n_warps * 32

            tidx, _, _ = cute.arch.thread_idx()
            bidx, bidy, _ = cute.arch.block_idx()
            warp_id = tidx // 32
            lane = tidx % 32
            cbase = (lane % 4) * 2

            ny = (h_lat + bh - 1) // bh
            nx = (w_lat + bw - 1) // bw
            nxy = ny * nx
            tb = bidx // nxy
            rem_xy = bidx - tb * nxy
            ty = rem_xy // nx
            tx = rem_xy - ty * nx
            hw = h_lat * w_lat
            max_y0 = cutlass.max(0, h_lat - win_w)
            max_x0 = cutlass.max(0, w_lat - win_w)

            gy_ptr = cute.make_ptr(f32, pgy, cute.AddressSpace.gmem, assumed_align=4)
            gx_ptr = cute.make_ptr(f32, pgx, cute.AddressSpace.gmem, assumed_align=4)

            smem = cmem.SmemAllocator()
            st = smem.allocate(self.shared_storage)
            full_mbars = st.full_mbar.data_ptr()
            s_t = st.s_t.get_tensor(cute.make_layout((_MAX_SCHEDULE_STRIPS,)))
            s_y = st.s_y.get_tensor(cute.make_layout((_MAX_SCHEDULE_STRIPS,)))
            s_meta = st.s_meta.get_tensor(cute.make_layout((16,)))
            s_reg_ay = st.s_reg_ay.get_tensor(cute.make_layout((_BN,)))
            s_reg_ax = st.s_reg_ax.get_tensor(cute.make_layout((_BN,)))

            sq_stage = st.sk.get_tensor(l_sq_stage.outer, swizzle=l_sq_stage.inner)
            sk_all = st.sk.get_tensor(l_sk.outer, swizzle=l_sk.inner)
            sv_all = st.sv.get_tensor(l_sk.outer, swizzle=l_sk.inner)
            sv_t_all = st.sv.get_tensor(l_sv_t.outer, swizzle=l_sv_t.inner)
            sk_hp = st.sk.get_tensor(l_skv_hp.outer, swizzle=l_skv_hp.inner)
            sv_hp = st.sv.get_tensor(l_skv_hp.outer, swizzle=l_skv_hp.inner)
            sk_vp = st.sk.get_tensor(l_skv_vp.outer, swizzle=l_skv_vp.inner)
            sv_vp = st.sv.get_tensor(l_skv_vp.outer, swizzle=l_skv_vp.inner)

            if tidx == 0:
                for s in cutlass.range_constexpr(stages):
                    cute.arch.mbarrier_init(full_mbars + s, 1)
                qy_max_in = cutlass.min((ty + 1) * bh - 1, h_lat - 1)
                qx_max_in = cutlass.min((tx + 1) * bw - 1, w_lat - 1)
                ky0 = cutlass.min(cutlass.max(ty * bh - half_lo, 0), max_y0)
                ky1 = cutlass.min(cutlass.min(cutlass.max(qy_max_in - half_lo, 0), max_y0) + win_w, h_lat)
                kx0 = cutlass.min(cutlass.max(tx * bw - half_lo, 0), max_x0)
                kx1 = cutlass.min(cutlass.min(cutlass.max(qx_max_in - half_lo, 0), max_x0) + win_w, w_lat)
                iy0 = cutlass.min(cutlass.max(qy_max_in - half_lo, 0), max_y0)
                iy1 = cutlass.min(ky0 + win_w, h_lat)
                kh = ky1 - ky0
                kw = kx1 - kx0

                cur = cutlass.Int32(0)
                for kt in range(t_lat):
                    for ky in range(iy0, iy1):
                        s_t[cur] = cutlass.Int8(kt)
                        s_y[cur] = cutlass.Int16(ky)
                        cur = cur + 1
                n_h_in_full_blks = cur // n_strips
                for kt in range(t_lat):
                    for ky in range(ky0, iy0):
                        s_t[cur] = cutlass.Int8(kt)
                        s_y[cur] = cutlass.Int16(ky)
                        cur = cur + 1
                    for ky in range(iy1, ky1):
                        s_t[cur] = cutlass.Int8(kt)
                        s_y[cur] = cutlass.Int16(ky)
                        cur = cur + 1
                n_h_strips = cur
                n_h_all_full_blks = cur // n_strips
                if kw > 16:
                    for kt in range(t_lat):
                        s_t[cur] = cutlass.Int8(kt)
                        s_y[cur] = cutlass.Int16(ky0)
                        cur = cur + 1
                        if kh > 16:
                            s_t[cur] = cutlass.Int8(kt)
                            s_y[cur] = cutlass.Int16(ky0 + 16)
                            cur = cur + 1
                n_valid_strips = cur
                n_tot_blks = (cur + n_strips - 1) // n_strips

                s_meta[0] = n_h_in_full_blks
                s_meta[1] = n_tot_blks
                s_meta[2] = kw
                s_meta[3] = kx0
                s_meta[8] = ky1
                s_meta[9] = n_h_all_full_blks
                s_meta[10] = n_h_strips
                s_meta[11] = n_valid_strips

                y_min_f = f32(ty * bh)
                y_max_f = f32(qy_max_in)
                x_min_f = f32(tx * bw)
                x_max_f = f32(qx_max_in)
                sy_lo = cutlass.Int32(0)
                sy_hi = cutlass.Int32(0)
                for idx in range(gh):
                    cv = gy_ptr[idx]
                    if y_min_f > cv:
                        sy_lo = sy_lo + 1
                    if y_max_f > cv:
                        sy_hi = sy_hi + 1
                gy_lo = cutlass.min(cutlass.max(sy_lo - 1, 0), cutlass.max(gh - 1, 0))
                gy_hi = cutlass.min(sy_hi, cutlass.max(gh - 1, 0))

                sx_lo = cutlass.Int32(0)
                sx_hi = cutlass.Int32(0)
                for idx in range(gw):
                    cv = gx_ptr[idx]
                    if x_min_f > cv:
                        sx_lo = sx_lo + 1
                    if x_max_f > cv:
                        sx_hi = sx_hi + 1
                gx_lo = cutlass.min(cutlass.max(sx_lo - 1, 0), cutlass.max(gw - 1, 0))
                gx_hi = cutlass.min(sx_hi, cutlass.max(gw - 1, 0))

                s_meta[4] = gy_lo
                s_meta[5] = gy_hi
                s_meta[6] = gx_lo
                s_meta[7] = gx_hi
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()

            b_idx = bidy // num_heads
            h_idx = bidy - b_idx * num_heads
            q_base_i64 = pq_rot + (
                cutlass.Int64(b_idx) * cutlass.Int64(stride_qb) + cutlass.Int64(h_idx) * cutlass.Int64(stride_qh)
            ) * cutlass.Int64(2)
            k_reg_i64 = pk_reg + (
                cutlass.Int64(b_idx) * cutlass.Int64(stride_gb) + cutlass.Int64(h_idx) * cutlass.Int64(stride_gh)
            ) * cutlass.Int64(2)
            v_reg_i64 = pv_reg + (
                cutlass.Int64(b_idx) * cutlass.Int64(stride_gb) + cutlass.Int64(h_idx) * cutlass.Int64(stride_gh)
            ) * cutlass.Int64(2)

            l8 = cute.make_layout((1, 8))
            r_tmp = cute.make_rmem_tensor(l8, dt)
            r_zero = cute.make_rmem_tensor(l8, dt)
            r_zero.fill(dt(0.0))

            # Load Q into sq_stage (aliasing sk) -> permanently into RMEM
            sq_flat = cute.zipped_divide(sq_stage, (1, 8))
            q_chunks = bm * 8
            idx = tidx
            while idx < q_chunks:
                r = idx // 8
                c = idx - r * 8
                qt = tb * bt + (r // bhbw)
                sp = r - (r // bhbw) * bhbw
                qy = ty * bh + (sp // bw)
                qx = tx * bw + (sp - (sp // bw) * bw)
                dst = sq_flat[(None, None), (r, c)]
                if r < valid_rows and qt < t_lat and qy < h_lat and qx < w_lat:
                    qi = qt * hw + qy * w_lat + qx
                    src_ptr = cute.make_ptr(
                        dt,
                        q_base_i64
                        + (cutlass.Int64(qi) * cutlass.Int64(stride_qn) + cutlass.Int64(c * 8)) * cutlass.Int64(2),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    cute.autovec_copy(cute.make_tensor(src_ptr, l8), r_tmp)
                    cute.autovec_copy(r_tmp, cute.make_tensor(dst.iterator, l8))
                else:
                    cute.autovec_copy(r_zero, cute.make_tensor(dst.iterator, l8))
                idx = idx + total_threads

            cute.arch.sync_threads()

            thr_mma = tiled_mma.get_slice(lane)
            tc_a = copy_a.get_slice(lane)
            tc_bk = copy_bk.get_slice(lane)
            tc_bv = copy_bv.get_slice(lane)

            tCsK_all = tc_bk.partition_S(sk_all)
            tCsV_all = tc_bv.partition_S(sv_t_all)
            tCsK_reg = tc_bk.partition_S(sv_all)
            tSrK = thr_mma.make_fragment_B(thr_mma.partition_shape_B((bn, 16)))
            tSrV = thr_mma.make_fragment_B(thr_mma.partition_shape_B((_D, 16)))
            tCrK = tc_bk.retile(tSrK)
            tCrV = tc_bv.retile(tSrV)

            gy_lo = s_meta[4]
            gy_hi = s_meta[5]
            gx_lo = s_meta[6]
            gx_hi = s_meta[7]
            ny_a = gy_hi - gy_lo + 1
            nx_a = gx_hi - gx_lo + 1
            n_reg_tot = ny_a * nx_a * n_reg

            sk_reg_flat = cute.zipped_divide(sv_all[(None, None, 0)], (1, 8))
            sv_reg_flat = cute.zipped_divide(sv_all[(None, None, 1)], (1, 8))
            reg_chunks = bn * 8

            if cutlass.const_expr(self.m_mult == 1):
                # ===================== 1xM-PER-WARP (16 rows/warp) =====================
                tSrQ = thr_mma.make_fragment_A(thr_mma.partition_shape_A((16, _D)))
                tSrO = thr_mma.make_fragment_C(thr_mma.partition_shape_C((16, _D)))
                tSrO.fill(f32(0.0))
                tSrS = thr_mma.make_fragment_C(thr_mma.partition_shape_C((16, bn)))
                tSrP = thr_mma.make_fragment_A(thr_mma.partition_shape_A((16, bn)))
                m_i = cute.make_rmem_tensor(cute.make_layout((2,)), f32)
                l_i = cute.make_rmem_tensor(cute.make_layout((2,)), f32)
                corr_v = cute.make_rmem_tensor(cute.make_layout((2,)), f32)
                m_i[0] = f32(-_NEG)
                m_i[1] = f32(-_NEG)
                l_i[0] = f32(0.0)
                l_i[1] = f32(0.0)

                cute.copy(
                    copy_a, tc_a.partition_S(cute.local_tile(sq_stage, (16, _D), (warp_id, 0))), tc_a.retile(tSrQ)
                )

                r0 = warp_id * 16 + (lane // 4)
                r1 = r0 + 8
                warp_live = (warp_id * 16 < valid_rows) and ((tb * bt + (warp_id * 16) // bhbw) < t_lat)
                sp0 = r0 - (r0 // bhbw) * bhbw
                sp1 = r1 - (r1 // bhbw) * bhbw
                qy0 = ty * bh + (sp0 // bw)
                qx0 = tx * bw + (sp0 - (sp0 // bw) * bw)
                qy1 = ty * bh + (sp1 // bw)
                qx1 = tx * bw + (sp1 - (sp1 // bw) * bw)

                iy0_0, iy1_0, wy0_0, wy1_0 = _compute_anchor_weights(f32(qy0), gy_ptr, gy_lo, gy_hi, gh, bilinear)
                ix0_0, ix1_0, wx0_0, wx1_0 = _compute_anchor_weights(f32(qx0), gx_ptr, gx_lo, gx_hi, gw, bilinear)
                iy0_1, iy1_1, wy0_1, wy1_1 = _compute_anchor_weights(f32(qy1), gy_ptr, gy_lo, gy_hi, gh, bilinear)
                ix0_1, ix1_1, wx0_1, wx1_1 = _compute_anchor_weights(f32(qx1), gx_ptr, gx_lo, gx_hi, gw, bilinear)

                # Chunked Exact-RoPE 4-anchor log2(w) register prologue (1 iter for n_reg_tot <= 32)
                reg_base = cutlass.Int32(0)
                while reg_base < n_reg_tot:
                    idx = tidx
                    while idx < reg_chunks:
                        r = idx // 8
                        c = idx - r * 8
                        rg = reg_base + r
                        dk = sk_reg_flat[(None, None), (r, c)]
                        dv = sv_reg_flat[(None, None), (r, c)]
                        if rg < n_reg_tot:
                            a_i = rg // n_reg
                            rr = rg - a_i * n_reg
                            ay = gy_lo + (a_i // nx_a)
                            ax = gx_lo + (a_i - (a_i // nx_a) * nx_a)
                            if c == 0:
                                s_reg_ay[r] = cutlass.Int16(ay)
                                s_reg_ax[r] = cutlass.Int16(ax)
                            off = (
                                cutlass.Int64(ay) * cutlass.Int64(stride_ggy)
                                + cutlass.Int64(ax) * cutlass.Int64(stride_ggx)
                                + cutlass.Int64(rr) * cutlass.Int64(stride_gr)
                                + cutlass.Int64(c * 8)
                            ) * cutlass.Int64(2)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    cute.make_ptr(dt, k_reg_i64 + off, cute.AddressSpace.gmem, assumed_align=16), l8
                                ),
                                r_tmp,
                            )
                            cute.autovec_copy(r_tmp, cute.make_tensor(dk.iterator, l8))
                            cute.autovec_copy(
                                cute.make_tensor(
                                    cute.make_ptr(dt, v_reg_i64 + off, cute.AddressSpace.gmem, assumed_align=16), l8
                                ),
                                r_tmp,
                            )
                            cute.autovec_copy(r_tmp, cute.make_tensor(dv.iterator, l8))
                        else:
                            if c == 0:
                                s_reg_ay[r] = cutlass.Int16(-1)
                                s_reg_ax[r] = cutlass.Int16(-1)
                            cute.autovec_copy(r_zero, cute.make_tensor(dk.iterator, l8))
                            cute.autovec_copy(r_zero, cute.make_tensor(dv.iterator, l8))
                        idx = idx + total_threads
                    cute.arch.sync_threads()

                    tSrS.fill(f32(0.0))
                    for kk in cutlass.range_constexpr(_D // 16):
                        cute.copy(copy_bk, tCsK_reg[(None, None, kk, 0)], tCrK[(None, None, 0)])
                        cute.gemm(tiled_mma, tSrS, tSrQ[(None, None, kk)], tSrK[(None, None, 0)], tSrS)

                    for i in cutlass.range_constexpr(2):
                        iy0_i = iy0_0 if i == 0 else iy0_1
                        iy1_i = iy1_0 if i == 0 else iy1_1
                        wy0_i = wy0_0 if i == 0 else wy0_1
                        wy1_i = wy1_0 if i == 0 else wy1_1
                        ix0_i = ix0_0 if i == 0 else ix0_1
                        ix1_i = ix1_0 if i == 0 else ix1_1
                        wx0_i = wx0_0 if i == 0 else wx0_1
                        wx1_i = wx1_0 if i == 0 else wx1_1
                        for j in cutlass.range_constexpr(bn // 8):
                            for q in cutlass.range_constexpr(2):
                                col = 8 * j + cbase + q
                                e = 4 * j + 2 * i + q
                                if reg_base + col < n_reg_tot:
                                    ay = cutlass.Int32(s_reg_ay[col])
                                    ax = cutlass.Int32(s_reg_ax[col])
                                    wy = f32(0.0)
                                    if ay == iy0_i:
                                        wy = wy + wy0_i
                                    if ay == iy1_i and iy1_i != iy0_i:
                                        wy = wy + wy1_i
                                    wx = f32(0.0)
                                    if ax == ix0_i:
                                        wx = wx + wx0_i
                                    if ax == ix1_i and ix1_i != ix0_i:
                                        wx = wx + wx1_i
                                    wa = wy * wx
                                    if wa > f32(1.0e-12):
                                        tSrS[e] = tSrS[e] * slog2 + cute.math.log2(wa, fastmath=True)
                                    else:
                                        tSrS[e] = f32(-_NEG)
                                else:
                                    tSrS[e] = f32(-_NEG)
                        rs = cute.make_tensor(tSrS.iterator + 2 * i, cute.make_layout((2, bn // 8), stride=(1, 4)))
                        sv_l = rs.load()
                        tmax = cute.arch.warp_reduction_max(
                            sv_l.reduce(cute.ReductionOp.MAX, f32(-_NEG), 0), threads_in_group=4
                        )
                        m_cur = m_i[i]
                        mnew = cute.arch.fmax(m_cur, tmax)
                        corr = f32(0.0)
                        if mnew > f32(-1.0e29):
                            corr = cute.math.exp2(m_cur - mnew, fastmath=True)
                        corr_v[i] = corr
                        m_i[i] = mnew
                        pv = cute.math.exp2(sv_l - mnew, fastmath=True)
                        l_i[i] = l_i[i] * corr + pv.reduce(cute.ReductionOp.ADD, f32(0.0), 0)
                        cute.make_tensor(tSrP.iterator + 2 * i, cute.make_layout((2, bn // 8), stride=(1, 4))).store(
                            pv.to(dt)
                        )

                    if reg_base > 0:
                        _rescale_acc_o(tSrO, corr_v)
                    for kk in cutlass.range_constexpr(bn // 16):
                        cute.copy(copy_bv, tCsV_all[(None, None, kk, 1)], tCrV[(None, None, 0)])
                        cute.gemm(tiled_mma, tSrO, tSrP[(None, None, kk)], tSrV[(None, None, 0)], tSrO)
                    cute.arch.sync_threads()
                    reg_base = reg_base + bn

                # --- Async Strip-TMA Main Loop (1xM) ---
                n_h_in_full = s_meta[0]
                n_tot_blks = s_meta[1]
                kx0_cta = s_meta[3]
                ky1_cta = s_meta[8]
                n_h_all_full = s_meta[9]
                n_h_strips = s_meta[10]
                n_valid_strips = s_meta[11]
                pt_base = bidy * t_lat

                y0_0 = cutlass.min(cutlass.max(qy0 - half_lo, 0), max_y0)
                x0_0 = cutlass.min(cutlass.max(qx0 - half_lo, 0), max_x0)
                y1_0 = cutlass.min(y0_0 + win_w, h_lat)
                x1_0 = cutlass.min(x0_0 + win_w, w_lat)
                y0_1 = cutlass.min(cutlass.max(qy1 - half_lo, 0), max_y0)
                x0_1 = cutlass.min(cutlass.max(qx1 - half_lo, 0), max_x0)
                y1_1 = cutlass.min(y0_1 + win_w, h_lat)
                x1_1 = cutlass.min(x0_1 + win_w, w_lat)

                mask_col0_r0 = cutlass.Int32(1) if (cbase == 0 and x0_0 > kx0_cta) else cutlass.Int32(0)
                mask_col0_r1 = cutlass.Int32(1) if (cbase == 0 and x0_1 > kx0_cta) else cutlass.Int32(0)
                hx_m0 = cutlass.Int32(14) if mask_col0_r0 != 0 else cutlass.Int32(15)
                hx_m1 = cutlass.Int32(14) if mask_col0_r1 != 0 else cutlass.Int32(15)
                vx0 = (kx0_cta + 16) >= x0_0 and (kx0_cta + 16) < x1_0
                vx1 = (kx0_cta + 16) >= x0_1 and (kx0_cta + 16) < x1_1

                if warp_id == 0 and n_tot_blks > 0:
                    if n_h_all_full > 0:
                        _issue_hstrip_blk(
                            tma_hk_atom,
                            tma_hk_tensor,
                            tma_hv_atom,
                            tma_hv_tensor,
                            sk_hp,
                            sv_hp,
                            full_mbars + 0,
                            s_t,
                            s_y,
                            kx0_cta,
                            cutlass.Int32(0),
                            pt_base,
                            cutlass.Int32(0),
                            lane,
                            n_strips,
                            _TX_BYTES_PER_BLK,
                        )
                    else:
                        _issue_mixed_blk(
                            tma_hk_atom,
                            tma_hk_tensor,
                            tma_hv_atom,
                            tma_hv_tensor,
                            tma_vk_atom,
                            tma_vk_tensor,
                            tma_vv_atom,
                            tma_vv_tensor,
                            sk_hp,
                            sv_hp,
                            sk_vp,
                            sv_vp,
                            full_mbars + 0,
                            s_t,
                            s_y,
                            kx0_cta,
                            n_h_strips,
                            n_valid_strips,
                            cutlass.Int32(0),
                            pt_base,
                            cutlass.Int32(0),
                            lane,
                            n_strips,
                            _TX_BYTES_PER_BLK,
                        )

                cur_stage = cutlass.Int32(0)
                fp_phase = cutlass.Int32(0)
                iss_blk = cutlass.Int32(1)
                iss_stage = cutlass.Int32(1)

                for _ in range(n_h_in_full):
                    if warp_id == 0 and iss_blk < n_tot_blks:
                        if iss_blk < n_h_all_full:
                            _issue_hstrip_blk(
                                tma_hk_atom,
                                tma_hk_tensor,
                                tma_hv_atom,
                                tma_hv_tensor,
                                sk_hp,
                                sv_hp,
                                full_mbars + iss_stage,
                                s_t,
                                s_y,
                                kx0_cta,
                                iss_blk,
                                pt_base,
                                iss_stage,
                                lane,
                                n_strips,
                                _TX_BYTES_PER_BLK,
                            )
                        else:
                            _issue_mixed_blk(
                                tma_hk_atom,
                                tma_hk_tensor,
                                tma_hv_atom,
                                tma_hv_tensor,
                                tma_vk_atom,
                                tma_vk_tensor,
                                tma_vv_atom,
                                tma_vv_tensor,
                                sk_hp,
                                sv_hp,
                                sk_vp,
                                sv_vp,
                                full_mbars + iss_stage,
                                s_t,
                                s_y,
                                kx0_cta,
                                n_h_strips,
                                n_valid_strips,
                                iss_blk,
                                pt_base,
                                iss_stage,
                                lane,
                                n_strips,
                                _TX_BYTES_PER_BLK,
                            )
                    iss_blk = iss_blk + 1
                    iss_stage = iss_stage ^ 1

                    cute.arch.mbarrier_wait(full_mbars + cur_stage, fp_phase)
                    if warp_live:
                        tSrS.fill(f32(0.0))
                        for kk in cutlass.range_constexpr(_D // 16):
                            cute.copy(copy_bk, tCsK_all[(None, None, kk, cur_stage)], tCrK[(None, None, 0)])
                            cute.gemm(tiled_mma, tSrS, tSrQ[(None, None, kk)], tSrK[(None, None, 0)], tSrS)
                        _soft_hint_ffma(tSrS, tSrP, m_i, l_i, corr_v, mask_col0_r0, mask_col0_r1, slog2, bn, dt)
                        _rescale_acc_o(tSrO, corr_v)
                        for kk in cutlass.range_constexpr(bn // 16):
                            cute.copy(copy_bv, tCsV_all[(None, None, kk, cur_stage)], tCrV[(None, None, 0)])
                            cute.gemm(tiled_mma, tSrO, tSrP[(None, None, kk)], tSrV[(None, None, 0)], tSrO)
                    cute.arch.sync_threads()
                    cur_stage = cur_stage ^ 1
                    if cur_stage == 0:
                        fp_phase = fp_phase ^ 1

                for blk in range(n_h_in_full, n_tot_blks):
                    if warp_id == 0 and iss_blk < n_tot_blks:
                        _issue_mixed_blk(
                            tma_hk_atom,
                            tma_hk_tensor,
                            tma_hv_atom,
                            tma_hv_tensor,
                            tma_vk_atom,
                            tma_vk_tensor,
                            tma_vv_atom,
                            tma_vv_tensor,
                            sk_hp,
                            sv_hp,
                            sk_vp,
                            sv_vp,
                            full_mbars + iss_stage,
                            s_t,
                            s_y,
                            kx0_cta,
                            n_h_strips,
                            n_valid_strips,
                            iss_blk,
                            pt_base,
                            iss_stage,
                            lane,
                            n_strips,
                            _TX_BYTES_PER_BLK,
                        )
                    iss_blk = iss_blk + 1
                    iss_stage = iss_stage ^ 1

                    base_s = blk * n_strips
                    msk0 = cutlass.Int32(0)
                    msk1 = cutlass.Int32(0)
                    for p in cutlass.range_constexpr(n_strips):
                        si = base_s + p
                        sh: cutlass.Constexpr = 4 * p
                        if si < n_h_strips:
                            sy_p = cutlass.Int32(s_y[si])
                            if sy_p >= y0_0 and sy_p < y1_0:
                                msk0 = msk0 | (hx_m0 << cutlass.Int32(sh))
                            if sy_p >= y0_1 and sy_p < y1_1:
                                msk1 = msk1 | (hx_m1 << cutlass.Int32(sh))
                        elif si < n_valid_strips:
                            sy_p = cutlass.Int32(s_y[si])
                            for jl in cutlass.range_constexpr(2):
                                for q in cutlass.range_constexpr(2):
                                    ky_c = sy_p + jl * 8 + cbase + q
                                    bi: cutlass.Constexpr = 1 << (sh + 2 * jl + q)
                                    if vx0 and ky_c >= y0_0 and ky_c < y1_0 and ky_c < ky1_cta:
                                        msk0 = msk0 | cutlass.Int32(bi)
                                    if vx1 and ky_c >= y0_1 and ky_c < y1_1 and ky_c < ky1_cta:
                                        msk1 = msk1 | cutlass.Int32(bi)

                    cute.arch.mbarrier_wait(full_mbars + cur_stage, fp_phase)
                    if warp_live:
                        tSrS.fill(f32(0.0))
                        for kk in cutlass.range_constexpr(_D // 16):
                            cute.copy(copy_bk, tCsK_all[(None, None, kk, cur_stage)], tCrK[(None, None, 0)])
                            cute.gemm(tiled_mma, tSrS, tSrQ[(None, None, kk)], tSrK[(None, None, 0)], tSrS)
                        _soft_bitmask_ffma(tSrS, tSrP, m_i, l_i, corr_v, msk0, msk1, slog2, bn, dt)
                        _rescale_acc_o(tSrO, corr_v)
                        for kk in cutlass.range_constexpr(bn // 16):
                            cute.copy(copy_bv, tCsV_all[(None, None, kk, cur_stage)], tCrV[(None, None, 0)])
                            cute.gemm(tiled_mma, tSrO, tSrP[(None, None, kk)], tSrV[(None, None, 0)], tSrO)
                    cute.arch.sync_threads()
                    cur_stage = cur_stage ^ 1
                    if cur_stage == 0:
                        fp_phase = fp_phase ^ 1

                # Epilogue (1xM)
                l2 = cute.make_layout((1, 2))
                sq_ep_flat = cute.zipped_divide(sq_stage, (1, 2))
                r_pair = cute.make_rmem_tensor(l2, dt)
                for i in cutlass.range_constexpr(2):
                    l_i[i] = cute.arch.warp_reduction_sum(l_i[i], threads_in_group=4)
                if warp_live:
                    for i in cutlass.range_constexpr(2):
                        inv = cute.arch.rcp_approx(cute.arch.fmax(l_i[i], f32(1.0e-30)))
                        rr = warp_id * 16 + (lane // 4) + 8 * i
                        for jj in cutlass.range_constexpr(_D // 8):
                            e = 4 * jj + 2 * i
                            c2 = 4 * jj + (lane % 4)
                            r_pair[0, 0] = (tSrO[e] * inv).to(dt)
                            r_pair[0, 1] = (tSrO[e + 1] * inv).to(dt)
                            cute.autovec_copy(r_pair, cute.make_tensor(sq_ep_flat[(None, None), (rr, c2)].iterator, l2))
            else:
                # ===================== 2xM-PER-WARP (32 rows/warp) =====================
                tSrQ0 = thr_mma.make_fragment_A(thr_mma.partition_shape_A((16, _D)))
                tSrQ1 = thr_mma.make_fragment_A(thr_mma.partition_shape_A((16, _D)))
                tSrO0 = thr_mma.make_fragment_C(thr_mma.partition_shape_C((16, _D)))
                tSrO1 = thr_mma.make_fragment_C(thr_mma.partition_shape_C((16, _D)))
                tSrO0.fill(f32(0.0))
                tSrO1.fill(f32(0.0))
                tSrS0 = thr_mma.make_fragment_C(thr_mma.partition_shape_C((16, bn)))
                tSrS1 = thr_mma.make_fragment_C(thr_mma.partition_shape_C((16, bn)))
                tSrP0 = thr_mma.make_fragment_A(thr_mma.partition_shape_A((16, bn)))
                tSrP1 = thr_mma.make_fragment_A(thr_mma.partition_shape_A((16, bn)))
                m_i0 = cute.make_rmem_tensor(cute.make_layout((2,)), f32)
                l_i0 = cute.make_rmem_tensor(cute.make_layout((2,)), f32)
                corr0 = cute.make_rmem_tensor(cute.make_layout((2,)), f32)
                m_i1 = cute.make_rmem_tensor(cute.make_layout((2,)), f32)
                l_i1 = cute.make_rmem_tensor(cute.make_layout((2,)), f32)
                corr1 = cute.make_rmem_tensor(cute.make_layout((2,)), f32)
                m_i0[0] = f32(-_NEG)
                m_i0[1] = f32(-_NEG)
                l_i0[0] = f32(0.0)
                l_i0[1] = f32(0.0)
                m_i1[0] = f32(-_NEG)
                m_i1[1] = f32(-_NEG)
                l_i1[0] = f32(0.0)
                l_i1[1] = f32(0.0)

                cute.copy(
                    copy_a,
                    tc_a.partition_S(cute.local_tile(sq_stage, (16, _D), (warp_id * 2 + 0, 0))),
                    tc_a.retile(tSrQ0),
                )
                cute.copy(
                    copy_a,
                    tc_a.partition_S(cute.local_tile(sq_stage, (16, _D), (warp_id * 2 + 1, 0))),
                    tc_a.retile(tSrQ1),
                )

                # Since 16 % bhbw == 0, M-tile 0 and M-tile 1 share identical spatial (qy, qx),
                # anchor weights, and spatial bitmasks!
                r0 = warp_id * 32 + (lane // 4)
                r1 = r0 + 8
                sp0 = r0 - (r0 // bhbw) * bhbw
                sp1 = r1 - (r1 // bhbw) * bhbw
                qy0 = ty * bh + (sp0 // bw)
                qx0 = tx * bw + (sp0 - (sp0 // bw) * bw)
                qy1 = ty * bh + (sp1 // bw)
                qx1 = tx * bw + (sp1 - (sp1 // bw) * bw)

                iy0_0, iy1_0, wy0_0, wy1_0 = _compute_anchor_weights(f32(qy0), gy_ptr, gy_lo, gy_hi, gh, bilinear)
                ix0_0, ix1_0, wx0_0, wx1_0 = _compute_anchor_weights(f32(qx0), gx_ptr, gx_lo, gx_hi, gw, bilinear)
                iy0_1, iy1_1, wy0_1, wy1_1 = _compute_anchor_weights(f32(qy1), gy_ptr, gy_lo, gy_hi, gh, bilinear)
                ix0_1, ix1_1, wx0_1, wx1_1 = _compute_anchor_weights(f32(qx1), gx_ptr, gx_lo, gx_hi, gw, bilinear)

                reg_base = cutlass.Int32(0)
                while reg_base < n_reg_tot:
                    idx = tidx
                    while idx < reg_chunks:
                        r = idx // 8
                        c = idx - r * 8
                        rg = reg_base + r
                        dk = sk_reg_flat[(None, None), (r, c)]
                        dv = sv_reg_flat[(None, None), (r, c)]
                        if rg < n_reg_tot:
                            a_i = rg // n_reg
                            rr = rg - a_i * n_reg
                            ay = gy_lo + (a_i // nx_a)
                            ax = gx_lo + (a_i - (a_i // nx_a) * nx_a)
                            if c == 0:
                                s_reg_ay[r] = cutlass.Int16(ay)
                                s_reg_ax[r] = cutlass.Int16(ax)
                            off = (
                                cutlass.Int64(ay) * cutlass.Int64(stride_ggy)
                                + cutlass.Int64(ax) * cutlass.Int64(stride_ggx)
                                + cutlass.Int64(rr) * cutlass.Int64(stride_gr)
                                + cutlass.Int64(c * 8)
                            ) * cutlass.Int64(2)
                            cute.autovec_copy(
                                cute.make_tensor(
                                    cute.make_ptr(dt, k_reg_i64 + off, cute.AddressSpace.gmem, assumed_align=16), l8
                                ),
                                r_tmp,
                            )
                            cute.autovec_copy(r_tmp, cute.make_tensor(dk.iterator, l8))
                            cute.autovec_copy(
                                cute.make_tensor(
                                    cute.make_ptr(dt, v_reg_i64 + off, cute.AddressSpace.gmem, assumed_align=16), l8
                                ),
                                r_tmp,
                            )
                            cute.autovec_copy(r_tmp, cute.make_tensor(dv.iterator, l8))
                        else:
                            if c == 0:
                                s_reg_ay[r] = cutlass.Int16(-1)
                                s_reg_ax[r] = cutlass.Int16(-1)
                            cute.autovec_copy(r_zero, cute.make_tensor(dk.iterator, l8))
                            cute.autovec_copy(r_zero, cute.make_tensor(dv.iterator, l8))
                        idx = idx + total_threads
                    cute.arch.sync_threads()

                    tSrS0.fill(f32(0.0))
                    tSrS1.fill(f32(0.0))
                    for kk in cutlass.range_constexpr(_D // 16):
                        cute.copy(copy_bk, tCsK_reg[(None, None, kk, 0)], tCrK[(None, None, 0)])
                        cute.gemm(tiled_mma, tSrS0, tSrQ0[(None, None, kk)], tSrK[(None, None, 0)], tSrS0)
                        cute.gemm(tiled_mma, tSrS1, tSrQ1[(None, None, kk)], tSrK[(None, None, 0)], tSrS1)

                    for i in cutlass.range_constexpr(2):
                        iy0_i = iy0_0 if i == 0 else iy0_1
                        iy1_i = iy1_0 if i == 0 else iy1_1
                        wy0_i = wy0_0 if i == 0 else wy0_1
                        wy1_i = wy1_0 if i == 0 else wy1_1
                        ix0_i = ix0_0 if i == 0 else ix0_1
                        ix1_i = ix1_0 if i == 0 else ix1_1
                        wx0_i = wx0_0 if i == 0 else wx0_1
                        wx1_i = wx1_0 if i == 0 else wx1_1
                        for j in cutlass.range_constexpr(bn // 8):
                            for q in cutlass.range_constexpr(2):
                                col = 8 * j + cbase + q
                                e = 4 * j + 2 * i + q
                                if reg_base + col < n_reg_tot:
                                    ay = cutlass.Int32(s_reg_ay[col])
                                    ax = cutlass.Int32(s_reg_ax[col])
                                    wy = f32(0.0)
                                    if ay == iy0_i:
                                        wy = wy + wy0_i
                                    if ay == iy1_i and iy1_i != iy0_i:
                                        wy = wy + wy1_i
                                    wx = f32(0.0)
                                    if ax == ix0_i:
                                        wx = wx + wx0_i
                                    if ax == ix1_i and ix1_i != ix0_i:
                                        wx = wx + wx1_i
                                    wa = wy * wx
                                    if wa > f32(1.0e-12):
                                        lw = cute.math.log2(wa, fastmath=True)
                                        tSrS0[e] = tSrS0[e] * slog2 + lw
                                        tSrS1[e] = tSrS1[e] * slog2 + lw
                                    else:
                                        tSrS0[e] = f32(-_NEG)
                                        tSrS1[e] = f32(-_NEG)
                                else:
                                    tSrS0[e] = f32(-_NEG)
                                    tSrS1[e] = f32(-_NEG)
                        rs0 = cute.make_tensor(tSrS0.iterator + 2 * i, cute.make_layout((2, bn // 8), stride=(1, 4)))
                        sv0 = rs0.load()
                        tm0 = cute.arch.warp_reduction_max(
                            sv0.reduce(cute.ReductionOp.MAX, f32(-_NEG), 0), threads_in_group=4
                        )
                        m_cur0 = m_i0[i]
                        mnew0 = cute.arch.fmax(m_cur0, tm0)
                        c0_v = f32(0.0)
                        if mnew0 > f32(-1.0e29):
                            c0_v = cute.math.exp2(m_cur0 - mnew0, fastmath=True)
                        corr0[i] = c0_v
                        m_i0[i] = mnew0
                        pv0 = cute.math.exp2(sv0 - mnew0, fastmath=True)
                        l_i0[i] = l_i0[i] * c0_v + pv0.reduce(cute.ReductionOp.ADD, f32(0.0), 0)
                        cute.make_tensor(tSrP0.iterator + 2 * i, cute.make_layout((2, bn // 8), stride=(1, 4))).store(
                            pv0.to(dt)
                        )

                        rs1 = cute.make_tensor(tSrS1.iterator + 2 * i, cute.make_layout((2, bn // 8), stride=(1, 4)))
                        sv1 = rs1.load()
                        tm1 = cute.arch.warp_reduction_max(
                            sv1.reduce(cute.ReductionOp.MAX, f32(-_NEG), 0), threads_in_group=4
                        )
                        m_cur1 = m_i1[i]
                        mnew1 = cute.arch.fmax(m_cur1, tm1)
                        c1_v = f32(0.0)
                        if mnew1 > f32(-1.0e29):
                            c1_v = cute.math.exp2(m_cur1 - mnew1, fastmath=True)
                        corr1[i] = c1_v
                        m_i1[i] = mnew1
                        pv1 = cute.math.exp2(sv1 - mnew1, fastmath=True)
                        l_i1[i] = l_i1[i] * c1_v + pv1.reduce(cute.ReductionOp.ADD, f32(0.0), 0)
                        cute.make_tensor(tSrP1.iterator + 2 * i, cute.make_layout((2, bn // 8), stride=(1, 4))).store(
                            pv1.to(dt)
                        )

                    if reg_base > 0:
                        _rescale_acc_o(tSrO0, corr0)
                        _rescale_acc_o(tSrO1, corr1)
                    for kk in cutlass.range_constexpr(bn // 16):
                        cute.copy(copy_bv, tCsV_all[(None, None, kk, 1)], tCrV[(None, None, 0)])
                        cute.gemm(tiled_mma, tSrO0, tSrP0[(None, None, kk)], tSrV[(None, None, 0)], tSrO0)
                        cute.gemm(tiled_mma, tSrO1, tSrP1[(None, None, kk)], tSrV[(None, None, 0)], tSrO1)
                    cute.arch.sync_threads()
                    reg_base = reg_base + bn

                # --- Async Strip-TMA Main Loop (2xM) ---
                n_h_in_full = s_meta[0]
                n_tot_blks = s_meta[1]
                kx0_cta = s_meta[3]
                ky1_cta = s_meta[8]
                n_h_all_full = s_meta[9]
                n_h_strips = s_meta[10]
                n_valid_strips = s_meta[11]
                pt_base = bidy * t_lat

                y0_0 = cutlass.min(cutlass.max(qy0 - half_lo, 0), max_y0)
                x0_0 = cutlass.min(cutlass.max(qx0 - half_lo, 0), max_x0)
                y1_0 = cutlass.min(y0_0 + win_w, h_lat)
                x1_0 = cutlass.min(x0_0 + win_w, w_lat)
                y0_1 = cutlass.min(cutlass.max(qy1 - half_lo, 0), max_y0)
                x0_1 = cutlass.min(cutlass.max(qx1 - half_lo, 0), max_x0)
                y1_1 = cutlass.min(y0_1 + win_w, h_lat)
                x1_1 = cutlass.min(x0_1 + win_w, w_lat)

                mask_col0_r0 = cutlass.Int32(1) if (cbase == 0 and x0_0 > kx0_cta) else cutlass.Int32(0)
                mask_col0_r1 = cutlass.Int32(1) if (cbase == 0 and x0_1 > kx0_cta) else cutlass.Int32(0)
                hx_m0 = cutlass.Int32(14) if mask_col0_r0 != 0 else cutlass.Int32(15)
                hx_m1 = cutlass.Int32(14) if mask_col0_r1 != 0 else cutlass.Int32(15)
                vx0 = (kx0_cta + 16) >= x0_0 and (kx0_cta + 16) < x1_0
                vx1 = (kx0_cta + 16) >= x0_1 and (kx0_cta + 16) < x1_1

                if warp_id == 0 and n_tot_blks > 0:
                    if n_h_all_full > 0:
                        _issue_hstrip_blk(
                            tma_hk_atom,
                            tma_hk_tensor,
                            tma_hv_atom,
                            tma_hv_tensor,
                            sk_hp,
                            sv_hp,
                            full_mbars + 0,
                            s_t,
                            s_y,
                            kx0_cta,
                            cutlass.Int32(0),
                            pt_base,
                            cutlass.Int32(0),
                            lane,
                            n_strips,
                            _TX_BYTES_PER_BLK,
                        )
                    else:
                        _issue_mixed_blk(
                            tma_hk_atom,
                            tma_hk_tensor,
                            tma_hv_atom,
                            tma_hv_tensor,
                            tma_vk_atom,
                            tma_vk_tensor,
                            tma_vv_atom,
                            tma_vv_tensor,
                            sk_hp,
                            sv_hp,
                            sk_vp,
                            sv_vp,
                            full_mbars + 0,
                            s_t,
                            s_y,
                            kx0_cta,
                            n_h_strips,
                            n_valid_strips,
                            cutlass.Int32(0),
                            pt_base,
                            cutlass.Int32(0),
                            lane,
                            n_strips,
                            _TX_BYTES_PER_BLK,
                        )

                cur_stage = cutlass.Int32(0)
                fp_phase = cutlass.Int32(0)
                iss_blk = cutlass.Int32(1)
                iss_stage = cutlass.Int32(1)

                for _ in range(n_h_in_full):
                    if warp_id == 0 and iss_blk < n_tot_blks:
                        if iss_blk < n_h_all_full:
                            _issue_hstrip_blk(
                                tma_hk_atom,
                                tma_hk_tensor,
                                tma_hv_atom,
                                tma_hv_tensor,
                                sk_hp,
                                sv_hp,
                                full_mbars + iss_stage,
                                s_t,
                                s_y,
                                kx0_cta,
                                iss_blk,
                                pt_base,
                                iss_stage,
                                lane,
                                n_strips,
                                _TX_BYTES_PER_BLK,
                            )
                        else:
                            _issue_mixed_blk(
                                tma_hk_atom,
                                tma_hk_tensor,
                                tma_hv_atom,
                                tma_hv_tensor,
                                tma_vk_atom,
                                tma_vk_tensor,
                                tma_vv_atom,
                                tma_vv_tensor,
                                sk_hp,
                                sv_hp,
                                sk_vp,
                                sv_vp,
                                full_mbars + iss_stage,
                                s_t,
                                s_y,
                                kx0_cta,
                                n_h_strips,
                                n_valid_strips,
                                iss_blk,
                                pt_base,
                                iss_stage,
                                lane,
                                n_strips,
                                _TX_BYTES_PER_BLK,
                            )
                    iss_blk = iss_blk + 1
                    iss_stage = iss_stage ^ 1

                    cute.arch.mbarrier_wait(full_mbars + cur_stage, fp_phase)
                    tSrS0.fill(f32(0.0))
                    tSrS1.fill(f32(0.0))
                    for kk in cutlass.range_constexpr(_D // 16):
                        cute.copy(copy_bk, tCsK_all[(None, None, kk, cur_stage)], tCrK[(None, None, 0)])
                        cute.gemm(tiled_mma, tSrS0, tSrQ0[(None, None, kk)], tSrK[(None, None, 0)], tSrS0)
                        cute.gemm(tiled_mma, tSrS1, tSrQ1[(None, None, kk)], tSrK[(None, None, 0)], tSrS1)
                    _soft_hint_ffma(tSrS0, tSrP0, m_i0, l_i0, corr0, mask_col0_r0, mask_col0_r1, slog2, bn, dt)
                    _soft_hint_ffma(tSrS1, tSrP1, m_i1, l_i1, corr1, mask_col0_r0, mask_col0_r1, slog2, bn, dt)
                    _rescale_acc_o(tSrO0, corr0)
                    _rescale_acc_o(tSrO1, corr1)
                    for kk in cutlass.range_constexpr(bn // 16):
                        cute.copy(copy_bv, tCsV_all[(None, None, kk, cur_stage)], tCrV[(None, None, 0)])
                        cute.gemm(tiled_mma, tSrO0, tSrP0[(None, None, kk)], tSrV[(None, None, 0)], tSrO0)
                        cute.gemm(tiled_mma, tSrO1, tSrP1[(None, None, kk)], tSrV[(None, None, 0)], tSrO1)
                    cute.arch.sync_threads()
                    cur_stage = cur_stage ^ 1
                    if cur_stage == 0:
                        fp_phase = fp_phase ^ 1

                for blk in range(n_h_in_full, n_tot_blks):
                    if warp_id == 0 and iss_blk < n_tot_blks:
                        _issue_mixed_blk(
                            tma_hk_atom,
                            tma_hk_tensor,
                            tma_hv_atom,
                            tma_hv_tensor,
                            tma_vk_atom,
                            tma_vk_tensor,
                            tma_vv_atom,
                            tma_vv_tensor,
                            sk_hp,
                            sv_hp,
                            sk_vp,
                            sv_vp,
                            full_mbars + iss_stage,
                            s_t,
                            s_y,
                            kx0_cta,
                            n_h_strips,
                            n_valid_strips,
                            iss_blk,
                            pt_base,
                            iss_stage,
                            lane,
                            n_strips,
                            _TX_BYTES_PER_BLK,
                        )
                    iss_blk = iss_blk + 1
                    iss_stage = iss_stage ^ 1

                    base_s = blk * n_strips
                    msk0 = cutlass.Int32(0)
                    msk1 = cutlass.Int32(0)
                    for p in cutlass.range_constexpr(n_strips):
                        si = base_s + p
                        sh: cutlass.Constexpr = 4 * p
                        if si < n_h_strips:
                            sy_p = cutlass.Int32(s_y[si])
                            if sy_p >= y0_0 and sy_p < y1_0:
                                msk0 = msk0 | (hx_m0 << cutlass.Int32(sh))
                            if sy_p >= y0_1 and sy_p < y1_1:
                                msk1 = msk1 | (hx_m1 << cutlass.Int32(sh))
                        elif si < n_valid_strips:
                            sy_p = cutlass.Int32(s_y[si])
                            for jl in cutlass.range_constexpr(2):
                                for q in cutlass.range_constexpr(2):
                                    ky_c = sy_p + jl * 8 + cbase + q
                                    bi: cutlass.Constexpr = 1 << (sh + 2 * jl + q)
                                    if vx0 and ky_c >= y0_0 and ky_c < y1_0 and ky_c < ky1_cta:
                                        msk0 = msk0 | cutlass.Int32(bi)
                                    if vx1 and ky_c >= y0_1 and ky_c < y1_1 and ky_c < ky1_cta:
                                        msk1 = msk1 | cutlass.Int32(bi)

                    cute.arch.mbarrier_wait(full_mbars + cur_stage, fp_phase)
                    tSrS0.fill(f32(0.0))
                    tSrS1.fill(f32(0.0))
                    for kk in cutlass.range_constexpr(_D // 16):
                        cute.copy(copy_bk, tCsK_all[(None, None, kk, cur_stage)], tCrK[(None, None, 0)])
                        cute.gemm(tiled_mma, tSrS0, tSrQ0[(None, None, kk)], tSrK[(None, None, 0)], tSrS0)
                        cute.gemm(tiled_mma, tSrS1, tSrQ1[(None, None, kk)], tSrK[(None, None, 0)], tSrS1)
                    _soft_bitmask_ffma(tSrS0, tSrP0, m_i0, l_i0, corr0, msk0, msk1, slog2, bn, dt)
                    _soft_bitmask_ffma(tSrS1, tSrP1, m_i1, l_i1, corr1, msk0, msk1, slog2, bn, dt)
                    _rescale_acc_o(tSrO0, corr0)
                    _rescale_acc_o(tSrO1, corr1)
                    for kk in cutlass.range_constexpr(bn // 16):
                        cute.copy(copy_bv, tCsV_all[(None, None, kk, cur_stage)], tCrV[(None, None, 0)])
                        cute.gemm(tiled_mma, tSrO0, tSrP0[(None, None, kk)], tSrV[(None, None, 0)], tSrO0)
                        cute.gemm(tiled_mma, tSrO1, tSrP1[(None, None, kk)], tSrV[(None, None, 0)], tSrO1)
                    cute.arch.sync_threads()
                    cur_stage = cur_stage ^ 1
                    if cur_stage == 0:
                        fp_phase = fp_phase ^ 1

                # Epilogue (2xM)
                l2 = cute.make_layout((1, 2))
                sq_ep_flat = cute.zipped_divide(sq_stage, (1, 2))
                r_pair = cute.make_rmem_tensor(l2, dt)
                for i in cutlass.range_constexpr(2):
                    l_i0[i] = cute.arch.warp_reduction_sum(l_i0[i], threads_in_group=4)
                    l_i1[i] = cute.arch.warp_reduction_sum(l_i1[i], threads_in_group=4)
                for i in cutlass.range_constexpr(2):
                    inv0 = cute.arch.rcp_approx(cute.arch.fmax(l_i0[i], f32(1.0e-30)))
                    rr0 = warp_id * 32 + (lane // 4) + 8 * i
                    inv1 = cute.arch.rcp_approx(cute.arch.fmax(l_i1[i], f32(1.0e-30)))
                    rr1 = warp_id * 32 + 16 + (lane // 4) + 8 * i
                    for jj in cutlass.range_constexpr(_D // 8):
                        e = 4 * jj + 2 * i
                        c2 = 4 * jj + (lane % 4)
                        r_pair[0, 0] = (tSrO0[e] * inv0).to(dt)
                        r_pair[0, 1] = (tSrO0[e + 1] * inv0).to(dt)
                        cute.autovec_copy(r_pair, cute.make_tensor(sq_ep_flat[(None, None), (rr0, c2)].iterator, l2))
                        r_pair[0, 0] = (tSrO1[e] * inv1).to(dt)
                        r_pair[0, 1] = (tSrO1[e + 1] * inv1).to(dt)
                        cute.autovec_copy(r_pair, cute.make_tensor(sq_ep_flat[(None, None), (rr1, c2)].iterator, l2))

            cute.arch.sync_threads()

            # Coalesced 128-bit SMEM -> GMEM store
            out_i64 = pout + (
                cutlass.Int64(b_idx) * cutlass.Int64(stride_ob) + cutlass.Int64(h_idx) * cutlass.Int64(stride_oh)
            ) * cutlass.Int64(2)
            s_on64 = cutlass.Int64(stride_on)
            idx = tidx
            while idx < q_chunks:
                r = idx // 8
                c = idx - r * 8
                qt = tb * bt + (r // bhbw)
                sp = r - (r // bhbw) * bhbw
                qy = ty * bh + (sp // bw)
                qx = tx * bw + (sp - (sp // bw) * bw)
                if r < valid_rows and qt < t_lat and qy < h_lat and qx < w_lat:
                    qi = qt * hw + qy * w_lat + qx
                    cute.autovec_copy(cute.make_tensor(sq_flat[(None, None), (r, c)].iterator, l8), r_tmp)
                    ep_ptr = cute.make_ptr(
                        dt,
                        out_i64 + (cutlass.Int64(qi) * s_on64 + cutlass.Int64(c * 8)) * cutlass.Int64(2),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    cute.autovec_copy(r_tmp, cute.make_tensor(ep_ptr, l8))
                idx = idx + total_threads

    _COMPILED_CACHE: dict[tuple[Any, ...], Any] = {}
    _STREAM_CACHE: dict[int, Any] = {}

    def _get_cu_stream(device: torch.device) -> Any:
        handle = int(torch.cuda.current_stream(device).cuda_stream)
        s = _STREAM_CACHE.get(handle)
        if s is None:
            s = _cuda_drv.CUstream(handle)
            _STREAM_CACHE[handle] = s
        return s

    def _select_sm120_schedule(t_lat: int) -> tuple[int, int, int, int, int]:
        """Select SM120-tuned ``(bh, bw, n_warps, m_mult, min_blocks)`` per 3D ``t_lat >= 2``."""
        if t_lat == 2:
            return (4, 2, 1, 1, 5)
        if t_lat in (3, 4):
            return (4, 2, 2, 1, 5)
        if t_lat in (5, 6):
            return (4, 2, 3, 1, 4)
        if t_lat in (7, 8):
            return (4, 2, 2, 2, 4)
        return (4, 2, 3, 1, 4)

    def _can_run_sm120(
        qp_rot: torch.Tensor,
        kp_rot: torch.Tensor,
        vp: torch.Tensor,
        kr_grid: torch.Tensor,
        vr_grid: torch.Tensor,
        gy_centers: torch.Tensor,
        gx_centers: torch.Tensor,
        out: torch.Tensor,
        out_strides_bhnd: tuple[int, int, int, int],
        t_lat: int,
        h_lat: int,
        w_lat: int,
        win_w: int,
    ) -> tuple[int, int, int, int, int] | None:
        if os.environ.get("VLLM_OMNI_DISABLE_H3_SM120_CUTE", "0") == "1":
            return None
        # Single-frame 2D (t_lat == 1) falls through cleanly to Triton's 8x8 2D schedule,
        # which packs 64 spatial rows per CTA (higher K/V reuse when T == 1).
        if t_lat < 2 or h_lat < _SUPPORTED_WIN_W or w_lat < _SUPPORTED_WIN_W or win_w != _SUPPORTED_WIN_W:
            return None
        dtype = qp_rot.dtype
        if dtype not in (torch.float16, torch.bfloat16):
            return None
        if (
            kp_rot.dtype != dtype
            or vp.dtype != dtype
            or kr_grid.dtype != dtype
            or vr_grid.dtype != dtype
            or out.dtype != dtype
        ):
            return None
        if gy_centers.dtype != torch.float32 or gx_centers.dtype != torch.float32:
            return None
        if not (gy_centers.is_contiguous() and gx_centers.is_contiguous()):
            return None
        if qp_rot.ndim != 4 or qp_rot.shape[-1] != _D:
            return None
        if not (kp_rot.is_contiguous() and vp.is_contiguous()):
            return None
        if qp_rot.stride(-1) != 1 or kr_grid.stride(-1) != 1 or vr_grid.stride(-1) != 1 or out_strides_bhnd[3] != 1:
            return None
        # 128-bit vectorized loads/stores require 16-byte alignment (8 half/bf16 elements).
        for t in (qp_rot, kp_rot, vp, kr_grid, vr_grid, out):
            if (t.data_ptr() & 15) != 0:
                return None
        if (
            (qp_rot.stride(0) & 7) != 0
            or (qp_rot.stride(1) & 7) != 0
            or (qp_rot.stride(2) & 7) != 0
            or (kr_grid.stride(0) & 7) != 0
            or (kr_grid.stride(1) & 7) != 0
            or (kr_grid.stride(2) & 7) != 0
            or (kr_grid.stride(3) & 7) != 0
            or (kr_grid.stride(4) & 7) != 0
            or vr_grid.stride() != kr_grid.stride()
            or (out_strides_bhnd[0] & 7) != 0
            or (out_strides_bhnd[1] & 7) != 0
            or (out_strides_bhnd[2] & 7) != 0
        ):
            return None
        n_reg = kr_grid.shape[4]
        if n_reg <= 0 or n_reg > _SUPPORTED_MAX_REGISTERS:
            return None
        bh, bw, n_warps, m_mult, min_blocks = _select_sm120_schedule(t_lat)
        max_strips_per_frame = (win_w + bh - 1) + 2
        if t_lat * max_strips_per_frame > _MAX_SCHEDULE_STRIPS:
            return None
        return (bh, bw, n_warps, m_mult, min_blocks)

    def _launch_sm120(
        qp_rot: torch.Tensor,
        kp_rot: torch.Tensor,
        vp: torch.Tensor,
        kr_grid: torch.Tensor,
        vr_grid: torch.Tensor,
        gy_centers: torch.Tensor,
        gx_centers: torch.Tensor,
        out: torch.Tensor,
        out_strides_bhnd: tuple[int, int, int, int],
        t_lat: int,
        h_lat: int,
        w_lat: int,
        win_w: int,
        bilinear: bool,
    ) -> bool:
        cfg = _can_run_sm120(
            qp_rot,
            kp_rot,
            vp,
            kr_grid,
            vr_grid,
            gy_centers,
            gx_centers,
            out,
            out_strides_bhnd,
            t_lat,
            h_lat,
            w_lat,
            win_w,
        )
        if cfg is None:
            return False

        bh, bw, n_warps, m_mult, min_blocks = cfg
        bsz, num_heads, _n_p, dim = kp_rot.shape
        gh, gw, n_reg = kr_grid.shape[2], kr_grid.shape[3], kr_grid.shape[4]
        bt = (n_warps * 16 * m_mult) // (bh * bw)
        dt = cutlass.Float16 if qp_rot.dtype == torch.float16 else cutlass.BFloat16

        gk_4d = kp_rot.view(bsz * num_heads * t_lat, h_lat, w_lat, dim)
        gv_4d = vp.view(bsz * num_heads * t_lat, h_lat, w_lat, dim)
        k_dl = from_dlpack(gk_4d, assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=3)
        v_dl = from_dlpack(gv_4d, assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=3)
        stream = _get_cu_stream(qp_rot.device)

        key = (dt, bh, bw, n_warps, m_mult, win_w, n_reg, bilinear, min_blocks)
        fn = _COMPILED_CACHE.get(key)
        if fn is None:
            os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")
            obj = _Win3DCuteSm120Kernel(
                dtype=dt,
                bh=bh,
                bw=bw,
                n_warps=n_warps,
                m_mult=m_mult,
                win_w=win_w,
                n_reg=n_reg,
                bilinear=bilinear,
                min_blocks=min_blocks,
            )
            args = (obj, k_dl, v_dl) + (_I64(0),) * 6 + (_I32(0),) * 19 + (stream,)
            fn = _COMPILED_CACHE[key] = cute.compile(*args, options="--enable-tvm-ffi")

        grid_x = math.ceil(t_lat / bt) * math.ceil(h_lat / bh) * math.ceil(w_lat / bw)
        fn(
            k_dl,
            v_dl,
            qp_rot.data_ptr(),
            kr_grid.data_ptr(),
            vr_grid.data_ptr(),
            gy_centers.data_ptr(),
            gx_centers.data_ptr(),
            out.data_ptr(),
            qp_rot.stride(0),
            qp_rot.stride(1),
            qp_rot.stride(2),
            kr_grid.stride(0),
            kr_grid.stride(1),
            kr_grid.stride(2),
            kr_grid.stride(3),
            kr_grid.stride(4),
            out_strides_bhnd[0],
            out_strides_bhnd[1],
            out_strides_bhnd[2],
            t_lat,
            h_lat,
            w_lat,
            gh,
            gw,
            num_heads,
            bsz * num_heads,
            grid_x,
            stream,
        )
        return True


def supports_cuda_sm120_cute(device: torch.device) -> bool:
    """Return True when ``device`` is SM120 CUDA and CuTe DSL is available."""
    if os.environ.get("VLLM_OMNI_DISABLE_H3_SM120_CUTE", "0") == "1":
        return False
    return HAS_SM120_CUTE_DSL and _is_sm120_cuda_device(device)


def win3d_sm120_cute_forward(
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
    """Execute the SM120 CuTe DSL Strip-TMA + Warp-MMA backend, returning ``None`` to fall through."""
    if not HAS_SM120_CUTE_DSL:
        return None
    out = torch.empty_like(qp_rot)
    ok = _launch_sm120(
        qp_rot,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy_centers,
        gx_centers,
        out,
        (out.stride(0), out.stride(1), out.stride(2), out.stride(3)),
        t_lat,
        h_lat,
        w_lat,
        win_w,
        bilinear,
    )
    return out if ok else None


def win3d_sm120_cute_forward_into(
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
    """Zero-copy write directly into ``out_bnhd`` (``[B, N_p, H, D]``), returning ``False`` to fall through."""
    if not HAS_SM120_CUTE_DSL or out_bnhd.ndim != 4:
        return False
    return _launch_sm120(
        qp_rot,
        kp_rot,
        vp,
        kr_grid,
        vr_grid,
        gy_centers,
        gx_centers,
        out_bnhd,
        (out_bnhd.stride(0), out_bnhd.stride(2), out_bnhd.stride(1), out_bnhd.stride(3)),
        t_lat,
        h_lat,
        w_lat,
        win_w,
        bilinear,
    )


__all__ = [
    "HAS_SM120_CUTE_DSL",
    "supports_cuda_sm120_cute",
    "win3d_sm120_cute_forward",
    "win3d_sm120_cute_forward_into",
]
