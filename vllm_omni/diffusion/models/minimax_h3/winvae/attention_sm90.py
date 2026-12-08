# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Hopper SM90 CuTe DSL WGMMA + 4D-TMA backend for MiniMax-H3 3D sliding-window VAE attention.

This module is completely self-contained and optional: when ``nvidia-cutlass-dsl``
or ``cuda-python`` is unavailable, or on non-SM90 hardware, ``supports_cuda_sm90_cute()``
returns ``False`` without affecting any other backend in ``WIN3D_ATTENTION_BACKENDS``.

Architecture summary (Hopper ``sm_90a``, ``head_dim=64``, ``win_w=16``):
- 3-Warpgroup warp-specialized CTA (384 threads, 1 CTA/SM, 0 register spills):
    * Consumer WG 0 & WG 1 (256 threads, 232 regs/thr via ``setmaxregister``):
      ``BN=128`` WGMMA (``m64n128k16`` QK + ``m64n64k16`` PV).
    * Producer WG 2 (Warp 8, 40 regs/thr): zero-divide incremental 4D TMA
      (``cp.async.bulk.tensor.4d``, box ``(1, 4, 4, 64)``) directly into hardware
      ``K_SW128`` (``sk``) and ``MN_SW128`` (``sv``) ring buffers.
- Dual-overlapped FlashAttention-3 intra-warpgroup pipeline:
    * ``qk_mma(b)`` overlaps ``acc_o(b-1)`` rescaling.
    * ``pv_mma(b-1)`` overlaps ``Softmax(b)`` (via ``wgmma.wait_group(1)``).
- Fused FFMA ``scale_log2`` inside Softmax eliminates blocking ``q_rot`` prescaling
  so ``q_rot`` loads via async 128-bit ``cp.async`` at cycle 0 in parallel with
  Producer 4D TMA.
- Exact-RoPE 4-anchor C^1 smoothstep ``log2(w)`` register prologue reuses ``q_rot``
  directly (dropping ``sq_reg`` to save 16 KB SMEM) and computes all bounding-box
  anchors in a single ``BN=64`` WGMMA with exact per-query ``log2(w)`` biases.
- Exact interior-first ``4x4`` patch schedule with hoisted per-chunk 32-bit masks
  (computed once per 8-patch spatial chunk and reused across all ``t_lat`` frames).
"""

from __future__ import annotations

import math
import os
from typing import Any

import torch

from vllm_omni.platforms import current_omni_platform

_D = 64
_MMA_M = 64
_BN = 128
_N_PATCHES = _BN // 16  # 8 patches of 4x4 = 128 keys
_PATCH_BYTES = 16 * _D * 2  # 2048 bytes per 4x4 patch (FP16/BF16)
_TX_BYTES_PER_BLK = _N_PATCHES * 2 * _PATCH_BYTES  # 32768 bytes (8 K + 8 V)
_NEG = 1.0e30
_RCP_LN2 = 1.4426950408889634
_SUPPORTED_WIN_W = 16


def _is_sm90_cuda_device(device: torch.device) -> bool:
    if (
        device.type != "cuda"
        or torch.version.hip is not None
        or not current_omni_platform.is_cuda()
        or not current_omni_platform.is_available()
    ):
        return False
    device_index = 0 if device.index is None else int(device.index)
    capability = current_omni_platform.get_device_capability(device_index)
    return capability is not None and int(capability.to_int()) == 90


def _try_import_cute_sm90() -> bool:
    if os.environ.get("VLLM_OMNI_DISABLE_H3_SM90_CUTE", "0") == "1":
        return False
    # Ensure CuTe DSL compiles for Hopper WGMMA/TMA (`sm_90a`).
    os.environ.setdefault("CUTE_DSL_ARCH", "sm_90a")
    try:
        import cuda.bindings.driver  # noqa: F401
        import cutlass  # noqa: F401
        import cutlass.cute  # noqa: F401
        import cutlass.memory  # noqa: F401
        import cutlass.utils.hopper_helpers  # noqa: F401
        from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup  # noqa: F401
        from cutlass.cute.runtime import from_dlpack  # noqa: F401

        return True
    except Exception:
        return False


HAS_SM90_CUTE_DSL: bool = _try_import_cute_sm90()

if HAS_SM90_CUTE_DSL:
    import cuda.bindings.driver as _cuda_drv
    import cutlass
    import cutlass.cute as cute
    import cutlass.memory as cmem
    import cutlass.utils.hopper_helpers as sm90_utils
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
    from cutlass.cute.runtime import from_dlpack

    _I64 = cutlass.Int64
    _I32 = cutlass.Int32

    @cute.jit
    def _soft_phase_a_unmasked_128_ffma(acc_s, rp_dst, m_i, l_i, corr_out, slog2, dtype: cutlass.Constexpr):
        """Fused-FFMA unmasked Softmax Phase A: runs in parallel with ``pv_mma(b-1)``."""
        f32 = cutlass.Float32
        nj: cutlass.Constexpr = _BN // 8
        for i in cutlass.range_constexpr(2):
            rs = cute.make_tensor(acc_s.iterator + 2 * i, cute.make_layout((2, nj), stride=(1, 4)))
            sv = rs.load()
            tmax = sv.reduce(cute.ReductionOp.MAX, f32(-_NEG), 0)
            tmax = cute.arch.warp_reduction_max(tmax, threads_in_group=4)
            m_cur = m_i[i]
            mnew = cute.arch.fmax(m_cur, tmax)
            corr = cute.math.exp2((m_cur - mnew) * slog2, fastmath=True)
            corr_out[i] = corr
            m_i[i] = mnew
            neg_ms = -mnew * slog2
            pv = cute.math.exp2(sv * slog2 + neg_ms, fastmath=True)
            l_i[i] = l_i[i] * corr + pv.reduce(cute.ReductionOp.ADD, f32(0.0), 0)
            rp = cute.make_tensor(rp_dst.iterator + 2 * i, cute.make_layout((2, nj), stride=(1, 4)))
            rp.store(pv.to(dtype))

    @cute.jit
    def _soft_phase_a_bitmask_128_ffma(acc_s, rp_dst, m_i, l_i, corr_out, msk0, msk1, slog2, dtype: cutlass.Constexpr):
        """Fused-FFMA masked Softmax Phase A with compile-time bitmasks and all-valid fast path."""
        f32 = cutlass.Float32
        nj: cutlass.Constexpr = _BN // 8
        for i in cutlass.range_constexpr(2):
            msk = msk0 if i == 0 else msk1
            if msk != cutlass.Int32(-1):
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
            tmax = sv.reduce(cute.ReductionOp.MAX, f32(-_NEG), 0)
            tmax = cute.arch.warp_reduction_max(tmax, threads_in_group=4)
            m_cur = m_i[i]
            mnew = cute.arch.fmax(m_cur, tmax)
            corr = cute.math.exp2((m_cur - mnew) * slog2, fastmath=True)
            corr_out[i] = corr
            m_i[i] = mnew
            neg_ms = -mnew * slog2
            pv = cute.math.exp2(sv * slog2 + neg_ms, fastmath=True)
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
    def _compute_anchor_1d(q_coord, g_t, g_lo, n_anc, g_tot, bilinear: cutlass.Constexpr):
        """Exact per-query 1D searchsorted over tight bounding box with C^1 smoothstep."""
        f32 = cutlass.Float32
        qf = f32(q_coord)
        sq = g_lo
        for d in range(n_anc):
            idx = g_lo + d
            if qf > g_t[idx]:
                sq = idx + 1
        i1 = cutlass.min(cutlass.max(sq, 1), cutlass.max(g_tot - 1, 0))
        i0 = cutlass.max(i1 - 1, 0)
        c0 = g_t[i0]
        c1 = g_t[i1]
        u = f32(0.0)
        if g_tot > 1:
            u = cute.arch.fmax(f32(0.0), cute.arch.fmin((qf - c0) / cute.arch.fmax(c1 - c0, f32(1.0e-6)), f32(1.0)))
        if cutlass.const_expr(bilinear):
            u = u * u * (f32(3.0) - f32(2.0) * u)
            w1 = u if g_tot > 1 else f32(0.0)
            w0 = f32(1.0) - w1
        else:
            w1 = f32(1.0) if (g_tot > 1 and u >= f32(0.5)) else f32(0.0)
            w0 = f32(1.0) - w1
        return i0 - g_lo, i1 - g_lo, w0, w1

    @cute.jit
    def _soft_init_reg_64_exact_4anc(
        acc_s,
        rp,
        m_i,
        l_i,
        slog2,
        inv_slog2,
        dtype: cutlass.Constexpr,
        n_reg: cutlass.Constexpr,
        cbase,
        nx_anc,
        ly0_0,
        ly1_0,
        wy0_0,
        wy1_0,
        lx0_0,
        lx1_0,
        wx0_0,
        wx1_0,
        ly0_1,
        ly1_1,
        wy0_1,
        wy1_1,
        lx0_1,
        lx1_1,
        wx0_1,
        wx1_1,
    ):
        """Dedicated ``BN=64`` Exact-RoPE 4-anchor ``log2(w)`` register prologue storing unscaled ``m_i``."""
        f32 = cutlass.Float32
        nj: cutlass.Constexpr = 64 // 8
        eps_w = f32(1.0e-12)
        for i in cutlass.range_constexpr(2):
            ly0 = ly0_0 if i == 0 else ly0_1
            ly1 = ly1_0 if i == 0 else ly1_1
            wy0 = wy0_0 if i == 0 else wy0_1
            wy1 = wy1_0 if i == 0 else wy1_1
            lx0 = lx0_0 if i == 0 else lx0_1
            lx1 = lx1_0 if i == 0 else lx1_1
            wx0 = wx0_0 if i == 0 else wx0_1
            wx1 = wx1_0 if i == 0 else wx1_1

            w00 = wy0 * wx0
            w01 = wy0 * wx1
            w10 = wy1 * wx0
            w11 = wy1 * wx1

            lo00 = (ly0 * nx_anc + lx0) * n_reg if w00 > eps_w else cutlass.Int32(999)
            hi00 = lo00 + n_reg if w00 > eps_w else cutlass.Int32(-1)
            b00 = cute.math.log2(cute.arch.fmax(w00, eps_w), fastmath=True) * inv_slog2

            lo01 = (ly0 * nx_anc + lx1) * n_reg if w01 > eps_w else cutlass.Int32(999)
            hi01 = lo01 + n_reg if w01 > eps_w else cutlass.Int32(-1)
            b01 = cute.math.log2(cute.arch.fmax(w01, eps_w), fastmath=True) * inv_slog2

            lo10 = (ly1 * nx_anc + lx0) * n_reg if w10 > eps_w else cutlass.Int32(999)
            hi10 = lo10 + n_reg if w10 > eps_w else cutlass.Int32(-1)
            b10 = cute.math.log2(cute.arch.fmax(w10, eps_w), fastmath=True) * inv_slog2

            lo11 = (ly1 * nx_anc + lx1) * n_reg if w11 > eps_w else cutlass.Int32(999)
            hi11 = lo11 + n_reg if w11 > eps_w else cutlass.Int32(-1)
            b11 = cute.math.log2(cute.arch.fmax(w11, eps_w), fastmath=True) * inv_slog2

            for j in cutlass.range_constexpr(nj):
                for q in cutlass.range_constexpr(2):
                    col = 8 * j + cbase + q
                    e = 4 * j + 2 * i + q
                    if col >= lo00 and col < hi00:
                        acc_s[e] = acc_s[e] + b00
                    elif col >= lo01 and col < hi01:
                        acc_s[e] = acc_s[e] + b01
                    elif col >= lo10 and col < hi10:
                        acc_s[e] = acc_s[e] + b10
                    elif col >= lo11 and col < hi11:
                        acc_s[e] = acc_s[e] + b11
                    else:
                        acc_s[e] = f32(-_NEG)

            rs = cute.make_tensor(acc_s.iterator + 2 * i, cute.make_layout((2, nj), stride=(1, 4)))
            sv = rs.load()
            tmax = sv.reduce(cute.ReductionOp.MAX, f32(-_NEG), 0)
            tmax = cute.arch.warp_reduction_max(tmax, threads_in_group=4)
            m_i[i] = tmax
            neg_ms = -tmax * slog2
            pv = cute.math.exp2(sv * slog2 + neg_ms, fastmath=True)
            l_i[i] = pv.reduce(cute.ReductionOp.ADD, f32(0.0), 0)
            rp_i = cute.make_tensor(rp.iterator + 2 * i, cute.make_layout((2, nj), stride=(1, 4)))
            rp_i.store(pv.to(dtype))

    @cute.jit
    def _build_chunk_mask(s_bd_y, s_bd_x, base_p, n_bd_p, y0, y1, x0, x1, dy_lo, dy_hi, dx0, dx1):
        msk = cutlass.Int32(0)
        for p in cutlass.range_constexpr(_N_PATCHES):
            pi = base_p + p
            if pi < n_bd_p:
                py = s_bd_y[pi]
                px = s_bd_x[pi]
                ky_lo = py + dy_lo
                ky_hi = py + dy_hi
                kx_a = px + dx0
                kx_b = px + dx1
                xa = kx_a >= x0 and kx_a < x1
                xb = kx_b >= x0 and kx_b < x1
                ylo = ky_lo >= y0 and ky_lo < y1
                yhi = ky_hi >= y0 and ky_hi < y1
                b0: cutlass.Constexpr = 4 * p
                if ylo and xa:
                    msk = msk | cutlass.Int32(1 << (b0 + 0))
                if ylo and xb:
                    msk = msk | cutlass.Int32(1 << (b0 + 1))
                if yhi and xa:
                    msk = msk | cutlass.Int32(1 << (b0 + 2))
                if yhi and xb:
                    msk = msk | cutlass.Int32(1 << (b0 + 3))
        return msk

    class _Win3DCuteSm90Kernel:
        """Hopper SM90 3-WG Warp-Specialized 4D-TMA + Dual-Overlap FA3 Kernel."""

        def __init__(
            self,
            dtype: Any,
            bh: int,
            bw: int,
            win_w: int,
            n_reg: int,
            bilinear: bool,
            stages: int,
        ):
            self.dtype = dtype
            self.f32 = cutlass.Float32
            self.bh = bh
            self.bw = bw
            self.bt = (2 * _MMA_M) // (bh * bw)
            self.win_w = win_w
            self.n_reg = n_reg
            self.bilinear = bilinear
            self.stages = stages
            self.scale_log2 = _RCP_LN2 / math.sqrt(_D)
            self.inv_scale_log2 = math.sqrt(_D) / _RCP_LN2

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
            stages = self.stages

            qk_mma = sm90_utils.make_trivial_tiled_mma(
                dt,
                dt,
                OperandMajorMode.K,
                OperandMajorMode.K,
                f32,
                (1, 1, 1),
                (_MMA_M, _BN),
                warpgroup.OperandSource.SMEM,
            )
            pv_mma = sm90_utils.make_trivial_tiled_mma(
                dt,
                dt,
                OperandMajorMode.K,
                OperandMajorMode.MN,
                f32,
                (1, 1, 1),
                (_MMA_M, _D),
                warpgroup.OperandSource.RMEM,
            )
            qk_reg_mma = sm90_utils.make_trivial_tiled_mma(
                dt,
                dt,
                OperandMajorMode.K,
                OperandMajorMode.K,
                f32,
                (1, 1, 1),
                (_MMA_M, 64),
                warpgroup.OperandSource.SMEM,
            )
            pv_reg_mma = sm90_utils.make_trivial_tiled_mma(
                dt,
                dt,
                OperandMajorMode.K,
                OperandMajorMode.MN,
                f32,
                (1, 1, 1),
                (_MMA_M, _D),
                warpgroup.OperandSource.RMEM,
            )

            ka_k = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, dt)
            ka_mn = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.MN_SW128, dt)
            lq = cute.tile_to_shape(ka_k, (_MMA_M, _D, 2), order=(0, 1, 2))
            l_reg_k = cute.tile_to_shape(ka_k, (64, _D, 1), order=(0, 1, 2))
            l_reg_v = cute.tile_to_shape(ka_mn, (_D, 64, 1), order=(0, 1, 2))
            lk = cute.tile_to_shape(ka_k, (_BN, _D, stages), order=(0, 1, 2))
            lv = cute.tile_to_shape(ka_mn, (_D, _BN, stages), order=(0, 1, 2))

            sw = lk.inner
            l_patch_4d = cute.make_composed_layout(sw, 0, cute.make_layout((1, 4, 4, _D), stride=(1024, 256, 64, 1)))
            l_skv_patches = cute.make_composed_layout(
                sw, 0, cute.make_layout((1, 4, 4, _D, _N_PATCHES, stages), stride=(1024, 256, 64, 1, 1024, _BN * _D))
            )

            tma_k_atom, tma_k_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), gk_4d, l_patch_4d, (1, 4, 4, _D)
            )
            tma_v_atom, tma_v_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), gv_4d, l_patch_4d, (1, 4, 4, _D)
            )

            @cute.struct
            class SharedStorage:
                full_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, stages], 8]
                empty_mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, stages], 8]
                s_in_y: cute.struct.MemRange[cutlass.Int32, 64]
                s_in_x: cute.struct.MemRange[cutlass.Int32, 64]
                s_bd_y: cute.struct.MemRange[cutlass.Int32, 64]
                s_bd_x: cute.struct.MemRange[cutlass.Int32, 64]
                s_meta: cute.struct.MemRange[cutlass.Int32, 8]
                sq_rot: cute.struct.Align[cute.struct.MemRange[dt, cute.cosize(lq)], 1024]
                s_reg_k: cute.struct.Align[cute.struct.MemRange[dt, cute.cosize(l_reg_k)], 1024]
                s_reg_v: cute.struct.Align[cute.struct.MemRange[dt, cute.cosize(l_reg_v)], 1024]
                sk: cute.struct.Align[cute.struct.MemRange[dt, cute.cosize(lk)], 1024]
                sv: cute.struct.Align[cute.struct.MemRange[dt, cute.cosize(lv)], 1024]

            self.shared_storage = SharedStorage
            self.kernel(
                qk_mma,
                pv_mma,
                qk_reg_mma,
                pv_reg_mma,
                lq,
                l_reg_k,
                l_reg_v,
                lk,
                lv,
                l_skv_patches,
                tma_k_atom,
                tma_k_tensor,
                tma_v_atom,
                tma_v_tensor,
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
                block=[384, 1, 1],
                smem=SharedStorage.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            qk_mma,
            pv_mma,
            qk_reg_mma,
            pv_reg_mma,
            lq,
            l_reg_k,
            l_reg_v,
            lk,
            lv,
            l_skv_patches,
            tma_k_atom,
            tma_k_tensor,
            tma_v_atom,
            tma_v_tensor,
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
            win_w = self.win_w
            half_lo = (win_w - 1) // 2
            n_reg = self.n_reg
            stages = self.stages
            slog2 = f32(self.scale_log2)
            inv_slog2 = f32(self.inv_scale_log2)
            valid_rows = bt * bhbw

            tidx, _, _ = cute.arch.thread_idx()
            bidx, bidy, _ = cute.arch.block_idx()
            wg = tidx // 128
            tidx_wg = tidx - wg * 128
            warp = tidx_wg // 32
            lane = tidx_wg % 32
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

            smem = cmem.SmemAllocator()
            st = smem.allocate(self.shared_storage)
            full_mbars = st.full_mbar.data_ptr()
            empty_mbars = st.empty_mbar.data_ptr()
            s_in_y = st.s_in_y.get_tensor(cute.make_layout((64,)))
            s_in_x = st.s_in_x.get_tensor(cute.make_layout((64,)))
            s_bd_y = st.s_bd_y.get_tensor(cute.make_layout((64,)))
            s_bd_x = st.s_bd_x.get_tensor(cute.make_layout((64,)))
            s_meta = st.s_meta.get_tensor(cute.make_layout((8,)))
            sq_rot = st.sq_rot.get_tensor(lq.outer, swizzle=lq.inner)
            s_reg_k = st.s_reg_k.get_tensor(l_reg_k.outer, swizzle=l_reg_k.inner)
            s_reg_v = st.s_reg_v.get_tensor(l_reg_v.outer, swizzle=l_reg_v.inner)
            sk = st.sk.get_tensor(lk.outer, swizzle=lk.inner)
            sv = st.sv.get_tensor(lv.outer, swizzle=lv.inner)

            p_gy = cute.make_ptr(f32, pgy, cute.AddressSpace.gmem, assumed_align=4)
            p_gx = cute.make_ptr(f32, pgx, cute.AddressSpace.gmem, assumed_align=4)
            gy_t = cute.make_tensor(p_gy, cute.make_layout((gh,)))
            gx_t = cute.make_tensor(p_gx, cute.make_layout((gw,)))

            if tidx == 0:
                for s in cutlass.range_constexpr(stages):
                    cute.arch.mbarrier_init(full_mbars + s, 1)
                    cute.arch.mbarrier_init(empty_mbars + s, 8)
                qy_max_in = cutlass.min((ty + 1) * bh - 1, h_lat - 1)
                qx_max_in = cutlass.min((tx + 1) * bw - 1, w_lat - 1)
                ky0 = cutlass.min(cutlass.max(ty * bh - half_lo, 0), max_y0)
                ky1 = cutlass.min(cutlass.min(cutlass.max(qy_max_in - half_lo, 0), max_y0) + win_w, h_lat)
                kx0 = cutlass.min(cutlass.max(tx * bw - half_lo, 0), max_x0)
                kx1 = cutlass.min(cutlass.min(cutlass.max(qx_max_in - half_lo, 0), max_x0) + win_w, w_lat)
                iy0 = cutlass.min(cutlass.max(qy_max_in - half_lo, 0), max_y0)
                iy1 = cutlass.min(ky0 + win_w, h_lat)
                ix0 = cutlass.min(cutlass.max(qx_max_in - half_lo, 0), max_x0)
                ix1 = cutlass.min(kx0 + win_w, w_lat)
                nh4 = (ky1 - ky0 + 3) // 4
                nw4 = (kx1 - kx0 + 3) // 4
                nin = cutlass.Int32(0)
                nbd = cutlass.Int32(0)
                for pr in range(nh4):
                    py = ky0 + pr * 4
                    for pc in range(nw4):
                        px = kx0 + pc * 4
                        if py >= iy0 and py + 4 <= iy1 and px >= ix0 and px + 4 <= ix1:
                            s_in_y[nin] = py
                            s_in_x[nin] = px
                            nin = nin + 1
                        else:
                            s_bd_y[nbd] = py
                            s_bd_x[nbd] = px
                            nbd = nbd + 1
                tot_in = t_lat * nin
                s_meta[0] = nin
                s_meta[1] = nbd
                s_meta[2] = tot_in // _N_PATCHES
                s_meta[3] = (nbd + _N_PATCHES - 1) // _N_PATCHES

                # Tight CTA anchor bounding box [gy_lo..gy_hi] x [gx_lo..gx_hi].
                y_min_f = f32(ty * bh)
                y_max_f = f32(qy_max_in)
                x_min_f = f32(tx * bw)
                x_max_f = f32(qx_max_in)
                sy_lo = cutlass.Int32(0)
                sy_hi = cutlass.Int32(0)
                for idx in range(gh):
                    cv = gy_t[idx]
                    if y_min_f > cv:
                        sy_lo = sy_lo + 1
                    if y_max_f > cv:
                        sy_hi = sy_hi + 1
                gy_lo = cutlass.min(cutlass.max(sy_lo - 1, 0), cutlass.max(gh - 1, 0))
                gy_hi = cutlass.min(sy_hi, cutlass.max(gh - 1, 0))
                sx_lo = cutlass.Int32(0)
                sx_hi = cutlass.Int32(0)
                for idx in range(gw):
                    cv = gx_t[idx]
                    if x_min_f > cv:
                        sx_lo = sx_lo + 1
                    if x_max_f > cv:
                        sx_hi = sx_hi + 1
                gx_lo = cutlass.min(cutlass.max(sx_lo - 1, 0), cutlass.max(gw - 1, 0))
                gx_hi = cutlass.min(sx_hi, cutlass.max(gw - 1, 0))
                s_meta[4] = gy_lo
                s_meta[5] = gy_hi - gy_lo + 1
                s_meta[6] = gx_lo
                s_meta[7] = gx_hi - gx_lo + 1
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()

            n_in_p = s_meta[0]
            n_bd_p = s_meta[1]
            n_in_full = s_meta[2]
            n_bd_chunks = s_meta[3]
            gy_lo_cta = s_meta[4]
            ny_anc_cta = s_meta[5]
            gx_lo_cta = s_meta[6]
            nx_anc_cta = s_meta[7]
            rem_in = t_lat * n_in_p - n_in_full * _N_PATCHES

            if wg == 2:
                cute.arch.setmaxregister_decrease(40)
                if warp == 0:
                    sk_p = st.sk.get_tensor(l_skv_patches.outer, swizzle=l_skv_patches.inner)
                    sv_p = st.sv.get_tensor(l_skv_patches.outer, swizzle=l_skv_patches.inner)
                    pt_base = bidy * t_lat
                    stage = cutlass.Int32(0)
                    ep_phase = cutlass.Int32(1)

                    kt_i = cutlass.Int32(0)
                    sp_i = cutlass.Int32(0)
                    for _ in range(n_in_full):
                        cute.arch.mbarrier_wait(empty_mbars + stage, ep_phase)
                        if lane == 0:
                            cute.arch.mbarrier_arrive_and_expect_tx(full_mbars + stage, _TX_BYTES_PER_BLK)
                        for p in cutlass.range_constexpr(_N_PATCHES):
                            py_v = s_in_y[sp_i]
                            px_v = s_in_x[sp_i]
                            gk_tile = cute.local_tile(
                                cute.domain_offset((pt_base + kt_i, py_v, px_v, 0), tma_k_tensor),
                                (1, 4, 4, _D),
                                (0, 0, 0, 0),
                            )
                            gv_tile = cute.local_tile(
                                cute.domain_offset((pt_base + kt_i, py_v, px_v, 0), tma_v_tensor),
                                (1, 4, 4, _D),
                                (0, 0, 0, 0),
                            )
                            tks, tkg = cpasync.tma_partition(
                                tma_k_atom,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(sk_p[(None, None, None, None, p, stage)], 0, 4),
                                cute.group_modes(gk_tile, 0, 4),
                            )
                            tvs, tvg = cpasync.tma_partition(
                                tma_v_atom,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(sv_p[(None, None, None, None, p, stage)], 0, 4),
                                cute.group_modes(gv_tile, 0, 4),
                            )
                            cute.copy(tma_k_atom, tkg, tks, tma_bar_ptr=full_mbars + stage)
                            cute.copy(tma_v_atom, tvg, tvs, tma_bar_ptr=full_mbars + stage)
                            sp_i = sp_i + 1
                            if sp_i == n_in_p:
                                sp_i = cutlass.Int32(0)
                                kt_i = kt_i + 1
                        stage = stage + 1
                        if stage == stages:
                            stage = cutlass.Int32(0)
                            ep_phase = ep_phase ^ 1

                    if rem_in > 0:
                        cute.arch.mbarrier_wait(empty_mbars + stage, ep_phase)
                        if lane == 0:
                            cute.arch.mbarrier_arrive_and_expect_tx(full_mbars + stage, _TX_BYTES_PER_BLK)
                        for p in cutlass.range_constexpr(_N_PATCHES):
                            kt_u = cutlass.Int32(0)
                            py_u = cutlass.Int32(0)
                            px_u = cutlass.Int32(0)
                            if p < rem_in:
                                kt_u = kt_i
                                py_u = s_in_y[sp_i]
                                px_u = s_in_x[sp_i]
                                sp_i = sp_i + 1
                                if sp_i == n_in_p:
                                    sp_i = cutlass.Int32(0)
                                    kt_i = kt_i + 1
                            gk_tile = cute.local_tile(
                                cute.domain_offset((pt_base + kt_u, py_u, px_u, 0), tma_k_tensor),
                                (1, 4, 4, _D),
                                (0, 0, 0, 0),
                            )
                            gv_tile = cute.local_tile(
                                cute.domain_offset((pt_base + kt_u, py_u, px_u, 0), tma_v_tensor),
                                (1, 4, 4, _D),
                                (0, 0, 0, 0),
                            )
                            tks, tkg = cpasync.tma_partition(
                                tma_k_atom,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(sk_p[(None, None, None, None, p, stage)], 0, 4),
                                cute.group_modes(gk_tile, 0, 4),
                            )
                            tvs, tvg = cpasync.tma_partition(
                                tma_v_atom,
                                0,
                                cute.make_layout(1),
                                cute.group_modes(sv_p[(None, None, None, None, p, stage)], 0, 4),
                                cute.group_modes(gv_tile, 0, 4),
                            )
                            cute.copy(tma_k_atom, tkg, tks, tma_bar_ptr=full_mbars + stage)
                            cute.copy(tma_v_atom, tvg, tvs, tma_bar_ptr=full_mbars + stage)
                        stage = stage + 1
                        if stage == stages:
                            stage = cutlass.Int32(0)
                            ep_phase = ep_phase ^ 1

                    for ch in range(n_bd_chunks):
                        base_p = ch * _N_PATCHES
                        for kt_b in range(t_lat):
                            cute.arch.mbarrier_wait(empty_mbars + stage, ep_phase)
                            if lane == 0:
                                cute.arch.mbarrier_arrive_and_expect_tx(full_mbars + stage, _TX_BYTES_PER_BLK)
                            for p in cutlass.range_constexpr(_N_PATCHES):
                                pi = base_p + p
                                py_v = s_bd_y[pi] if pi < n_bd_p else cutlass.Int32(0)
                                px_v = s_bd_x[pi] if pi < n_bd_p else cutlass.Int32(0)
                                gk_tile = cute.local_tile(
                                    cute.domain_offset((pt_base + kt_b, py_v, px_v, 0), tma_k_tensor),
                                    (1, 4, 4, _D),
                                    (0, 0, 0, 0),
                                )
                                gv_tile = cute.local_tile(
                                    cute.domain_offset((pt_base + kt_b, py_v, px_v, 0), tma_v_tensor),
                                    (1, 4, 4, _D),
                                    (0, 0, 0, 0),
                                )
                                tks, tkg = cpasync.tma_partition(
                                    tma_k_atom,
                                    0,
                                    cute.make_layout(1),
                                    cute.group_modes(sk_p[(None, None, None, None, p, stage)], 0, 4),
                                    cute.group_modes(gk_tile, 0, 4),
                                )
                                tvs, tvg = cpasync.tma_partition(
                                    tma_v_atom,
                                    0,
                                    cute.make_layout(1),
                                    cute.group_modes(sv_p[(None, None, None, None, p, stage)], 0, 4),
                                    cute.group_modes(gv_tile, 0, 4),
                                )
                                cute.copy(tma_k_atom, tkg, tks, tma_bar_ptr=full_mbars + stage)
                                cute.copy(tma_v_atom, tvg, tvs, tma_bar_ptr=full_mbars + stage)
                            stage = stage + 1
                            if stage == stages:
                                stage = cutlass.Int32(0)
                                ep_phase = ep_phase ^ 1
            else:
                cute.arch.setmaxregister_increase(232)
                b_idx = bidy // num_heads
                h_idx = bidy - b_idx * num_heads
                b64 = cutlass.Int64(b_idx)
                h64 = cutlass.Int64(h_idx)

                s_qb64 = cutlass.Int64(stride_qb)
                s_qh64 = cutlass.Int64(stride_qh)
                s_qn64 = cutlass.Int64(stride_qn)
                s_gb64 = cutlass.Int64(stride_gb)
                s_gh64 = cutlass.Int64(stride_gh)
                s_ggy64 = cutlass.Int64(stride_ggy)
                s_ggx64 = cutlass.Int64(stride_ggx)
                s_gr64 = cutlass.Int64(stride_gr)
                s_ob64 = cutlass.Int64(stride_ob)
                s_oh64 = cutlass.Int64(stride_oh)
                s_on64 = cutlass.Int64(stride_on)

                q_bh_bytes = (b64 * s_qb64 + h64 * s_qh64) * cutlass.Int64(2)
                g_bh_bytes = (b64 * s_gb64 + h64 * s_gh64) * cutlass.Int64(2)
                o_bh_bytes = (b64 * s_ob64 + h64 * s_oh64) * cutlass.Int64(2)

                q_rot_i64 = pq_rot + q_bh_bytes
                k_reg_i64 = pk_reg + g_bh_bytes
                v_reg_i64 = pv_reg + g_bh_bytes
                out_i64 = pout + o_bh_bytes

                l8 = cute.make_layout((1, 8), stride=(8, 1))
                l8_cp = cute.make_layout((8, 1), stride=(1, 8))
                l2 = cute.make_layout((1, 2), stride=(2, 1))
                r_zero8 = cute.make_rmem_tensor(l8, dt)
                r_zero8.fill(dt(0))
                g2s_atom = cute.make_copy_atom(
                    cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS), dt, num_bits_per_copy=128
                )
                sq_rot_flat = cute.zipped_divide(sq_rot, (1, 8, 1))
                s_reg_k_flat = cute.zipped_divide(s_reg_k, (1, 8, 1))
                s_reg_v_flat = cute.zipped_divide(s_reg_v, (8, 1, 1))

                # Async 128-bit cp.async for q_rot only (reused directly for Exact-RoPE registers).
                for it in cutlass.range_constexpr(4):
                    idx = cutlass.Int32(tidx) + it * 256
                    r = idx // 8
                    c = idx - r * 8
                    w_idx = r // _MMA_M
                    r_loc = r - w_idx * _MMA_M
                    qt = tb * bt + (r // bhbw)
                    sp = r - (r // bhbw) * bhbw
                    qy = ty * bh + (sp // bw)
                    qx = tx * bw + (sp - (sp // bw) * bw)
                    dst_qp = sq_rot_flat[(None, None, None), (r_loc, c, w_idx)]
                    if r < valid_rows and qt < t_lat and qy < h_lat and qx < w_lat:
                        q_off = (
                            cutlass.Int64(qt * hw + qy * w_lat + qx) * s_qn64 + cutlass.Int64(c * 8)
                        ) * cutlass.Int64(2)
                        cute.copy(
                            g2s_atom,
                            cute.make_tensor(
                                cute.make_ptr(dt, q_rot_i64 + q_off, cute.AddressSpace.gmem, assumed_align=16), l8_cp
                            ),
                            cute.make_tensor(dst_qp.iterator, l8_cp),
                        )
                    else:
                        cute.autovec_copy(r_zero8, cute.make_tensor(dst_qp.iterator, l8))
                cute.arch.cp_async_commit_group()

                # Direct 128-bit load of all CTA bounding-box anchors into s_reg_k / s_reg_v.
                r_tmp = cute.make_rmem_tensor(l8, dt)
                tot_reg_v8 = ny_anc_cta * nx_anc_cta * n_reg * 8
                for it in cutlass.range_constexpr(2):
                    idx = cutlass.Int32(tidx) + it * 256
                    rk = idx // 8
                    c = idx - rk * 8
                    dv_r = s_reg_v_flat[(None, None, None), (c, rk, 0)]
                    if idx < tot_reg_v8:
                        slot = rk // n_reg
                        rr = rk - slot * n_reg
                        dy_s = slot // nx_anc_cta
                        dx_s = slot - dy_s * nx_anc_cta
                        ay = gy_lo_cta + dy_s
                        ax = gx_lo_cta + dx_s
                        off = (
                            cutlass.Int64(ay) * s_ggy64
                            + cutlass.Int64(ax) * s_ggx64
                            + cutlass.Int64(rr) * s_gr64
                            + cutlass.Int64(c * 8)
                        ) * cutlass.Int64(2)
                        dk_r = s_reg_k_flat[(None, None, None), (rk, c, 0)]
                        cute.autovec_copy(
                            cute.make_tensor(
                                cute.make_ptr(dt, k_reg_i64 + off, cute.AddressSpace.gmem, assumed_align=16), l8
                            ),
                            r_tmp,
                        )
                        cute.autovec_copy(r_tmp, cute.make_tensor(dk_r.iterator, l8))
                        cute.autovec_copy(
                            cute.make_tensor(
                                cute.make_ptr(dt, v_reg_i64 + off, cute.AddressSpace.gmem, assumed_align=16), l8
                            ),
                            r_tmp,
                        )
                        cute.autovec_copy(r_tmp, cute.make_tensor(dv_r.iterator, l8))
                    else:
                        cute.autovec_copy(r_zero8, cute.make_tensor(dv_r.iterator, l8))

                cute.arch.cp_async_wait_group(0)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier(barrier_id=5, number_of_threads=256)

                thr_qk = qk_mma.get_slice(0)
                thr_pv = pv_mma.get_slice(0)
                thr_qkr = qk_reg_mma.get_slice(0)
                thr_pvr = pv_reg_mma.get_slice(0)
                tsr_q = thr_qk.make_fragment_A(thr_qk.partition_A(sq_rot))[(None, None, None, wg)]
                tsr_qr = thr_qkr.make_fragment_A(thr_qkr.partition_A(sq_rot))[(None, None, None, wg)]
                tsr_reg_k = thr_qkr.make_fragment_B(thr_qkr.partition_B(s_reg_k))[(None, None, None, 0)]
                tor_reg_v = thr_pvr.make_fragment_B(thr_pvr.partition_B(s_reg_v))[(None, None, None, 0)]
                tsr_k_all = thr_qk.make_fragment_B(thr_qk.partition_B(sk))
                tor_v_all = thr_pv.make_fragment_B(thr_pv.partition_B(sv))

                acc_s = thr_qk.make_fragment_C(thr_qk.partition_shape_C((_MMA_M, _BN)))
                acc_sr = thr_qkr.make_fragment_C(thr_qkr.partition_shape_C((_MMA_M, 64)))
                acc_o = thr_pv.make_fragment_C(thr_pv.partition_shape_C((_MMA_M, _D)))
                rp0 = thr_pv.make_fragment_A(thr_pv.partition_shape_A((_MMA_M, _BN)))
                rp1 = thr_pv.make_fragment_A(thr_pv.partition_shape_A((_MMA_M, _BN)))
                rpr = thr_pvr.make_fragment_A(thr_pvr.partition_shape_A((_MMA_M, 64)))
                m_i = cute.make_rmem_tensor(cute.make_layout((2,)), f32)
                l_i = cute.make_rmem_tensor(cute.make_layout((2,)), f32)
                corr_v = cute.make_rmem_tensor(cute.make_layout((2,)), f32)

                r0 = wg * _MMA_M + 16 * warp + (lane // 4)
                r1 = r0 + 8
                warp_live = (wg * _MMA_M + 16 * warp < valid_rows) and (
                    (tb * bt + (wg * _MMA_M + 16 * warp) // bhbw) < t_lat
                )
                sp0 = r0 - (r0 // bhbw) * bhbw
                sp1 = r1 - (r1 // bhbw) * bhbw
                qy0 = ty * bh + (sp0 // bw)
                qx0 = tx * bw + (sp0 - (sp0 // bw) * bw)
                qy1 = ty * bh + (sp1 // bw)
                qx1 = tx * bw + (sp1 - (sp1 // bw) * bw)

                ly0_0, ly1_0, wy0_0, wy1_0 = _compute_anchor_1d(
                    cutlass.min(qy0, h_lat - 1), gy_t, gy_lo_cta, ny_anc_cta, gh, self.bilinear
                )
                lx0_0, lx1_0, wx0_0, wx1_0 = _compute_anchor_1d(
                    cutlass.min(qx0, w_lat - 1), gx_t, gx_lo_cta, nx_anc_cta, gw, self.bilinear
                )
                ly0_1, ly1_1, wy0_1, wy1_1 = _compute_anchor_1d(
                    cutlass.min(qy1, h_lat - 1), gy_t, gy_lo_cta, ny_anc_cta, gh, self.bilinear
                )
                lx0_1, lx1_1, wx0_1, wx1_1 = _compute_anchor_1d(
                    cutlass.min(qx1, w_lat - 1), gx_t, gx_lo_cta, nx_anc_cta, gw, self.bilinear
                )

                warpgroup.fence()
                qk_reg_mma.set(warpgroup.Field.ACCUMULATE, False)
                cute.gemm(qk_reg_mma, acc_sr, tsr_qr, tsr_reg_k, acc_sr)
                warpgroup.commit_group()
                warpgroup.wait_group(0)
                _soft_init_reg_64_exact_4anc(
                    acc_sr,
                    rpr,
                    m_i,
                    l_i,
                    slog2,
                    inv_slog2,
                    dt,
                    n_reg,
                    cbase,
                    nx_anc_cta,
                    ly0_0,
                    ly1_0,
                    wy0_0,
                    wy1_0,
                    lx0_0,
                    lx1_0,
                    wx0_0,
                    wx1_0,
                    ly0_1,
                    ly1_1,
                    wy0_1,
                    wy1_1,
                    lx0_1,
                    lx1_1,
                    wx0_1,
                    wx1_1,
                )
                warpgroup.fence()
                pv_reg_mma.set(warpgroup.Field.ACCUMULATE, False)
                cute.gemm(pv_reg_mma, acc_o, rpr, tor_reg_v, acc_o)
                warpgroup.commit_group()

                y0_0 = cutlass.min(cutlass.max(qy0 - half_lo, 0), max_y0)
                x0_0 = cutlass.min(cutlass.max(qx0 - half_lo, 0), max_x0)
                y1_0 = cutlass.min(y0_0 + win_w, h_lat)
                x1_0 = cutlass.min(x0_0 + win_w, w_lat)
                y0_1 = cutlass.min(cutlass.max(qy1 - half_lo, 0), max_y0)
                x0_1 = cutlass.min(cutlass.max(qx1 - half_lo, 0), max_x0)
                y1_1 = cutlass.min(y0_1 + win_w, h_lat)
                x1_1 = cutlass.min(x0_1 + win_w, w_lat)

                l4 = lane % 4
                dy_lo = l4 // 2
                dy_hi = dy_lo + 2
                dx0 = (l4 - dy_lo * 2) * 2
                dx1 = dx0 + 1

                stage = cutlass.Int32(0)
                fp_phase = cutlass.Int32(0)
                has_prev = cutlass.Int32(0)
                prev_stage = cutlass.Int32(0)
                rp_sel = cutlass.Int32(0)

                warpgroup.wait_group(0)

                # --- Phase 1: Full Unmasked Interior ---
                for _ in range(n_in_full):
                    cute.arch.mbarrier_wait(full_mbars + stage, fp_phase)
                    warpgroup.fence()
                    qk_mma.set(warpgroup.Field.ACCUMULATE, False)
                    cute.gemm(qk_mma, acc_s, tsr_q, tsr_k_all[(None, None, None, stage)], acc_s)
                    warpgroup.commit_group()
                    if has_prev != 0:
                        if warp_live:
                            _rescale_acc_o(acc_o, corr_v)
                        warpgroup.fence()
                        pv_mma.set(warpgroup.Field.ACCUMULATE, True)
                        if rp_sel == 0:
                            cute.gemm(pv_mma, acc_o, rp0, tor_v_all[(None, None, None, prev_stage)], acc_o)
                        else:
                            cute.gemm(pv_mma, acc_o, rp1, tor_v_all[(None, None, None, prev_stage)], acc_o)
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        if warp_live:
                            if rp_sel == 0:
                                _soft_phase_a_unmasked_128_ffma(acc_s, rp1, m_i, l_i, corr_v, slog2, dt)
                            else:
                                _soft_phase_a_unmasked_128_ffma(acc_s, rp0, m_i, l_i, corr_v, slog2, dt)
                        warpgroup.wait_group(0)
                        if lane == 0:
                            cute.arch.mbarrier_arrive(empty_mbars + prev_stage)
                        rp_sel = rp_sel ^ 1
                    else:
                        warpgroup.wait_group(0)
                        if warp_live:
                            _soft_phase_a_unmasked_128_ffma(acc_s, rp0, m_i, l_i, corr_v, slog2, dt)
                        rp_sel = cutlass.Int32(0)
                        has_prev = cutlass.Int32(1)
                    prev_stage = stage
                    stage = stage + 1
                    if stage == stages:
                        stage = cutlass.Int32(0)
                        fp_phase = fp_phase ^ 1

                # --- Optional 1 Interior Tail ---
                if rem_in > 0:
                    tmsk = (cutlass.Int32(1) << (4 * rem_in)) - cutlass.Int32(1)
                    cute.arch.mbarrier_wait(full_mbars + stage, fp_phase)
                    warpgroup.fence()
                    qk_mma.set(warpgroup.Field.ACCUMULATE, False)
                    cute.gemm(qk_mma, acc_s, tsr_q, tsr_k_all[(None, None, None, stage)], acc_s)
                    warpgroup.commit_group()
                    if has_prev != 0:
                        if warp_live:
                            _rescale_acc_o(acc_o, corr_v)
                        warpgroup.fence()
                        pv_mma.set(warpgroup.Field.ACCUMULATE, True)
                        if rp_sel == 0:
                            cute.gemm(pv_mma, acc_o, rp0, tor_v_all[(None, None, None, prev_stage)], acc_o)
                        else:
                            cute.gemm(pv_mma, acc_o, rp1, tor_v_all[(None, None, None, prev_stage)], acc_o)
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        if warp_live:
                            if rp_sel == 0:
                                _soft_phase_a_bitmask_128_ffma(acc_s, rp1, m_i, l_i, corr_v, tmsk, tmsk, slog2, dt)
                            else:
                                _soft_phase_a_bitmask_128_ffma(acc_s, rp0, m_i, l_i, corr_v, tmsk, tmsk, slog2, dt)
                        warpgroup.wait_group(0)
                        if lane == 0:
                            cute.arch.mbarrier_arrive(empty_mbars + prev_stage)
                        rp_sel = rp_sel ^ 1
                    else:
                        warpgroup.wait_group(0)
                        if warp_live:
                            _soft_phase_a_bitmask_128_ffma(acc_s, rp0, m_i, l_i, corr_v, tmsk, tmsk, slog2, dt)
                        rp_sel = cutlass.Int32(0)
                        has_prev = cutlass.Int32(1)
                    prev_stage = stage
                    stage = stage + 1
                    if stage == stages:
                        stage = cutlass.Int32(0)
                        fp_phase = fp_phase ^ 1

                # --- Phase 2: Border Chunks ---
                for ch in range(n_bd_chunks):
                    base_p = ch * _N_PATCHES
                    msk0 = _build_chunk_mask(
                        s_bd_y, s_bd_x, base_p, n_bd_p, y0_0, y1_0, x0_0, x1_0, dy_lo, dy_hi, dx0, dx1
                    )
                    msk1 = _build_chunk_mask(
                        s_bd_y, s_bd_x, base_p, n_bd_p, y0_1, y1_1, x0_1, x1_1, dy_lo, dy_hi, dx0, dx1
                    )
                    for _ in range(t_lat):
                        cute.arch.mbarrier_wait(full_mbars + stage, fp_phase)
                        warpgroup.fence()
                        qk_mma.set(warpgroup.Field.ACCUMULATE, False)
                        cute.gemm(qk_mma, acc_s, tsr_q, tsr_k_all[(None, None, None, stage)], acc_s)
                        warpgroup.commit_group()
                        if has_prev != 0:
                            if warp_live:
                                _rescale_acc_o(acc_o, corr_v)
                            warpgroup.fence()
                            pv_mma.set(warpgroup.Field.ACCUMULATE, True)
                            if rp_sel == 0:
                                cute.gemm(pv_mma, acc_o, rp0, tor_v_all[(None, None, None, prev_stage)], acc_o)
                            else:
                                cute.gemm(pv_mma, acc_o, rp1, tor_v_all[(None, None, None, prev_stage)], acc_o)
                            warpgroup.commit_group()
                            warpgroup.wait_group(1)
                            if warp_live:
                                if rp_sel == 0:
                                    _soft_phase_a_bitmask_128_ffma(acc_s, rp1, m_i, l_i, corr_v, msk0, msk1, slog2, dt)
                                else:
                                    _soft_phase_a_bitmask_128_ffma(acc_s, rp0, m_i, l_i, corr_v, msk0, msk1, slog2, dt)
                            warpgroup.wait_group(0)
                            if lane == 0:
                                cute.arch.mbarrier_arrive(empty_mbars + prev_stage)
                            rp_sel = rp_sel ^ 1
                        else:
                            warpgroup.wait_group(0)
                            if warp_live:
                                _soft_phase_a_bitmask_128_ffma(acc_s, rp0, m_i, l_i, corr_v, msk0, msk1, slog2, dt)
                            rp_sel = cutlass.Int32(0)
                            has_prev = cutlass.Int32(1)
                        prev_stage = stage
                        stage = stage + 1
                        if stage == stages:
                            stage = cutlass.Int32(0)
                            fp_phase = fp_phase ^ 1

                # Drain final pending pv_mma
                if has_prev != 0:
                    if warp_live:
                        _rescale_acc_o(acc_o, corr_v)
                    warpgroup.fence()
                    pv_mma.set(warpgroup.Field.ACCUMULATE, True)
                    if rp_sel == 0:
                        cute.gemm(pv_mma, acc_o, rp0, tor_v_all[(None, None, None, prev_stage)], acc_o)
                    else:
                        cute.gemm(pv_mma, acc_o, rp1, tor_v_all[(None, None, None, prev_stage)], acc_o)
                    warpgroup.commit_group()
                    warpgroup.wait_group(0)

                # --- Packed 32-bit SMEM Epilogue (reuse sq_rot after consumer sync) ---
                cute.arch.barrier(barrier_id=5, number_of_threads=256)
                for i in cutlass.range_constexpr(2):
                    l_i[i] = cute.arch.warp_reduction_sum(l_i[i], threads_in_group=4)
                sq_ep_flat = cute.zipped_divide(sq_rot, (1, 2, 1))
                r_pair = cute.make_rmem_tensor(l2, dt)
                if warp_live:
                    for i in cutlass.range_constexpr(2):
                        inv = cute.arch.rcp_approx(cute.arch.fmax(l_i[i], f32(1.0e-30)))
                        rr = 16 * warp + (lane // 4) + 8 * i
                        for jj in cutlass.range_constexpr(_D // 8):
                            e = 4 * jj + 2 * i
                            c2 = 4 * jj + (lane % 4)
                            r_pair[0, 0] = (acc_o[e] * inv).to(dt)
                            r_pair[0, 1] = (acc_o[e + 1] * inv).to(dt)
                            ep_dst = sq_ep_flat[(None, None, None), (rr, c2, wg)]
                            cute.autovec_copy(r_pair, cute.make_tensor(ep_dst.iterator, l2))
                cute.arch.barrier(barrier_id=5, number_of_threads=256)

                for it in cutlass.range_constexpr(4):
                    idx = cutlass.Int32(tidx) + it * 256
                    r = idx // 8
                    c = idx - r * 8
                    w_idx = r // _MMA_M
                    r_loc = r - w_idx * _MMA_M
                    qt = tb * bt + (r // bhbw)
                    sp = r - (r // bhbw) * bhbw
                    qy = ty * bh + (sp // bw)
                    qx = tx * bw + (sp - (sp // bw) * bw)
                    if r < valid_rows and qt < t_lat and qy < h_lat and qx < w_lat:
                        qi = qt * hw + qy * w_lat + qx
                        ep_src = sq_rot_flat[(None, None, None), (r_loc, c, w_idx)]
                        cute.autovec_copy(cute.make_tensor(ep_src.iterator, l8), r_tmp)
                        ep_ptr = cute.make_ptr(
                            dt,
                            out_i64 + (cutlass.Int64(qi) * s_on64 + cutlass.Int64(c * 8)) * cutlass.Int64(2),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        )
                        cute.autovec_copy(r_tmp, cute.make_tensor(ep_ptr, l8))

    _COMPILED_CACHE: dict[tuple[Any, ...], Any] = {}
    _STREAM_CACHE: dict[int, Any] = {}

    def _get_cu_stream(device: torch.device) -> Any:
        handle = int(torch.cuda.current_stream(device).cuda_stream)
        s = _STREAM_CACHE.get(handle)
        if s is None:
            s = _cuda_drv.CUstream(handle)
            _STREAM_CACHE[handle] = s
        return s

    def _select_sm90_tile(t_lat: int) -> tuple[int, int, int]:
        """Select Hopper-tuned ``(bh, bw, stages)`` maximizing M-efficiency for ``t_lat``."""
        if t_lat == 5:
            return (5, 5, 3)
        if t_lat == 6:
            return (4, 5, 4)
        return (4, 4, 4)

    def _can_run_sm90(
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
    ) -> tuple[int, int, int] | None:
        # 2D single-frame chunks (t_lat == 1) have only 2 K-blocks and run faster on Triton 8x8.
        if t_lat <= 1 or h_lat < 1 or w_lat < 1 or win_w != _SUPPORTED_WIN_W:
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

        gh, gw, n_reg = kr_grid.shape[2], kr_grid.shape[3], kr_grid.shape[4]
        # Bounding box covers at most min(gh, 3) x min(gw, 3) anchors for bh/bw <= 5 and grid_stride >= 5.
        if n_reg <= 0 or min(gh, 3) * min(gw, 3) * n_reg > 64:
            return None
        return _select_sm90_tile(t_lat)

    def _launch_sm90(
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
        cfg = _can_run_sm90(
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

        bh, bw, stages = cfg
        bsz, num_heads, _n_p, dim = kp_rot.shape
        gh, gw, n_reg = kr_grid.shape[2], kr_grid.shape[3], kr_grid.shape[4]
        bt = (2 * _MMA_M) // (bh * bw)
        dt = cutlass.Float16 if qp_rot.dtype == torch.float16 else cutlass.BFloat16

        gk_4d = kp_rot.view(bsz * num_heads * t_lat, h_lat, w_lat, dim)
        gv_4d = vp.view(bsz * num_heads * t_lat, h_lat, w_lat, dim)
        k_dl = from_dlpack(gk_4d, assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=3)
        v_dl = from_dlpack(gv_4d, assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(leading_dim=3)
        stream = _get_cu_stream(qp_rot.device)

        key = (dt, bh, bw, win_w, n_reg, bilinear, stages)
        fn = _COMPILED_CACHE.get(key)
        if fn is None:
            obj = _Win3DCuteSm90Kernel(
                dtype=dt,
                bh=bh,
                bw=bw,
                win_w=win_w,
                n_reg=n_reg,
                bilinear=bilinear,
                stages=stages,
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


def supports_cuda_sm90_cute(device: torch.device) -> bool:
    """Return True when ``device`` is SM90 CUDA and CuTe DSL is available."""
    return HAS_SM90_CUTE_DSL and _is_sm90_cuda_device(device)


def win3d_sm90_cute_forward(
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
    """Execute the SM90 CuTe DSL WGMMA+4D-TMA backend, returning ``None`` to fall through."""
    if not HAS_SM90_CUTE_DSL:
        return None
    out = torch.empty_like(qp_rot)
    ok = _launch_sm90(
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


def win3d_sm90_cute_forward_into(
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
    if not HAS_SM90_CUTE_DSL or out_bnhd.ndim != 4:
        return False
    return _launch_sm90(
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
    "HAS_SM90_CUTE_DSL",
    "supports_cuda_sm90_cute",
    "win3d_sm90_cute_forward",
    "win3d_sm90_cute_forward_into",
]
