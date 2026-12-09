# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU unit tests for MiniMax-H3 opt-in WinVAE decoder."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm_omni.diffusion.models.minimax_h3.image_vae import resolve_h3_image_winvae_config
from vllm_omni.diffusion.models.minimax_h3.vae import _resolve_winvae_config
from vllm_omni.diffusion.models.minimax_h3.winvae import attention as winvae_attention
from vllm_omni.diffusion.models.minimax_h3.winvae.attention import (
    PYTORCH_FALLBACK_BACKEND,
    Win3DAttentionBackend,
    _win3d_clamped_gridreg_tiled_fallback,
    has_accelerated_win3d_attention_backend,
    resolve_win3d_attention_backend,
    win3d_clamped_gridreg_attn_into,
)
from vllm_omni.diffusion.models.minimax_h3.winvae.deblock import deblock_patch_edges_2d
from vllm_omni.diffusion.models.minimax_h3.winvae.decoder import (
    WinVAEConfig,
    _validate_vit3d_decoder_contract,
    _WinVAERunner,
    build_grid_anchors,
    compute_split_halo_grid_2d,
    compute_split_halo_slices,
    install_h3_winvae,
    merge_split_halo_grid_2d,
    merge_split_halo_strips,
    win3d_clamped_gridreg_op,
    win3d_clamped_gridreg_reference,
)
from vllm_omni.diffusion.models.minimax_h3.winvae.image_decoder import (
    _validate_vit2d_decoder_contract,
    _WinVAEImageRunner,
    install_h3_image_winvae,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _DummyAttention(nn.Module):
    def __init__(self, heads: int = 2, dim_head: int = 64) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        dim = heads * dim_head
        self.to_qkv = nn.Linear(dim, 3 * dim)
        self.to_out = nn.Linear(dim, dim)
        self.norm_q = nn.RMSNorm(dim_head, elementwise_affine=False)
        self.norm_k = nn.RMSNorm(dim_head, elementwise_affine=False)


class _DummyBlock(nn.Module):
    def __init__(self, heads: int = 2, dim_head: int = 64) -> None:
        super().__init__()
        dim = heads * dim_head
        self.norm1 = nn.RMSNorm(dim)
        self.attn = _DummyAttention(heads=heads, dim_head=dim_head)
        self.use_scale = True
        self.scale1 = nn.Parameter(torch.ones(dim))
        self.norm2 = nn.RMSNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim))
        self.scale2 = nn.Parameter(torch.ones(dim))


class _DummyViT3DDecoder(nn.Module):
    def __init__(self, *, t_causal: bool = False, dim_head: int = 64, num_reg: int = 4) -> None:
        super().__init__()
        heads = 2
        dim = heads * dim_head
        self.config = SimpleNamespace(patch_size=16, patch_size_t=4)
        self.t_causal = t_causal
        self.spatial_parallel = False
        self.num_register_tokens = num_reg
        self.register_tokens = nn.Parameter(torch.zeros(1, num_reg, dim))
        self.x_embedder = nn.Linear(4, dim)
        self.transformer_blocks = nn.ModuleList([_DummyBlock(heads=heads, dim_head=dim_head)])
        self.norm_out = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, 3 * 4 * 16 * 16)

    def pos_embed(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = ids.shape
        cos = torch.ones(batch_size, seq_len, 1, 48, device=ids.device, dtype=torch.float32)
        sin = torch.zeros(batch_size, seq_len, 1, 48, device=ids.device, dtype=torch.float32)
        return cos, sin


class _DummyKLVAE(nn.Module):
    def __init__(self, *, use_vit_decoder: bool = True, t_causal: bool = False, dim_head: int = 64) -> None:
        super().__init__()
        self.use_vit_decoder = use_vit_decoder
        self.vae_ratio = 16
        self.parallel_tiling = False
        self.post_quant_conv = nn.Conv3d(4, 4, 1)
        self.decoder = _DummyViT3DDecoder(t_causal=t_causal, dim_head=dim_head)
        self.reference_calls = 0

    def tiled_decode(self, z: torch.Tensor) -> torch.Tensor:
        self.reference_calls += 1
        return torch.zeros(1, 3, z.shape[2] * 4, z.shape[3] * 16, z.shape[4] * 16, dtype=z.dtype)


def test_build_grid_anchors_coverage_and_bounds():
    ys, xs, gy, gx = build_grid_anchors(45, 80, grid_stride=16, tile_lat=16)
    assert ys[0] == 0 and ys[-1] == 45 - 16
    assert xs[0] == 0 and xs[-1] == 80 - 16
    assert len(ys) == 3 and len(xs) == 5
    assert gy.shape == (3,) and gx.shape == (5,)
    assert float(gy[0]) == pytest.approx(7.5)
    assert float(gx[-1]) == pytest.approx(71.5)

    # Small shapes fit into a single anchor box starting at 0.
    ys_s, xs_s, gy_s, gx_s = build_grid_anchors(12, 16, grid_stride=16, tile_lat=16)
    assert ys_s == [0] and xs_s == [0]
    assert float(gy_s[0]) == pytest.approx(5.5)
    assert float(gx_s[0]) == pytest.approx(7.5)


def test_config_validation_and_resolution(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_H3_WINVAE", raising=False)
    monkeypatch.delenv("VLLM_OMNI_H3_WINVAE_GRID_STRIDE", raising=False)
    monkeypatch.delenv("VLLM_OMNI_H3_WINVAE_HALO_LAT", raising=False)
    monkeypatch.delenv("VLLM_OMNI_H3_WINVAE_DEBLOCK_16PX", raising=False)
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.vae.get_current_diffusion_config_or_none",
        lambda: None,
    )
    assert _resolve_winvae_config() is None

    monkeypatch.setenv("VLLM_OMNI_H3_WINVAE", "1")
    monkeypatch.setenv("VLLM_OMNI_H3_WINVAE_GRID_STRIDE", "8")
    monkeypatch.setenv("VLLM_OMNI_H3_WINVAE_HALO_LAT", "6")
    monkeypatch.setenv("VLLM_OMNI_H3_WINVAE_DEBLOCK_16PX", "0")
    cfg = _resolve_winvae_config()
    assert cfg == WinVAEConfig(grid_stride=8, halo_lat=6, deblock_16px=False)

    # additional_config takes precedence and rejects non-bool / non-int values.
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.vae.get_current_diffusion_config_or_none",
        lambda: SimpleNamespace(additional_config={"video_vae_winvae": False}),
    )
    assert _resolve_winvae_config() is None

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.vae.get_current_diffusion_config_or_none",
        lambda: SimpleNamespace(
            additional_config={
                "video_vae_winvae": True,
                "video_vae_winvae_halo_lat": 8,
                "video_vae_winvae_deblock_16px": True,
            }
        ),
    )
    assert _resolve_winvae_config() == WinVAEConfig(grid_stride=8, halo_lat=8, deblock_16px=True)

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.vae.get_current_diffusion_config_or_none",
        lambda: SimpleNamespace(additional_config={"video_vae_winvae": "yes"}),
    )
    with pytest.raises(ValueError, match="must be a boolean"):
        _resolve_winvae_config()

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.vae.get_current_diffusion_config_or_none",
        lambda: SimpleNamespace(additional_config={"video_vae_winvae": True, "video_vae_winvae_halo_lat": True}),
    )
    with pytest.raises(ValueError, match="must be an int"):
        _resolve_winvae_config()

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.vae.get_current_diffusion_config_or_none",
        lambda: SimpleNamespace(additional_config={"video_vae_winvae": True, "video_vae_winvae_deblock_16px": "yes"}),
    )
    with pytest.raises(ValueError, match="must be a boolean"):
        _resolve_winvae_config()

    with pytest.raises(ValueError, match="even integer"):
        WinVAEConfig(halo_lat=3)


def test_contract_validation_and_cpu_installer_rejection():
    valid = _DummyKLVAE()
    assert _validate_vit3d_decoder_contract(valid)
    assert not _validate_vit3d_decoder_contract(_DummyKLVAE(use_vit_decoder=False))
    assert not _validate_vit3d_decoder_contract(_DummyKLVAE(t_causal=True))
    assert not _validate_vit3d_decoder_contract(_DummyKLVAE(dim_head=32))
    # CPU target must decline installation cleanly.
    assert install_h3_winvae(valid, device=torch.device("cpu")) is False
    assert not getattr(valid, "_omni_h3_winvae_installed", False)


def test_runner_falls_back_on_small_or_cpu_latents():
    klvae = _DummyKLVAE().eval()
    runner = _WinVAERunner(klvae, klvae.tiled_decode, WinVAEConfig(), compile_blocks=False)
    z_small = torch.randn(1, 4, 2, 16, 16)
    out = runner.decode(z_small)
    assert klvae.reference_calls == 1
    assert out.shape == (1, 3, 8, 256, 256)


@pytest.mark.parametrize(("h_lat", "w_lat"), [(48, 84), (84, 48), (16, 16)])
def test_exact_anchor_rope_identity(h_lat: int, w_lat: int):
    klvae = _DummyKLVAE().eval()
    recorded_ids: list[torch.Tensor] = []
    orig_pos_embed = klvae.decoder.pos_embed

    def _recording_pos_embed(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        recorded_ids.append(ids.detach().clone())
        return orig_pos_embed(ids)

    klvae.decoder.pos_embed = _recording_pos_embed
    runner = _WinVAERunner(
        klvae,
        klvae.tiled_decode,
        WinVAEConfig(grid_stride=12, window_size=16),
        compile_blocks=False,
    )
    geom = runner._get_geometry(t_lat=2, h_lat=h_lat, w_lat=w_lat, device=torch.device("cpu"))
    assert len(recorded_ids) == 3
    ids_full, ids_anc, ids_tile = recorded_ids

    ys, xs, _, _ = build_grid_anchors(h_lat, w_lat, grid_stride=12, tile_lat=16)
    gh, gw = geom["gh"], geom["gw"]
    tile_h, tile_w = min(16, h_lat), min(16, w_lat)
    cy_full = ids_full.reshape(2, h_lat, w_lat, 3)[0, :, 0, 1]
    cx_full = ids_full.reshape(2, h_lat, w_lat, 3)[0, 0, :, 2]
    anc = ids_anc.reshape(gh, gw, 3)
    cy_tile = ids_tile.reshape(2, tile_h, tile_w, 3)[0, :, 0, 1]
    cx_tile = ids_tile.reshape(2, tile_h, tile_w, 3)[0, 0, :, 2]

    # Temporal coordinate of anchors must be 0; spatial relative coordinate must match official tile RoPE exactly.
    assert torch.allclose(anc[..., 0], torch.zeros_like(anc[..., 0]), atol=1e-7)
    for i, y0 in enumerate(ys):
        assert torch.allclose(cy_full[y0 : y0 + tile_h] - anc[i, 0, 1], cy_tile, atol=1e-6)
    for j, x0 in enumerate(xs):
        assert torch.allclose(cx_full[x0 : x0 + tile_w] - anc[0, j, 2], cx_tile, atol=1e-6)


def test_cpu_custom_op_matches_reference():
    torch.manual_seed(0)
    t_lat, h_lat, w_lat, heads, dim = 2, 10, 12, 2, 64
    n_p = t_lat * h_lat * w_lat
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=8, tile_lat=8)
    gh, gw = len(gy), len(gx)
    qp_rot = torch.randn(1, heads, n_p, dim, dtype=torch.float32)
    kp_rot = torch.randn(1, heads, n_p, dim, dtype=torch.float32)
    vp = torch.randn(1, heads, n_p, dim, dtype=torch.float32)
    kr_grid = torch.randn(1, heads, gh, gw, 5, dim, dtype=torch.float32)
    vr_grid = torch.randn(1, heads, gh, gw, 5, dim, dtype=torch.float32)

    out_op = win3d_clamped_gridreg_op(qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx, t_lat, h_lat, w_lat, 8, True)
    out_ref = win3d_clamped_gridreg_reference(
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
        win_w=8,
        bilinear=True,
    )
    assert torch.allclose(out_op, out_ref, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    ("w_lat", "world_size", "halo_lat"),
    [(80, 2, 4), (80, 2, 8), (120, 2, 8), (81, 2, 4), (84, 4, 4), (120, 4, 8)],
)
def test_split_halo_slices_and_merge_exact_width(w_lat: int, world_size: int, halo_lat: int):
    ratio = 16
    slices, strip_w, _ = compute_split_halo_slices(w_lat, world_size, halo_lat)
    assert len(slices) == world_size
    assert slices[0][0] == 0
    assert slices[-1][1] == w_lat
    for start, end in slices:
        assert end - start == strip_w
    for (_, end_prev), (start_next, _) in zip(slices[:-1], slices[1:]):
        assert end_prev - start_next >= halo_lat

    # Linear ramp across full pixel width should reconstruct identically after feather blending.
    full = torch.linspace(0.0, 1.0, w_lat * ratio).view(1, 1, 1, 1, w_lat * ratio)
    strips = [full[..., s * ratio : e * ratio].clone() for s, e in slices]

    def _linear_blend(a: torch.Tensor, b: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
        w = torch.arange(extent, dtype=a.dtype) / extent
        shape = [1] * a.ndim
        shape[dim] = extent
        w = w.view(shape)
        return a * (1.0 - w) + b * w

    merged = merge_split_halo_strips(strips, slices, ratio, _linear_blend)
    assert merged.shape == full.shape
    assert torch.allclose(merged, full, atol=1e-5)


@pytest.mark.parametrize(
    ("h_lat", "w_lat", "world_size", "halo_lat", "expected_grid"),
    [
        (48, 84, 2, 4, (1, 2)),
        (84, 48, 2, 4, (2, 1)),
        (48, 84, 4, 4, (2, 2)),
        (84, 48, 4, 4, (2, 2)),
        (48, 84, 8, 4, (2, 4)),
        (84, 48, 8, 4, (4, 2)),
        (36, 64, 8, 4, (2, 4)),
        (45, 80, 8, 4, (2, 4)),
        (68, 120, 8, 4, (2, 4)),
        (48, 84, 8, 8, (2, 4)),
        (36, 64, 8, 8, (2, 4)),
        (48, 84, 6, 4, (2, 3)),
    ],
)
def test_split_halo_grid_2d_selection_and_exact_merge(
    h_lat: int,
    w_lat: int,
    world_size: int,
    halo_lat: int,
    expected_grid: tuple[int, int],
):
    ratio = 16
    grid = compute_split_halo_grid_2d(h_lat, w_lat, world_size, window_size=16, halo_lat=halo_lat)
    assert grid is not None
    ph, pw, h_slices, w_slices = grid
    assert (ph, pw) == expected_grid
    assert ph * pw == world_size
    assert h_slices[0][0] == 0 and h_slices[-1][1] == h_lat
    assert w_slices[0][0] == 0 and w_slices[-1][1] == w_lat

    strip_h = h_slices[0][1] - h_slices[0][0]
    strip_w = w_slices[0][1] - w_slices[0][0]
    assert all(e - s == strip_h for s, e in h_slices)
    assert all(e - s == strip_w for s, e in w_slices)
    if ph > 1:
        assert strip_h >= 16
        assert all(h_slices[i + 2][0] >= h_slices[i][1] for i in range(ph - 2))
    if pw > 1:
        assert strip_w >= 16
        assert all(w_slices[i + 2][0] >= w_slices[i][1] for i in range(pw - 2))

    # 2D bilinear ramp must reconstruct identically after sequential W-then-H feather blending.
    ry = torch.linspace(0.0, 1.0, h_lat * ratio).view(1, 1, 1, h_lat * ratio, 1)
    rx = torch.linspace(0.0, 2.0, w_lat * ratio).view(1, 1, 1, 1, w_lat * ratio)
    full = (ry + rx).expand(1, 1, 1, h_lat * ratio, w_lat * ratio).contiguous()
    tiles = [
        full[..., hs * ratio : he * ratio, ws * ratio : we * ratio].clone()
        for hs, he in h_slices
        for ws, we in w_slices
    ]

    def _linear_blend(a: torch.Tensor, b: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
        w = torch.arange(extent, dtype=a.dtype) / extent
        shape = [1] * a.ndim
        shape[dim] = extent
        w = w.view(shape)
        return a * (1.0 - w) + b * w

    merged = merge_split_halo_grid_2d(tiles, h_slices, w_slices, ratio, _linear_blend)
    assert merged.shape == full.shape
    assert torch.allclose(merged, full, atol=1e-5)


def test_split_halo_grid_2d_fallback_and_8rank_runner_decode(monkeypatch):
    # Tiny 32x32 latent cannot be cleanly split across 8 GPUs with window_size=16.
    assert compute_split_halo_grid_2d(32, 32, world_size=8, window_size=16, halo_lat=4) is None

    # Simulate an 8-rank runner decode on both landscape (48x84) and portrait (84x48) latents.
    klvae = _DummyKLVAE().eval()

    def _blend(a: torch.Tensor, b: torch.Tensor, extent: int, dim: int) -> torch.Tensor:
        w = torch.arange(extent, device=a.device, dtype=a.dtype) / extent
        shape = [1] * a.ndim
        shape[dim] = extent
        w = w.view(shape)
        return a * (1.0 - w) + b * w

    klvae.blend = _blend
    runner = _WinVAERunner(klvae, klvae.tiled_decode, WinVAEConfig(halo_lat=4), compile_blocks=False)

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.minimax_h3.winvae.decoder.has_accelerated_win3d_attention_backend",
        lambda _dev: True,
    )

    for h_lat, w_lat in ((48, 84), (84, 48)):
        z = torch.randn(1, 4, 1, h_lat, w_lat)
        # Synthetic pixel decode preserving exact spatial coordinates via linear ramp.
        full_y = torch.linspace(0.0, 1.0, h_lat * 16).view(1, 1, 1, h_lat * 16, 1)
        full_x = torch.linspace(0.0, 1.0, w_lat * 16).view(1, 1, 1, 1, w_lat * 16)
        full_expected = (full_y + full_x).expand(1, 3, 4, h_lat * 16, w_lat * 16).contiguous()

        grid = compute_split_halo_grid_2d(h_lat, w_lat, 8, 16, 4)
        assert grid is not None
        _, pw, h_slices, w_slices = grid

        rank_outputs: list[torch.Tensor] = []
        for rank in range(8):
            r, c = divmod(rank, pw)
            hs, he = h_slices[r]
            ws, we = w_slices[c]
            rank_outputs.append(full_expected[..., hs * 16 : he * 16, ws * 16 : we * 16].clone())

        seen_sub_shapes: list[tuple[int, ...]] = []
        monkeypatch.setattr(runner, "_parallel_state", lambda: (3, 8, object()))

        def _fake_decode_chunk(z_sub: torch.Tensor) -> torch.Tensor:
            seen_sub_shapes.append(tuple(z_sub.shape))
            return rank_outputs[3]

        def _fake_all_gather(out_list: list[torch.Tensor], local_tensor: torch.Tensor, group=None) -> None:
            for idx, tensor in enumerate(rank_outputs):
                assert out_list[idx].shape == tensor.shape == local_tensor.shape
                out_list[idx].copy_(tensor)

        monkeypatch.setattr(runner, "_decode_single_chunk", _fake_decode_chunk)
        monkeypatch.setattr(torch.distributed, "all_gather", _fake_all_gather)

        out = runner.decode(z)
        assert len(seen_sub_shapes) == 1
        assert out.shape == full_expected.shape
        assert torch.allclose(out, full_expected, atol=1e-5)


@pytest.mark.parametrize("t_lat", [1, 2])
@pytest.mark.parametrize("bilinear", [True, False])
def test_tiled_pytorch_fallback_matches_dense_reference(t_lat: int, bilinear: bool):
    torch.manual_seed(123)
    h_lat, w_lat, heads, dim = 10, 12, 2, 64
    n_p = t_lat * h_lat * w_lat
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=8, tile_lat=8)
    gh, gw = len(gy), len(gx)
    qp_rot = torch.randn(1, heads, n_p, dim, dtype=torch.float32) * 0.5
    kp_rot = torch.randn(1, heads, n_p, dim, dtype=torch.float32) * 0.5
    vp = torch.randn(1, heads, n_p, dim, dtype=torch.float32) * 0.5
    kr_grid = torch.randn(1, heads, gh, gw, 5, dim, dtype=torch.float32) * 0.5
    vr_grid = torch.randn(1, heads, gh, gw, 5, dim, dtype=torch.float32) * 0.5

    out_tiled = _win3d_clamped_gridreg_tiled_fallback(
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
        win_w=8,
        bilinear=bilinear,
    )
    out_ref = win3d_clamped_gridreg_reference(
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
        win_w=8,
        bilinear=bilinear,
    )
    assert torch.allclose(out_tiled, out_ref, atol=1e-6, rtol=1e-5)


def test_win3d_attention_backend_dispatch_and_default_fallback(monkeypatch):
    cpu = torch.device("cpu")
    assert resolve_win3d_attention_backend(cpu) is PYTORCH_FALLBACK_BACKEND
    assert not has_accelerated_win3d_attention_backend(cpu)

    torch.manual_seed(9)
    t_lat, h_lat, w_lat, heads, dim = 2, 10, 12, 2, 64
    n_p = t_lat * h_lat * w_lat
    _, _, gy, gx = build_grid_anchors(h_lat, w_lat, grid_stride=8, tile_lat=8)
    gh, gw = len(gy), len(gx)
    qp_rot = torch.randn(1, heads, n_p, dim, dtype=torch.float32)
    kp_rot = torch.randn(1, heads, n_p, dim, dtype=torch.float32)
    vp = torch.randn(1, heads, n_p, dim, dtype=torch.float32)
    kr_grid = torch.randn(1, heads, gh, gw, 5, dim, dtype=torch.float32)
    vr_grid = torch.randn(1, heads, gh, gw, 5, dim, dtype=torch.float32)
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
        win_w=8,
        bilinear=True,
    )

    # 1. A hardware backend that declines at runtime (returns None) falls through to default fallback.
    calls: list[str] = []

    def _declining_fwd(*_args):
        calls.append("declined")
        return None

    declining_backend = Win3DAttentionBackend(
        name="mock_declining_hw",
        supports=lambda dev: dev.type == "cpu",
        forward=_declining_fwd,
        forward_into=None,
        is_accelerated=True,
    )
    monkeypatch.setattr(
        winvae_attention,
        "WIN3D_ATTENTION_BACKENDS",
        (declining_backend, PYTORCH_FALLBACK_BACKEND),
    )
    assert resolve_win3d_attention_backend(cpu) is declining_backend
    assert has_accelerated_win3d_attention_backend(cpu)

    out_bnhd = torch.empty((1, n_p, heads, dim), dtype=torch.float32)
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
        win_w=8,
        bilinear=True,
    )
    assert calls == ["declined"]
    assert torch.allclose(out_bnhd, expected.transpose(1, 2), atol=1e-6, rtol=1e-5)

    # 2. A plugged-in hardware backend implementing only `forward` is used directly (and adapted for `_into`).
    sentinel = torch.full_like(qp_rot, 3.25)
    custom_backend = Win3DAttentionBackend(
        name="mock_custom_hw",
        supports=lambda dev: dev.type == "cpu",
        forward=lambda *_args: sentinel,
        forward_into=None,
        is_accelerated=True,
    )
    monkeypatch.setattr(
        winvae_attention,
        "WIN3D_ATTENTION_BACKENDS",
        (custom_backend, PYTORCH_FALLBACK_BACKEND),
    )
    out_custom = win3d_clamped_gridreg_op(qp_rot, kp_rot, vp, kr_grid, vr_grid, gy, gx, t_lat, h_lat, w_lat, 8, True)
    assert torch.equal(out_custom, sentinel)
    out_bnhd.zero_()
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
        win_w=8,
        bilinear=True,
    )
    assert torch.equal(out_bnhd, sentinel.transpose(1, 2))


def test_deblock_patch_edges_2d_smooth_step_sharp_edge_and_temporal_independence() -> None:
    """Verify 16px coherent deblocking cancels smooth steps, spares sharp edges, and has zero temporal mixing."""
    # 1. Smooth gradient + 6-gray-level 16px patch DC sawtooth -> step reduced by > 85%
    h, w = 64, 64
    xs = torch.linspace(80.0, 140.0, w, dtype=torch.float32).view(1, 1, 1, 1, w).expand(1, 3, 2, h, w)
    sawtooth = torch.zeros_like(xs)
    for b in range(16, w, 16):
        sawtooth[..., b - 8 : b] -= 3.0
        sawtooth[..., b : b + 8] += 3.0
    corrupted = xs + sawtooth
    fixed = deblock_patch_edges_2d(corrupted, patch_size=16)

    step_before = (corrupted[..., 16] - corrupted[..., 15] - (corrupted[..., 15] - corrupted[..., 14])).abs().mean()
    step_after = (fixed[..., 16] - fixed[..., 15] - (fixed[..., 15] - fixed[..., 14])).abs().mean()
    assert step_before > 5.0
    assert step_after < 0.8

    # 2. Sharp 100-gray-level edge aligned exactly on x=16 -> virtually untouched (< 0.05 change)
    sharp = torch.full((1, 3, 2, h, w), 30.0, dtype=torch.float32)
    sharp[..., 16:] = 130.0
    sharp_out = deblock_patch_edges_2d(sharp, patch_size=16)
    assert (sharp_out - sharp).abs().max().item() < 0.05

    # 3. Strict per-frame temporal independence: modifying frame 1 must not alter frame 0 by 1 ULP
    video = corrupted.clone()
    video[:, :, 1] = sharp[:, :, 1]
    out_mixed = deblock_patch_edges_2d(video, patch_size=16)
    assert torch.equal(out_mixed[:, :, 0], fixed[:, :, 0])
    assert torch.equal(out_mixed[:, :, 1], sharp_out[:, :, 1])

    # 4. Channel scale invariance: ImageNet-normalized input with channel_scale_255 matches [0, 255] pass
    inv_std = (1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225)
    scale_255 = tuple(255.0 / s for s in inv_std)
    scale_t = torch.tensor(scale_255, dtype=torch.float32).view(1, 3, 1, 1, 1)
    norm_in = (corrupted / scale_t) - 1.5
    norm_out = deblock_patch_edges_2d(norm_in, patch_size=16, channel_scale_255=scale_255)
    assert torch.allclose((norm_out + 1.5) * scale_t, fixed, atol=1e-4, rtol=1e-5)

    # 5. Safe no-op on single-patch / non-multiple shapes or strength=0
    small = torch.randn((1, 3, 2, 16, 16), dtype=torch.float32)
    assert torch.equal(deblock_patch_edges_2d(small, patch_size=16), small)
    assert torch.equal(deblock_patch_edges_2d(corrupted, patch_size=16, strength=0.0), corrupted)


class _DummyImageDecoder(nn.Module):
    def __init__(self, *, dim_head: int = 64, num_reg: int = 4) -> None:
        super().__init__()
        heads = 2
        dim = heads * dim_head
        self.patch_size = 16
        self.register_tokens = nn.Parameter(torch.zeros(1, num_reg, dim))
        self.x_embedder = nn.Linear(4, dim)
        self.transformer_blocks = nn.ModuleList([_DummyBlock(heads=heads, dim_head=dim_head)])
        self.norm_out = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, 3 * 16 * 16)

    def pos_embed(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = ids.shape
        cos = torch.ones(batch_size, seq_len, 1, 32, device=ids.device, dtype=torch.float32)
        sin = torch.zeros(batch_size, seq_len, 1, 32, device=ids.device, dtype=torch.float32)
        return cos, sin


class _DummyImageVAE(nn.Module):
    def __init__(self, *, dim_head: int = 64) -> None:
        super().__init__()
        self.decoder_tiling = True
        self.post_quant_conv = nn.Conv2d(4, 4, 1)
        self.decoder = _DummyImageDecoder(dim_head=dim_head)
        self.register_buffer("latents_mean", torch.zeros(1, 4, 1, 1, 1))
        self.register_buffer("latents_std", torch.ones(1, 4, 1, 1, 1))
        self.register_buffer("pixel_mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.ones(1, 3, 1, 1))
        self.reference_calls = 0

    @property
    def device(self) -> torch.device:
        return self.post_quant_conv.weight.device

    def prepare_decoder_weights(self, dtype: torch.dtype = torch.bfloat16) -> None:
        del dtype

    def decode_latent(
        self,
        latent: torch.Tensor,
        *,
        group=None,
        use_cuda_graph: bool = False,
    ) -> torch.Tensor:
        del group, use_cuda_graph
        self.reference_calls += 1
        return torch.zeros(1, 3, latent.shape[-2] * 16, latent.shape[-1] * 16, dtype=torch.float32)


def test_image_winvae_config_contract_and_rope_identity(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_OMNI_H3_WINVAE", raising=False)
    monkeypatch.delenv("VLLM_OMNI_H3_WINVAE_GRID_STRIDE", raising=False)
    monkeypatch.delenv("VLLM_OMNI_H3_WINVAE_HALO_LAT", raising=False)
    monkeypatch.delenv("VLLM_OMNI_H3_WINVAE_DEBLOCK_16PX", raising=False)
    assert resolve_h3_image_winvae_config({}) is None

    # Default image grid_stride is 8 (finer anchor grid for 2K/4K single-frame fidelity).
    assert resolve_h3_image_winvae_config({"image_vae_winvae": True}) == WinVAEConfig(
        grid_stride=8, halo_lat=4, deblock_16px=True
    )
    monkeypatch.setenv("VLLM_OMNI_H3_WINVAE", "1")
    assert resolve_h3_image_winvae_config({"image_vae_winvae": False}) is None
    assert resolve_h3_image_winvae_config({}) == WinVAEConfig(grid_stride=8, halo_lat=4, deblock_16px=True)

    with pytest.raises(ValueError, match="must be a boolean"):
        resolve_h3_image_winvae_config({"image_vae_winvae": "1"})
    with pytest.raises(ValueError, match="must be an int"):
        resolve_h3_image_winvae_config({"image_vae_winvae": True, "image_vae_winvae_grid_stride": True})

    valid = _DummyImageVAE()
    assert _validate_vit2d_decoder_contract(valid)
    assert not _validate_vit2d_decoder_contract(_DummyImageVAE(dim_head=32))
    assert install_h3_image_winvae(valid, device=torch.device("cpu")) is False
    assert not getattr(valid, "_omni_h3_image_winvae_installed", False)

    # Exact 2D anchor RoPE coordinate identity.
    recorded_ids: list[torch.Tensor] = []
    orig_pos = valid.decoder.pos_embed

    def _rec_pos(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        recorded_ids.append(ids.detach().clone())
        return orig_pos(ids)

    valid.decoder.pos_embed = _rec_pos
    runner = _WinVAEImageRunner(valid, valid.decode_latent, WinVAEConfig(grid_stride=8, window_size=16))
    geom = runner._get_geometry(h_lat=128, w_lat=128, device=torch.device("cpu"))
    ids_full, ids_anc, ids_tile = recorded_ids
    ys, xs, _, _ = build_grid_anchors(128, 128, grid_stride=8, tile_lat=16)
    cy_full = ids_full.reshape(128, 128, 2)[:, 0, 0]
    cx_full = ids_full.reshape(128, 128, 2)[0, :, 1]
    anc = ids_anc.reshape(geom["gh"], geom["gw"], 2)
    cy_tile = ids_tile.reshape(16, 16, 2)[:, 0, 0]
    cx_tile = ids_tile.reshape(16, 16, 2)[0, :, 1]
    for i, y0 in enumerate(ys):
        assert torch.allclose(cy_full[y0 : y0 + 16] - anc[i, 0, 0], cy_tile, atol=1e-6)
    for j, x0 in enumerate(xs):
        assert torch.allclose(cx_full[x0 : x0 + 16] - anc[0, j, 1], cx_tile, atol=1e-6)

    # Small / CPU latents fall back cleanly to reference decode_latent.
    out = runner.decode_latent(torch.randn(1, 4, 1, 16, 16))
    assert valid.reference_calls == 1
    assert out.shape == (1, 3, 256, 256)


def test_sm90_triton_backend_cpu_rejection_and_tile_selection(monkeypatch: pytest.MonkeyPatch):
    from vllm_omni.diffusion.models.minimax_h3.winvae.attention_sm90 import (
        _select_sm90_triton_tile,
        supports_cuda_sm90_triton,
        win3d_sm90_triton_forward,
    )

    assert not supports_cuda_sm90_triton(torch.device("cpu"))
    monkeypatch.setenv("VLLM_OMNI_DISABLE_H3_SM90_TRITON", "1")
    assert not supports_cuda_sm90_triton(torch.device("cpu"))
    assert _select_sm90_triton_tile(7) == (7, 3, 3)
    assert _select_sm90_triton_tile(6) == (6, 5, 2)
    assert _select_sm90_triton_tile(5) == (5, 4, 3)
    assert _select_sm90_triton_tile(4) == (4, 4, 4)
    assert _select_sm90_triton_tile(8) == (8, 2, 4)

    z = torch.randn(1, 2, 16, 64)
    kr = torch.randn(1, 2, 1, 1, 5, 64)
    c = torch.tensor([7.5])
    assert win3d_sm90_triton_forward(z, z, z, kr, kr, c, c, 2, 4, 2, 16, True) is None
