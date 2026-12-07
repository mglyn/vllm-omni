# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax H3 model-specific optimized operators."""

from .vae import WindowRegisterConfig, install_h3_vae_optimizations, install_h3_vae_window_register

__all__ = [
    "WindowRegisterConfig",
    "install_h3_vae_optimizations",
    "install_h3_vae_window_register",
]
