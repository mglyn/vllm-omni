# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax H3 model-specific optimized operators."""

from .vae import UntiledWindowConfig, install_h3_vae_optimizations, install_h3_vae_untiled_window

__all__ = [
    "UntiledWindowConfig",
    "install_h3_vae_optimizations",
    "install_h3_vae_untiled_window",
]
