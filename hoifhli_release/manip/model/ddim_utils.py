"""Shared DDIM strided-sampling utilities for hoifhli_release diffusion models.

Active only when environment variable `HOIFHLI_DDIM_STEPS` is set to a positive integer
smaller than `num_timesteps` (used by `--fast` / `--ddim_steps` in bridge_pipeline).
"""

import os
from typing import List, Optional, Tuple

import numpy as np
import torch


def get_ddim_schedule(num_timesteps: int) -> List[Tuple[int, int]]:
    """Return descending `(t_cur, t_prev)` step pairs ending at `(0, -1)`."""
    raw = os.environ.get("HOIFHLI_DDIM_STEPS", "").strip()
    if not raw:
        return [(t, t - 1) for t in reversed(range(num_timesteps))]
    try:
        steps = int(raw)
    except ValueError:
        return [(t, t - 1) for t in reversed(range(num_timesteps))]

    if steps <= 0 or steps >= num_timesteps:
        return [(t, t - 1) for t in reversed(range(num_timesteps))]

    # Keep dense tail steps (< 10) when available so reconstruction guidance still fires smoothly
    if num_timesteps > 12 and steps >= 15:
        head = np.linspace(num_timesteps - 1, 10, max(2, steps - 5))
        ts = sorted({int(round(v)) for v in head}.union({9, 6, 3, 1, 0}), reverse=True)
    else:
        grid = np.linspace(num_timesteps - 1, 0, max(2, steps))
        ts = sorted({int(round(v)) for v in grid}.union({0}), reverse=True)

    pairs: List[Tuple[int, int]] = []
    for idx, t_cur in enumerate(ts):
        t_prev = ts[idx + 1] if (idx + 1) < len(ts) else -1
        pairs.append((t_cur, t_prev))
    return pairs


def ddim_step_from_xstart(
    alphas_cumprod: torch.Tensor,
    x_t: torch.Tensor,
    x_start: torch.Tensor,
    t_cur: int,
    t_prev: int,
) -> torch.Tensor:
    """Deterministic DDIM (eta=0) transition from `t_cur` to `t_prev` given predicted `x_0`."""
    if t_prev < 0:
        return x_start
    ab_t = alphas_cumprod[t_cur].to(device=x_t.device, dtype=x_t.dtype)
    ab_prev = alphas_cumprod[t_prev].to(device=x_t.device, dtype=x_t.dtype)
    eps = (x_t - torch.sqrt(ab_t) * x_start) / torch.sqrt((1.0 - ab_t).clamp(min=1e-8))
    return torch.sqrt(ab_prev) * x_start + torch.sqrt((1.0 - ab_prev).clamp(min=0.0)) * eps


def resolve_x_start(model, model_output: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor, clip_denoised: bool = True) -> torch.Tensor:
    """Convert raw network prediction (`pred_x0` or `pred_noise`) to clamped `x_start`."""
    if model.objective == "pred_noise":
        x_start = model.predict_start_from_noise(x_t, t=t, noise=model_output)
    elif model.objective == "pred_x0":
        x_start = model_output
    else:
        raise ValueError(f"unknown objective {model.objective}")
    if clip_denoised:
        x_start = x_start.clamp(-1.0, 1.0)
    return x_start
