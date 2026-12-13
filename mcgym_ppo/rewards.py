"""Minimal GPU Zero-Sum Starter Reward for MCGym-PPO.

Provides a clean, pluggable baseline reward (Kill/Death + post-armor HP damage differential)
computed strictly on CUDA tensors with zero host syncs.

Customize this file (or drop in a gitignored `mcgym_ppo/rewards_private.py`) to design
your own reward function and kit-specific shaping!
"""
from __future__ import annotations

import torch

from .config import EnvConfig

# Bitmasks mirroring mcsim/constants.hpp
FLAG_SWUNG           = 1 << 0
FLAG_LANDED_HIT      = 1 << 1
FLAG_WAS_CRIT        = 1 << 2
FLAG_WAS_SPRINT_KB   = 1 << 3
FLAG_BLOCKED_IFRAMES = 1 << 4
FLAG_KILLED_OPPONENT = 1 << 5
FLAG_DIED            = 1 << 6
FLAG_SPECIAL_EVENT   = 1 << 7


class SwordZeroSumReward:
    """Minimal zero-sum starter reward computing [N_envs, 2] float32 rewards strictly on GPU."""

    def __init__(self, n_envs: int, cfg: EnvConfig, device: torch.device):
        self.n_envs = int(n_envs)
        self.cfg = cfg
        self.device = device
        self.shape_scale = torch.ones((), dtype=torch.float32, device=device)

    def reset_from_obs(self, obs: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Hook called on episode reset for stateful / potential-based custom rewards."""
        return None

    def update_shaping_scale(self, iteration: int) -> float:
        """Hook called each iteration to update any custom shaping decay schedule."""
        cfg = self.cfg
        if cfg.shaping_decay_start < 0 or cfg.shaping_decay_iters <= 0:
            val = 1.0
        elif iteration < cfg.shaping_decay_start:
            val = 1.0
        else:
            prog = min(1.0, (iteration - cfg.shaping_decay_start) / float(cfg.shaping_decay_iters))
            val = 1.0 + prog * (cfg.shaping_final - 1.0)
        self.shape_scale.fill_(val)
        return val

    def compute(
        self,
        next_obs: torch.Tensor,      # [N_envs, 2, obs_dim]
        damage_dealt: torch.Tensor,  # [N_envs, 2]
        damage_taken: torch.Tensor,  # [N_envs, 2]
        hit_flags: torch.Tensor,     # [N_envs, 2] uint8
        dones: torch.Tensor,         # [N_envs] uint8 (0=run, 1=term, 2=trunc)
    ) -> torch.Tensor:
        cfg = self.cfg
        flags = hit_flags.int()

        # Basic zero-sum Kill/Death + HP damage differential + optional timeout penalty
        killed = ((flags & FLAG_KILLED_OPPONENT) != 0).float()
        died = ((flags & FLAG_DIED) != 0).float()
        truncated = (dones == 2).float().unsqueeze(-1)

        r_kill = cfg.w_kill * (killed - died) - cfg.w_timeout * truncated
        r_dmg = cfg.w_damage * (damage_dealt - damage_taken)
        return r_kill + r_dmg
