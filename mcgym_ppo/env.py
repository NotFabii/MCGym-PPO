"""Zero-copy GPU vectorized environment wrapper over MCSim."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

# Allow finding sibling MCSim/python automatically if not pip-installed
_MCSIM_PY = Path(__file__).resolve().parent.parent.parent / "MCSim" / "python"
if _MCSIM_PY.exists() and str(_MCSIM_PY) not in sys.path:
    sys.path.insert(0, str(_MCSIM_PY))

from mcsim import DONE_TERMINATED, DONE_TRUNCATED, MCSim, SimConfig

from .actions import GPUActionDecoder, get_kit_nvec
from .config import EnvConfig
from .rewards import (
    FLAG_KILLED_OPPONENT,
    FLAG_LANDED_HIT,
    FLAG_SWUNG,
    FLAG_WAS_CRIT,
    FLAG_WAS_SPRINT_KB,
    SwordZeroSumReward as _StarterReward,
)

try:
    from .rewards_private import SwordZeroSumReward  # type: ignore[import-not-found]
except ImportError:
    SwordZeroSumReward = _StarterReward


class MCSimSwordEnv:
    """High-throughput GPU-resident 1v1 Sword PvP vectorized environment.

    Exposes flat agent dimension `N = 2 * n_envs` (ordered `[env0_p0, env0_p1, env1_p0, ...]`)
    so PPO, GAE, and Self-Play OpponentPool operate cleanly on `[N, ...]` CUDA tensors.
    """

    def __init__(self, cfg: EnvConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.n_envs = int(cfg.n_envs)
        self.n_agents = self.n_envs * 2
        self.tick_skip = max(1, int(cfg.tick_skip))
        self.device_id = device.index if device.index is not None else 0

        self.kit = cfg.kit.lower()
        if self.kit == "axe":
            sim_cfg = SimConfig.default_axe()
        elif self.kit == "diapot":
            sim_cfg = SimConfig.default_diapot()
        else:
            sim_cfg = SimConfig.default_sword()
        sim_cfg.arena_half_x           = float(cfg.arena_half_x)
        sim_cfg.arena_half_z           = float(cfg.arena_half_z)
        sim_cfg.arena_height           = float(cfg.arena_height)
        sim_cfg.max_ticks              = int(cfg.max_ticks)
        sim_cfg.spawn_distance_min     = float(cfg.spawn_distance_min)
        sim_cfg.spawn_distance_max     = float(cfg.spawn_distance_max)
        sim_cfg.spawn_yaw_noise_deg    = float(cfg.spawn_yaw_noise_deg)
        sim_cfg.max_turn_deg_per_tick  = float(cfg.max_turn_deg_per_tick)
        sim_cfg.enable_natural_regen   = 1 if cfg.enable_natural_regen else 0
        sim_cfg.enable_entity_push     = 1 if cfg.enable_entity_push else 0
        sim_cfg.enable_fall_damage     = 1 if cfg.enable_fall_damage else 0
        sim_cfg.auto_reset             = 1
        sim_cfg.randomize_attack_order = 1
        sim_cfg.seed                   = int(cfg.seed)

        self.sim = MCSim(num_envs=self.n_envs, config=sim_cfg, device_id=self.device_id)
        self.raw_obs_dim = self.sim.obs_dim
        self.obs_dim = 44 if self.kit == "sword" else self.raw_obs_dim
        self.act_dim = len(get_kit_nvec(self.kit))

        # Bind MCSim to PyTorch's active CUDA stream if supported (zero host-sync stream ordering!)
        self._shared_stream = False
        if hasattr(self.sim, "set_cuda_stream"):
            self.sim.set_cuda_stream(torch.cuda.current_stream(device).cuda_stream)
            self._shared_stream = True

        self.decoder = GPUActionDecoder(device, kit=self.kit)
        self.reward_fn = SwordZeroSumReward(self.n_envs, cfg, device)

        # Pre-allocated GPU buffers for decoded actions and accumulated tick-skip outputs
        self._act_disc = torch.zeros((self.n_envs, 2, 8), dtype=torch.int8, device=device)
        self._act_aim  = torch.zeros((self.n_envs, 2, 2), dtype=torch.float32, device=device)
        self._rew_acc  = torch.zeros((self.n_envs, 2), dtype=torch.float32, device=device)
        self._term_acc = torch.zeros((self.n_envs,), dtype=torch.bool, device=device)
        self._trnc_acc = torch.zeros((self.n_envs,), dtype=torch.bool, device=device)

        # Rolling GPU combat/episode diagnostics (read once per log interval -> zero rollout sync)
        self._stat_steps   = 0
        self._stat_hits    = torch.zeros((), dtype=torch.float32, device=device)
        self._stat_swings  = torch.zeros((), dtype=torch.float32, device=device)
        self._stat_crits   = torch.zeros((), dtype=torch.float32, device=device)
        self._stat_skb     = torch.zeros((), dtype=torch.float32, device=device)
        self._stat_dmg     = torch.zeros((), dtype=torch.float32, device=device)
        self._stat_kills   = torch.zeros((), dtype=torch.float32, device=device)
        self._stat_truncs  = torch.zeros((), dtype=torch.float32, device=device)

        # Pre-allocated static buffers & CUDA Graphs for action decode + post-step reward/stats
        # (eliminates ~50 eager WDDM kernel launches per tick!)
        self._static_act_idx = torch.zeros((self.n_agents, self.act_dim), dtype=torch.int16, device=device)
        self._out_obs        = torch.zeros((self.n_agents, self.obs_dim), dtype=torch.float32, device=device)
        self._out_rew        = torch.zeros((self.n_agents,), dtype=torch.float32, device=device)
        self._out_term       = torch.zeros((self.n_agents,), dtype=torch.bool, device=device)
        self._out_trnc       = torch.zeros((self.n_agents,), dtype=torch.bool, device=device)
        self._g_decode: Optional[torch.cuda.CUDAGraph] = None
        self._g_post: Optional[torch.cuda.CUDAGraph] = None
        self._init_step_graphs()

    def _init_step_graphs(self) -> None:
        if self.tick_skip != 1:
            return
        dev = self.device
        bufs = self.sim._ensure_torch_buffers()

        def _decode_body():
            self.decoder.decode_into(
                self._static_act_idx,
                self._act_disc.view(self.n_agents, 8),
                self._act_aim.view(self.n_agents, 2),
            )

        def _post_body():
            rew = self.reward_fn.compute(
                bufs["obs"], bufs["dmg_dealt"], bufs["dmg_taken"], bufs["hit_flags"], bufs["dones"]
            )
            term_env = bufs["dones"] == DONE_TERMINATED
            trnc_env = bufs["dones"] == DONE_TRUNCATED
            flags_i = bufs["hit_flags"].int()
            self._stat_swings.add_(((flags_i & FLAG_SWUNG) != 0).float().sum())
            self._stat_hits.add_(((flags_i & FLAG_LANDED_HIT) != 0).float().sum())
            self._stat_crits.add_(((flags_i & FLAG_WAS_CRIT) != 0).float().sum())
            self._stat_skb.add_(((flags_i & FLAG_WAS_SPRINT_KB) != 0).float().sum())
            self._stat_dmg.add_(bufs["dmg_dealt"].sum())
            self._stat_kills.add_(term_env.float().sum())
            self._stat_truncs.add_(trnc_env.float().sum())
            self._out_obs.copy_(bufs["obs"].view(self.n_agents, self.raw_obs_dim)[:, :self.obs_dim])
            self._out_rew.copy_(rew.view(self.n_agents))
            self._out_term.copy_(term_env.unsqueeze(1).expand(-1, 2).reshape(self.n_agents))
            self._out_trnc.copy_(trnc_env.unsqueeze(1).expand(-1, 2).reshape(self.n_agents))

        side = torch.cuda.Stream(device=dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(2):
                _decode_body()
                _post_body()
        torch.cuda.current_stream(dev).wait_stream(side)

        self._g_decode = torch.cuda.CUDAGraph()
        self._g_post = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.graph(self._g_decode):
                _decode_body()
            with torch.cuda.graph(self._g_post, pool=self._g_decode.pool()):
                _post_body()

        # Reset stats dirtied during warm-up/capture
        self.pop_stats()

    def close(self) -> None:
        self.sim.close()

    def _sync_if_needed(self) -> None:
        if not self._shared_stream:
            torch.cuda.current_stream(self.device).synchronize()
            self.sim.sync()

    def reset(self) -> torch.Tensor:
        """Reset all arenas on GPU and return flat obs [N_agents, obs_dim]."""
        if not self._shared_stream:
            torch.cuda.current_stream(self.device).synchronize()
        obs_3d = self.sim.reset_torch()
        if not self._shared_stream:
            self.sim.sync()
        self.reward_fn.reset_from_obs(obs_3d)
        return obs_3d.view(self.n_agents, self.raw_obs_dim)[:, :self.obs_dim].contiguous()

    def step(
        self, actions_idx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._g_decode is not None:
            self._static_act_idx.copy_(actions_idx)
            self._g_decode.replay()
            return self.step_raw_controls(self._act_disc, self._act_aim)
        self.decoder.decode_into(
            actions_idx,
            self._act_disc.view(self.n_agents, 8),
            self._act_aim.view(self.n_agents, 2),
        )
        return self.step_raw_controls(self._act_disc, self._act_aim)

    def step_raw_controls(
        self, act_disc: torch.Tensor, act_aim: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.tick_skip == 1:
            if not self._shared_stream:
                torch.cuda.current_stream(self.device).synchronize()
            out = self.sim.step_torch(act_disc, act_aim)
            if not self._shared_stream:
                self.sim.sync()

            if self._g_post is not None:
                self._stat_steps += self.n_envs
                self._g_post.replay()
                return (
                    self._out_obs,
                    self._out_rew,
                    self._out_term,
                    self._out_trnc,
                    out.hit_flags.view(self.n_agents),
                )

            rew = self.reward_fn.compute(out.obs, out.damage_dealt, out.damage_taken, out.hit_flags, out.dones)
            term_env = out.dones == DONE_TERMINATED
            trnc_env = out.dones == DONE_TRUNCATED

            # Accumulate GPU stats
            flags_i = out.hit_flags.int()
            self._stat_steps  += self.n_envs
            self._stat_swings += ((flags_i & FLAG_SWUNG) != 0).float().sum()
            self._stat_hits   += ((flags_i & FLAG_LANDED_HIT) != 0).float().sum()
            self._stat_crits  += ((flags_i & FLAG_WAS_CRIT) != 0).float().sum()
            self._stat_skb    += ((flags_i & FLAG_WAS_SPRINT_KB) != 0).float().sum()
            self._stat_dmg    += out.damage_dealt.sum()
            self._stat_kills  += term_env.float().sum()
            self._stat_truncs += trnc_env.float().sum()

            term_a = term_env.unsqueeze(1).expand(-1, 2).reshape(self.n_agents)
            trnc_a = trnc_env.unsqueeze(1).expand(-1, 2).reshape(self.n_agents)
            return (
                out.obs.view(self.n_agents, self.raw_obs_dim)[:, :self.obs_dim].contiguous(),
                rew.view(self.n_agents),
                term_a,
                trnc_a,
                out.hit_flags.view(self.n_agents),
            )

        # Multi-tick skip: accumulate rewards & flags across `tick_skip` ticks
        self._rew_acc.zero_()
        self._term_acc.zero_()
        self._trnc_acc.zero_()
        flags_or = None
        out = None
        for _ in range(self.tick_skip):
            if not self._shared_stream:
                torch.cuda.current_stream(self.device).synchronize()
            out = self.sim.step_torch(act_disc, act_aim)
            if not self._shared_stream:
                self.sim.sync()

            rew_t = self.reward_fn.compute(out.obs, out.damage_dealt, out.damage_taken, out.hit_flags, out.dones)
            self._rew_acc.add_(rew_t)
            term_t = out.dones == DONE_TERMINATED
            trnc_t = out.dones == DONE_TRUNCATED
            self._term_acc |= term_t
            self._trnc_acc |= (trnc_t & (~self._term_acc))
            flags_or = out.hit_flags.clone() if flags_or is None else (flags_or | out.hit_flags)

            flags_i = out.hit_flags.int()
            self._stat_steps  += self.n_envs
            self._stat_swings += ((flags_i & FLAG_SWUNG) != 0).float().sum()
            self._stat_hits   += ((flags_i & FLAG_LANDED_HIT) != 0).float().sum()
            self._stat_crits  += ((flags_i & FLAG_WAS_CRIT) != 0).float().sum()
            self._stat_skb    += ((flags_i & FLAG_WAS_SPRINT_KB) != 0).float().sum()
            self._stat_dmg    += out.damage_dealt.sum()
            self._stat_kills  += term_t.float().sum()
            self._stat_truncs += trnc_t.float().sum()

        term_a = self._term_acc.unsqueeze(1).expand(-1, 2).reshape(self.n_agents)
        trnc_a = self._trnc_acc.unsqueeze(1).expand(-1, 2).reshape(self.n_agents)
        return (
            out.obs.view(self.n_agents, self.raw_obs_dim)[:, :self.obs_dim].contiguous(),
            self._rew_acc.view(self.n_agents),
            term_a,
            trnc_a,
            flags_or.view(self.n_agents),
        )

    def pop_stats(self) -> Dict[str, float]:
        """Download & reset rolling combat statistics (call only on log iterations)."""
        steps = max(1, self._stat_steps)
        swings = float(self._stat_swings.item())
        hits   = float(self._stat_hits.item())
        crits  = float(self._stat_crits.item())
        skb    = float(self._stat_skb.item())
        dmg    = float(self._stat_dmg.item())
        kills  = float(self._stat_kills.item())
        truncs = float(self._stat_truncs.item())
        eps    = kills + truncs

        self._stat_steps = 0
        self._stat_swings.zero_()
        self._stat_hits.zero_()
        self._stat_crits.zero_()
        self._stat_skb.zero_()
        self._stat_dmg.zero_()
        self._stat_kills.zero_()
        self._stat_truncs.zero_()

        return {
            "hit_acc":       hits / max(1.0, swings),
            "crit_rate":     crits / max(1.0, hits),
            "sprint_kb_rate": skb / max(1.0, hits),
            "dps":           (dmg / (steps / 20.0)) * 0.5,  # avg HP/s per player
            "kill_rate":     kills / max(1.0, eps),
            "ep_len_ticks":  steps / max(1.0, eps),
            "episodes":      eps,
        }
