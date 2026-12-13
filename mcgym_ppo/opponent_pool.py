"""Historical Self-Play + Online PFSP + Pure-GPU Scripted Opponent Pool (Sword, Axe, DiaPot).

Prevents self-play forgetting and kickstarts combat competence:
  - The last `k = round(pool_frac * n_envs)` arenas pit the learner against either a frozen
    historical checkpoint or a pure-GPU scripted PvP bot for the active kit.
  - The remaining `n_envs - k` arenas are pure symmetric self-play (both players = learner).
  - Only learner agents (`learn_idx`) enter the RolloutBuffer, keeping PPO 100% on-policy!
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import torch

from .actions import PITCH_BINS_DEG, YAW_BINS_DEG, get_kit_nvec
from .config import ModelConfig, PPOConfig
from .distributions import FactorizedCategorical
from .model import SwordActorCritic


@torch.no_grad()
def scripted_wtap_actions_gpu(
    obs: torch.Tensor,
    yaw_bins: torch.Tensor,
    pitch_bins: torch.Tensor,
    kit: str = "sword",
) -> torch.Tensor:
    """Pure-GPU vectorized scripted PvP opponent for Sword, Axe, or DiaPot.

    Args:
        obs:        [M, 44 or 76] float32/bf16 on CUDA
        yaw_bins:   [11] float32 on CUDA
        pitch_bins: [7] float32 on CUDA
        kit:        "sword" | "axe" | "diapot"
    Returns:
        actions:    [M, 8 or 10] int16 factorized action indices on CUDA
    """
    o = obs.float()
    M = o.shape[0]
    dev = o.device
    kit_l = kit.lower()
    n_heads = len(get_kit_nvec(kit_l))
    act = torch.zeros((M, n_heads), dtype=torch.int16, device=dev)

    pitch_deg   = o[:, 8] * 90.0
    self_hp     = o[:, 12] * 20.0
    self_cd     = o[:, 13]
    yaw_err_sin = o[:, 27]
    yaw_err_cos = o[:, 28]
    pitch_err   = o[:, 29] * 90.0
    aabb_dist   = o[:, 38] * 3.0
    aim_on_tgt  = o[:, 39] > 0.5
    opp_iframes = o[:, 37]
    opp_hp      = o[:, 34] * 20.0
    opp_cd      = o[:, 35]

    yaw_err_deg = torch.atan2(yaw_err_sin, yaw_err_cos) * (180.0 / math.pi)
    yaw_idx = torch.argmin((yaw_err_deg.unsqueeze(1) - yaw_bins.unsqueeze(0)).abs(), dim=1)

    if kit_l == "sword" or o.shape[1] < 66:
        pitch_idx = torch.argmin((pitch_err.unsqueeze(1) - pitch_bins.unsqueeze(0)).abs(), dim=1)
        just_swung = self_cd < 0.16
        move_fwd = (aabb_dist > 2.2) & (~just_swung)
        back_off = aabb_dist < 1.3
        fwd_idx = torch.where(move_fwd, 2, torch.where(back_off, 0, 1))
        attack_idx = (aim_on_tgt & (self_cd >= 0.92) & (opp_iframes <= 0.0)).long()

        act[:, 0] = fwd_idx.to(torch.int16)
        act[:, 1] = 1
        act[:, 2] = 0
        act[:, 3] = move_fwd.to(torch.int16)
        act[:, 4] = 0
        act[:, 5] = attack_idx.to(torch.int16)
        act[:, 6] = yaw_idx.to(torch.int16)
        act[:, 7] = pitch_idx.to(torch.int16)
        return act

    if kit_l == "axe":
        pitch_idx = torch.argmin((pitch_err.unsqueeze(1) - pitch_bins.unsqueeze(0)).abs(), dim=1)
        cur_slot    = torch.round(o[:, 44] * 4.0).long()
        shield_cd   = o[:, 48]
        xbow_loaded = o[:, 49] > 0.5
        arrows      = o[:, 50] * 6.0
        opp_block   = o[:, 59] > 0.5
        inc_arrow   = (o[:, 66] > 0.5) & (o[:, 67] > 0.5) & (o[:, 68] > 0.5)

        far_ranged = (aabb_dist > 7.5) & ((arrows > 0.5) | xbow_loaded)
        need_axe = (opp_block | ((cur_slot == 1) & (self_cd < 0.92))) & (~far_ranged) & (aabb_dist < 4.5)
        slot = torch.where(far_ranged, 2, torch.where(need_axe, 1, 0))

        use_xbow = far_ranged & ((yaw_err_deg.abs() < 18.0) | (~xbow_loaded))
        want_defend = (self_cd < 0.78) | ((self_hp + 1.0 < opp_hp) & (opp_cd > 0.55))
        use_shield = (~far_ranged) & (~need_axe) & (shield_cd <= 0.0) & (inc_arrow | ((aabb_dist < 4.5) & want_defend))
        use_item = use_xbow | use_shield

        move_fwd = (aabb_dist > 2.3) & (~far_ranged)
        fwd_idx = torch.where(move_fwd, 2, torch.where(aabb_dist < 1.3, 0, 1))
        ready = (self_cd >= 0.90) | (need_axe & opp_block)
        attack_idx = ((~far_ranged) & (~use_item) & aim_on_tgt & ready & (opp_iframes <= 0.0)).long()

        act[:, 0] = fwd_idx.to(torch.int16)
        act[:, 1] = 1
        act[:, 2] = 0
        act[:, 3] = (move_fwd & (~use_item)).to(torch.int16)
        act[:, 4] = 0
        act[:, 5] = attack_idx.to(torch.int16)
        act[:, 6] = yaw_idx.to(torch.int16)
        act[:, 7] = pitch_idx.to(torch.int16)
        act[:, 8] = use_item.to(torch.int16)
        act[:, 9] = slot.to(torch.int16)
        return act

    # DiaPot: Speed II / Strength II buff upkeep + Healing II foot-splash + Sharp V W-tapping
    heal_pots  = o[:, 51] * 28.0
    speed_pots = o[:, 52] * 3.0
    str_pots   = o[:, 53] * 3.0
    speed_rem  = o[:, 54]
    str_rem    = o[:, 55]

    need_heal  = (self_hp <= 11.5) & (heal_pots >= 0.5)
    need_str   = (~need_heal) & (str_rem <= 0.02) & (str_pots >= 0.5)
    need_speed = (~need_heal) & (~need_str) & (speed_rem <= 0.02) & (speed_pots >= 0.5)
    want_pot   = need_heal | need_str | need_speed

    slot = torch.where(need_heal, 1, torch.where(need_str, 3, torch.where(need_speed, 2, 0)))
    desired_pitch_err = torch.where(want_pot, 85.0 - pitch_deg, pitch_err)
    pitch_idx = torch.argmin((desired_pitch_err.unsqueeze(1) - pitch_bins.unsqueeze(0)).abs(), dim=1)
    use_item = want_pot & (pitch_deg > 65.0)

    just_swung = self_cd < 0.16
    move_fwd = (aabb_dist > 2.2) & (~just_swung)
    fwd_idx = torch.where(move_fwd, 2, torch.where(aabb_dist < 1.3, 0, 1))
    attack_idx = ((~want_pot) & aim_on_tgt & (self_cd >= 0.92) & (opp_iframes <= 0.0)).long()

    act[:, 0] = fwd_idx.to(torch.int16)
    act[:, 1] = 1
    act[:, 2] = 0
    act[:, 3] = move_fwd.to(torch.int16)
    act[:, 4] = 0
    act[:, 5] = attack_idx.to(torch.int16)
    act[:, 6] = yaw_idx.to(torch.int16)
    act[:, 7] = pitch_idx.to(torch.int16)
    act[:, 8] = use_item.to(torch.int16)
    act[:, 9] = slot.to(torch.int16)
    return act


class OpponentPool:
    """Manages self-play + historical PFSP checkpoints + GPU scripted bot on a fraction of arenas."""

    def __init__(
        self,
        n_envs: int,
        ppo_cfg: PPOConfig,
        model_cfg: ModelConfig,
        device: torch.device,
    ):
        self.n_envs = int(n_envs)
        self.n_agents = self.n_envs * 2
        self.cfg = ppo_cfg
        self.kit = model_cfg.kit.lower()
        self.act_dim = len(get_kit_nvec(self.kit))
        self.device = device

        k = int(round(self.n_envs * ppo_cfg.pool_frac))
        self.n_pool_envs = max(0, min(self.n_envs - 1, k)) if ppo_cfg.pool_frac > 0 else 0

        is_opp = torch.zeros((self.n_envs, 2), dtype=torch.bool)
        for j, env_i in enumerate(range(self.n_envs - self.n_pool_envs, self.n_envs)):
            is_opp[env_i, j % 2] = True
        is_opp_flat = is_opp.view(-1)

        self.opp_idx = is_opp_flat.nonzero(as_tuple=False).squeeze(1).to(device)
        self.learn_idx = (~is_opp_flat).nonzero(as_tuple=False).squeeze(1).to(device)
        self.n_opp = int(self.opp_idx.numel())
        self.n_learn = int(self.learn_idx.numel())

        self.opp_model: Optional[SwordActorCritic] = None
        if self.n_opp > 0:
            base = SwordActorCritic(model_cfg).to(device)
            self.opp_model = base.make_inference_copy()

        self.yaw_bins = torch.tensor(YAW_BINS_DEG, dtype=torch.float32, device=device)
        self.pitch_bins = torch.tensor(PITCH_BINS_DEG, dtype=torch.float32, device=device)

        self.snapshots: List[Tuple[str, Dict[str, torch.Tensor]]] = []
        self.win_ema: Dict[str, float] = {"scripted": 0.5}
        self.active_name: str = "scripted"
        self.use_scripted: bool = True

        self._all_actions = torch.zeros((self.n_agents, self.act_dim), dtype=torch.int16, device=device)

    @property
    def enabled(self) -> bool:
        return self.n_opp > 0

    @torch.no_grad()
    def add_snapshot(self, name: str, model: SwordActorCritic) -> None:
        if not self.enabled:
            return
        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self.snapshots.append((name, sd))
        self.win_ema.setdefault(name, 0.5)
        if len(self.snapshots) > self.cfg.pool_max_ckpts:
            dropped_name, _ = self.snapshots.pop(0)
            self.win_ema.pop(dropped_name, None)

    @torch.no_grad()
    def select_opponent(self, progress: float) -> str:
        if not self.enabled:
            return "self"

        p_script = self.cfg.pool_scripted_prob + progress * (
            self.cfg.pool_scripted_final - self.cfg.pool_scripted_prob
        )
        if not self.snapshots or random.random() < p_script:
            self.use_scripted = True
            self.active_name = "scripted"
            return self.active_name

        if self.cfg.pool_mode == "pfsp":
            n = len(self.snapshots)
            hard = [max(0.0, 1.0 - self.win_ema.get(name, 0.5)) ** self.cfg.pool_pfsp_power for name, _ in self.snapshots]
            tot = sum(hard)
            if tot > 0:
                fl = self.cfg.pool_pfsp_floor
                weights = [fl / n + (1.0 - fl) * h / tot for h in hard]
            else:
                weights = [1.0 / n] * n
            chosen_name, chosen_sd = random.choices(self.snapshots, weights=weights, k=1)[0]
        else:
            chosen_name, chosen_sd = random.choice(self.snapshots)

        assert self.opp_model is not None
        for k, dst in self.opp_model.state_dict().items():
            if k in chosen_sd:
                dst.copy_(chosen_sd[k].to(device=self.device, dtype=dst.dtype, non_blocking=True))
        self.use_scripted = False
        self.active_name = chosen_name
        return self.active_name

    @torch.no_grad()
    def act_opponent(self, opp_obs: torch.Tensor) -> torch.Tensor:
        if self.use_scripted or self.opp_model is None:
            return scripted_wtap_actions_gpu(opp_obs, self.yaw_bins, self.pitch_bins, kit=self.kit)
        logits = self.opp_model.actor_logits(opp_obs)
        return FactorizedCategorical(logits, self.opp_model.nvec).sample()

    @torch.no_grad()
    def merge_actions(self, learn_actions: torch.Tensor, opp_obs: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return learn_actions
        opp_actions = self.act_opponent(opp_obs)
        self._all_actions.index_copy_(0, self.learn_idx, learn_actions)
        self._all_actions.index_copy_(0, self.opp_idx, opp_actions)
        return self._all_actions

    def record_pool_outcome(self, wins: float, losses: float) -> None:
        tot = wins + losses
        if tot <= 0:
            return
        rate = wins / tot
        prev = self.win_ema.get(self.active_name, 0.5)
        self.win_ema[self.active_name] = 0.85 * prev + 0.15 * rate
