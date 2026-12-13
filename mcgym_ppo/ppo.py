"""Clipped PPO + HL-Gauss Distributional Critic + CUDA-Graphed Minibatch Update.

Captures the entire minibatch step (gather -> forward -> PPO clip + HL-Gauss value loss +
entropy -> backward -> global grad-norm clip -> capturable fused AdamW step) into ONE CUDA
Graph, eliminating thousands of WDDM kernel launches per iteration on Windows.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .buffer import RolloutBuffer
from .config import PPOConfig
from .distributions import FactorizedCategorical
from .model import SwordActorCritic


def build_optimizer(model: SwordActorCritic, cfg: PPOConfig) -> torch.optim.Optimizer:
    groups = model.parameter_groups(
        lr=cfg.lr,
        critic_lr_mult=cfg.critic_lr_mult,
        weight_decay=cfg.weight_decay,
    )
    use_cuda = next(model.parameters()).is_cuda
    kw = dict(eps=cfg.adam_eps)
    if use_cuda and cfg.fused_adam:
        kw["fused"] = True
    if use_cuda and cfg.graph_update:
        kw["capturable"] = True
    return torch.optim.AdamW(groups, **kw)


def hl_gauss_loss(
    v_logits: torch.Tensor,
    targets: torch.Tensor,
    v_edges: torch.Tensor,
    v_support: torch.Tensor,
    v_sigma: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """HL-Gauss categorical cross-entropy loss (Farebrother et al., ICML 2024)."""
    y = targets.float().clamp(v_edges[0], v_edges[-1]).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((v_edges - y) * (0.7071067811865475 / v_sigma)))
    probs = cdf[..., 1:] - cdf[..., :-1]
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    log_q = torch.log_softmax(v_logits.float(), dim=-1)
    loss = -(probs * log_q).sum(dim=-1).mean()
    with torch.no_grad():
        v_exp = (log_q.exp() * v_support).sum(dim=-1)
        v_mse = 0.5 * (v_exp - targets.float()).pow(2).mean()
    return loss, v_mse


def ppo_minibatch_loss(
    model: SwordActorCritic,
    obs: torch.Tensor,
    actions: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    ret: torch.Tensor,
    cfg: PPOConfig,
    adv_mean: torch.Tensor,
    adv_std: torch.Tensor,
    ent_coef: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    logits, v_raw = model.forward_train(obs)
    dist = FactorizedCategorical(logits, model.nvec)
    logp = dist.log_prob(actions)
    entropy = dist.entropy().mean()

    if cfg.adv_norm == "minibatch":
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
    elif cfg.adv_norm == "rollout":
        adv_n = (adv - adv_mean) / (adv_std + 1e-8)
    else:
        adv_n = adv

    log_ratio = logp - old_logp
    ratio = torch.exp(log_ratio)
    surr1 = ratio * adv_n
    surr2 = torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip) * adv_n
    policy_loss = -torch.min(surr1, surr2).mean()

    if model.v_edges is not None:
        v_loss, v_mse = hl_gauss_loss(v_raw, ret, model.v_edges, model.v_support, model.v_sigma)
    else:
        v_loss = 0.5 * (v_raw.float() - ret.float()).pow(2).mean()
        v_mse = v_loss.detach()

    loss = policy_loss + cfg.vf_coef * v_loss - ent_coef * entropy

    with torch.no_grad():
        info = {
            "policy_loss": policy_loss.detach(),
            "value_loss":  v_loss.detach(),
            "value_mse":   v_mse.detach(),
            "entropy":     entropy.detach(),
            "approx_kl":   ((ratio - 1.0) - log_ratio).mean(),
            "clip_frac":   ((ratio - 1.0).abs() > cfg.clip).float().mean(),
        }
    return loss, info


class GraphedPPOUpdater:
    """Captures one complete PPO minibatch step (gather -> forward -> backward -> clip -> AdamW)
    as a single CUDA Graph and replays it across epochs & minibatches."""

    def __init__(self, model: SwordActorCritic, opt: torch.optim.Optimizer, buf: RolloutBuffer, cfg: PPOConfig):
        self.model = model
        self.opt = opt
        self.buf = buf
        self.cfg = cfg

        dev = buf.obs.device
        self.total_samples = buf.T * buf.N
        assert self.total_samples % cfg.minibatches == 0, (
            f"T*N ({self.total_samples}) must be divisible by minibatches ({cfg.minibatches})"
        )
        self.mb_size = self.total_samples // cfg.minibatches

        # Persistent flat views of RolloutBuffer
        self._obs_flat  = buf.obs.view(self.total_samples, buf.obs_dim)
        self._act_flat  = buf.actions.view(self.total_samples, buf.act_dim)
        self._logp_flat = buf.logp.view(self.total_samples)
        self._adv_flat  = buf.adv.view(self.total_samples)
        self._ret_flat  = buf.ret.view(self.total_samples)

        # Static graph input scalars & minibatch indices (updated via .copy_ before each replay)
        self.mb_idx   = torch.zeros(self.mb_size, dtype=torch.long, device=dev)
        self.adv_mean = torch.zeros((), dtype=torch.float32, device=dev)
        self.adv_std  = torch.ones((), dtype=torch.float32, device=dev)
        self.ent_coef = torch.tensor(cfg.ent_coef, dtype=torch.float32, device=dev)

        self.params = [p for p in model.parameters() if p.requires_grad]

        # Ensure capturable tensor LRs so LR schedules can update in-place WITHOUT re-capturing the graph!
        for g in opt.param_groups:
            g["capturable"] = True
            if not torch.is_tensor(g["lr"]):
                g["lr"] = torch.tensor(float(g["lr"]), dtype=torch.float32, device=dev)

        def _step_body() -> Dict[str, torch.Tensor]:
            opt.zero_grad(set_to_none=False)
            obs  = self._obs_flat.index_select(0, self.mb_idx)
            acts = self._act_flat.index_select(0, self.mb_idx)
            logp = self._logp_flat.index_select(0, self.mb_idx)
            adv  = self._adv_flat.index_select(0, self.mb_idx)
            ret  = self._ret_flat.index_select(0, self.mb_idx)

            loss, info = ppo_minibatch_loss(
                model, obs, acts, logp, adv, ret, cfg,
                self.adv_mean, self.adv_std, self.ent_coef,
            )
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm)
            opt.step()
            info["grad_norm"] = grad_norm.detach()
            return info

        # Snapshot weights & optimizer state around warm-up + capture so initial state is untouched
        snap_p = [p.detach().clone() for p in self.params]
        snap_s = {
            id(p): {k: (v.clone() if torch.is_tensor(v) else v) for k, v in opt.state[p].items()}
            for p in self.params if p in opt.state
        }

        self.mb_idx.copy_(torch.arange(self.mb_size, device=dev))
        side = torch.cuda.Stream(device=dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for _ in range(3):
                _step_body()
        torch.cuda.current_stream(dev).wait_stream(side)
        torch.cuda.synchronize(dev)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._static_info = _step_body()

        # Restore exact pre-capture weights & optimizer state
        with torch.no_grad():
            for p, s in zip(self.params, snap_p):
                p.copy_(s)
            for p in self.params:
                st = opt.state.get(p)
                if st is None:
                    continue
                old = snap_s.get(id(p))
                for k, v in st.items():
                    if torch.is_tensor(v):
                        if old is not None and k in old:
                            v.copy_(old[k])
                        else:
                            v.zero_()
        torch.cuda.synchronize(dev)

    def set_lr(self, lr: float) -> None:
        for g in self.opt.param_groups:
            target = lr * self.cfg.critic_lr_mult if g.get("role") == "v" else lr
            if torch.is_tensor(g["lr"]):
                g["lr"].fill_(target)
            else:
                g["lr"] = target

    def set_ent_coef(self, ent_coef: float) -> None:
        self.ent_coef.fill_(ent_coef)

    def update(self) -> Dict[str, torch.Tensor]:
        dev = self.buf.obs.device
        self.adv_mean.copy_(self.buf.adv.mean())
        self.adv_std.copy_(self.buf.adv.std())

        acc: Dict[str, torch.Tensor] = {}
        n_mb = 0
        for _ in range(self.cfg.epochs):
            perm = torch.randperm(self.total_samples, device=dev)
            for i in range(self.cfg.minibatches):
                self.mb_idx.copy_(perm[i * self.mb_size : (i + 1) * self.mb_size])
                self.graph.replay()
                for k, v in self._static_info.items():
                    acc[k] = acc[k] + v if k in acc else v.clone()
                n_mb += 1

        out = {k: v / float(n_mb) for k, v in acc.items()}
        var_ret = self.buf.ret.var()
        out["explained_var"] = 1.0 - (self.buf.ret - self.buf.values).var() / (var_ret + 1e-8)
        return out


class EagerPPOUpdater:
    """Reference eager PPO updater (identical math, no CUDA Graph)."""

    def __init__(self, model: SwordActorCritic, opt: torch.optim.Optimizer, buf: RolloutBuffer, cfg: PPOConfig):
        self.model = model
        self.opt = opt
        self.buf = buf
        self.cfg = cfg
        self.total_samples = buf.T * buf.N
        self.mb_size = self.total_samples // cfg.minibatches
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.ent_coef = torch.tensor(cfg.ent_coef, dtype=torch.float32, device=buf.obs.device)

    def set_lr(self, lr: float) -> None:
        for g in self.opt.param_groups:
            target = lr * self.cfg.critic_lr_mult if g.get("role") == "v" else lr
            if torch.is_tensor(g["lr"]):
                g["lr"].fill_(target)
            else:
                g["lr"] = target

    def set_ent_coef(self, ent_coef: float) -> None:
        self.ent_coef.fill_(ent_coef)

    def update(self) -> Dict[str, torch.Tensor]:
        buf, cfg = self.buf, self.cfg
        dev = buf.obs.device
        obs_f  = buf.obs.view(self.total_samples, buf.obs_dim)
        act_f  = buf.actions.view(self.total_samples, buf.act_dim)
        logp_f = buf.logp.view(self.total_samples)
        adv_f  = buf.adv.view(self.total_samples)
        ret_f  = buf.ret.view(self.total_samples)
        adv_mean = buf.adv.mean()
        adv_std  = buf.adv.std()

        acc: Dict[str, torch.Tensor] = {}
        n_mb = 0
        for _ in range(cfg.epochs):
            perm = torch.randperm(self.total_samples, device=dev)
            for i in range(cfg.minibatches):
                idx = perm[i * self.mb_size : (i + 1) * self.mb_size]
                self.opt.zero_grad(set_to_none=True)
                loss, info = ppo_minibatch_loss(
                    self.model,
                    obs_f.index_select(0, idx),
                    act_f.index_select(0, idx),
                    logp_f.index_select(0, idx),
                    adv_f.index_select(0, idx),
                    ret_f.index_select(0, idx),
                    cfg, adv_mean, adv_std, self.ent_coef,
                )
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm)
                self.opt.step()
                info["grad_norm"] = grad_norm.detach()
                for k, v in info.items():
                    acc[k] = acc[k] + v if k in acc else v.clone()
                n_mb += 1

        out = {k: v / float(n_mb) for k, v in acc.items()}
        var_ret = buf.ret.var()
        out["explained_var"] = 1.0 - (buf.ret - buf.values).var() / (var_ret + 1e-8)
        return out
