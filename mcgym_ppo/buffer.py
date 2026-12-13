"""Pre-allocated GPU RolloutBuffer and CUDA-Graphed rollout policy."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .distributions import FactorizedCategorical
from .model import SwordActorCritic


class RolloutBuffer:
    """All rollout tensors pre-allocated once on GPU (zero per-step allocations)."""

    def __init__(
        self,
        horizon: int,
        n_learn: int,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        obs_dtype: torch.dtype = torch.bfloat16,
    ):
        self.T = int(horizon)
        self.N = int(n_learn)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.device = device

        f32 = dict(device=device, dtype=torch.float32)
        self.obs        = torch.zeros((self.T, self.N, self.obs_dim), device=device, dtype=obs_dtype)
        self.actions    = torch.zeros((self.T, self.N, self.act_dim), device=device, dtype=torch.int16)
        self.logp       = torch.zeros((self.T, self.N), **f32)
        self.values     = torch.zeros((self.T, self.N), **f32)
        self.rewards    = torch.zeros((self.T, self.N), **f32)
        self.terminated = torch.zeros((self.T, self.N), device=device, dtype=torch.bool)
        self.truncated  = torch.zeros((self.T, self.N), device=device, dtype=torch.bool)
        self.last_value = torch.zeros((self.N,), **f32)
        self.adv        = torch.zeros((self.T, self.N), **f32)
        self.ret        = torch.zeros((self.T, self.N), **f32)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in vars(self).values() if isinstance(t, torch.Tensor))


class EagerPolicy:
    """Reference eager rollout inference path (no CUDA Graph)."""

    def __init__(self, model: SwordActorCritic):
        self.model = model

    @torch.no_grad()
    def sync(self) -> None:
        pass

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.model.forward_rollout(obs)
        dist = FactorizedCategorical(logits, self.model.nvec)
        action = dist.sample()
        return action, dist.log_prob(action), value

    @torch.no_grad()
    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.model.value(obs)


class GraphedPolicy:
    """Captures rollout forward + Gumbel-max sampling + log_prob + value as ONE CUDA Graph.

    Under BF16, maintains a synced BF16-weighted inference copy (`sync()` once per rollout)
    so the CUDA Graph never re-casts FP32 master weights on every rollout step.
    """

    def __init__(
        self,
        model: SwordActorCritic,
        n_batch: int,
        obs_dim: int,
        device: torch.device,
        obs_dtype: torch.dtype = torch.bfloat16,
    ):
        self.src = model
        self.n_batch = int(n_batch)
        self.device = device
        self.inf_model = model.make_inference_copy() if model.amp_dtype is not None else model
        self.static_obs = torch.zeros((self.n_batch, obs_dim), device=device, dtype=obs_dtype)

        def _act_fn(x: torch.Tensor):
            logits, val = self.inf_model.forward_rollout(x)
            dist = FactorizedCategorical(logits, self.inf_model.nvec)
            act = dist.sample()
            return act, dist.log_prob(act), val

        was_training = self.inf_model.training
        self.inf_model.eval()

        # Warm-up on side stream before CUDA Graph capture
        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(3):
                _act_fn(self.static_obs)
                self.inf_model.value(self.static_obs)
        torch.cuda.current_stream(device).wait_stream(side)

        self.g_act = torch.cuda.CUDAGraph()
        self.g_val = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.graph(self.g_act):
                self._out_act = _act_fn(self.static_obs)
            with torch.cuda.graph(self.g_val, pool=self.g_act.pool()):
                self._out_val = self.inf_model.value(self.static_obs)

        self.inf_model.train(was_training)

    @torch.no_grad()
    def sync(self) -> None:
        if self.inf_model is not self.src:
            self.src.sync_inference_copy(self.inf_model)

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.static_obs.copy_(obs)
        self.g_act.replay()
        return self._out_act

    @torch.no_grad()
    def value(self, obs: torch.Tensor) -> torch.Tensor:
        self.static_obs.copy_(obs)
        self.g_val.replay()
        return self._out_val
