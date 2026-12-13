"""FP32 Generalized Advantage Estimation (GAE) + CUDA-Graphed GAE.

Capturing the T-step backward loop as ONE CUDA Graph eliminates ~600 tiny WDDM kernel
launches per iteration on Windows, reducing GAE overhead from ~25-30 ms down to <0.5 ms.
"""
from __future__ import annotations

from typing import Tuple

import torch

from .buffer import RolloutBuffer


@torch.no_grad()
def compute_gae(
    rewards: torch.Tensor,     # [T, N]
    values: torch.Tensor,      # [T, N]
    last_value: torch.Tensor,  # [N]
    terminated: torch.Tensor,  # [T, N] bool
    truncated: torch.Tensor,   # [T, N] bool
    gamma: float,
    lam: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute raw (unnormalized) advantages and TD(lambda) returns on GPU in FP32.

    - terminated: bootstrap = 0, continuation = 0 (true terminal kill/death)
    - truncated:  bootstrap = values[t] (time-limit truncation; continuation = 0)
    - ongoing:    bootstrap = next_v, continuation = 1
    """
    T = rewards.shape[0]
    adv = torch.empty_like(rewards, dtype=torch.float32)
    running = torch.zeros_like(last_value, dtype=torch.float32)
    zero_v = torch.zeros_like(last_value, dtype=torch.float32)

    for t in range(T - 1, -1, -1):
        next_v = values[t + 1] if t + 1 < T else last_value
        term_t = terminated[t]
        trnc_t = truncated[t]
        done_t = term_t | trnc_t
        # For time-limit truncation in symmetric auto-reset envs, bootstrap from current V_t
        # rather than the post-reset observation value; for true termination bootstrap 0.
        v_boot = torch.where(done_t, torch.where(term_t, zero_v, values[t]), next_v)
        delta = rewards[t].float() + gamma * v_boot.float() - values[t].float()
        running = delta + gamma * lam * (~done_t).float() * running
        adv[t] = running

    return adv, adv + values.float()


class GraphedGAE:
    """Captures `compute_gae` on a persistent RolloutBuffer as ONE CUDA Graph."""

    def __init__(self, buf: RolloutBuffer, gamma: float, lam: float):
        self.buf = buf
        dev = buf.rewards.device
        args = (buf.rewards, buf.values, buf.last_value, buf.terminated, buf.truncated, gamma, lam)

        side = torch.cuda.Stream(device=dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            compute_gae(*args)
        torch.cuda.current_stream(dev).wait_stream(side)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            adv, ret = compute_gae(*args)
            buf.adv.copy_(adv)
            buf.ret.copy_(ret)

    def __call__(self) -> None:
        self.graph.replay()
