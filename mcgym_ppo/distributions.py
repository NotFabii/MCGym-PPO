"""High-throughput padded FactorizedCategorical distribution on GPU.

All discrete heads with varying cardinalities (e.g. 3, 3, 2, 2, 2, 2, 11, 7) are packed into
one padded [..., num_heads, max_k] tensor with -inf padding. This reduces sampling, log_prob,
and entropy from ~60 separate Python/CUDA kernel launches down to a handful of fused ops —
critical for minimizing Windows WDDM launch overhead and enabling clean CUDA Graph capture.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

_LAYOUT_CACHE: Dict[Tuple[Tuple[int, ...], torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_layout(nvec: Tuple[int, ...], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (nvec, device)
    cached = _LAYOUT_CACHE.get(key)
    if cached is not None:
        return cached

    kmax = max(nvec)
    total = sum(nvec)
    idx = torch.full((len(nvec), kmax), total, dtype=torch.long)
    offset = 0
    for i, k in enumerate(nvec):
        idx[i, :k] = torch.arange(offset, offset + k)
        offset += k
    idx_dev = idx.to(device)
    pad_dev = idx_dev == total
    _LAYOUT_CACHE[key] = (idx_dev, pad_dev)
    return idx_dev, pad_dev


class FactorizedCategorical:
    """Conditionally independent multi-head categorical distribution."""

    def __init__(self, logits: torch.Tensor, nvec: Tuple[int, ...]):
        self.nvec = tuple(nvec)
        if len(self.nvec) == 1:
            self.pad = None
            self.lp = F.log_softmax(logits.float(), dim=-1).unsqueeze(-2)
            return

        idx, self.pad = _get_layout(self.nvec, logits.device)
        neg_inf = logits.new_full((*logits.shape[:-1], 1), float("-inf"), dtype=torch.float32)
        ext = torch.cat([logits.float(), neg_inf], dim=-1)
        # index_select has a plain index_add backward (much faster than advanced indexing sort)
        sel = ext.index_select(-1, idx.view(-1))
        self.lp = F.log_softmax(sel.view(*logits.shape[:-1], *idx.shape), dim=-1)

    def sample(self) -> torch.Tensor:
        """Graph-safe Gumbel-max sampling using CUDA's Philox RNG."""
        u = torch.rand_like(self.lp).clamp_(1e-20, 1.0)
        return torch.argmax(self.lp - torch.log(-torch.log(u)), dim=-1).to(torch.int16)

    def mode(self) -> torch.Tensor:
        """Deterministic argmax action for evaluation."""
        return torch.argmax(self.lp, dim=-1).to(torch.int16)

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.lp.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1).sum(-1)

    def entropy(self) -> torch.Tensor:
        if self.pad is None:
            return -(self.lp.exp() * self.lp).sum(dim=(-1, -2))
        lp_zero = self.lp.masked_fill(self.pad, 0.0)
        probs = lp_zero.exp().masked_fill(self.pad, 0.0)
        return -(probs * lp_zero).sum(dim=(-1, -2))
