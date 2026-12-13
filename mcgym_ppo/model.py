"""SimBa Pre-RMSNorm SwiGLU Actor + Wide HL-Gauss Distributional Critic.

Design choices proven in high-speed GPU RL:
  - Separate Actor and Critic trunks (eliminates actor-critic gradient interference).
  - SimBa / BRO Pre-RMSNorm SwiGLU residual blocks with depth-scaled output projections
    for stable long-horizon self-play scaling without feature rank collapse.
  - HL-Gauss distributional critic (Farebrother et al., ICML 2024) over [vmin, vmax]
    to prevent value plasticity collapse and bimodal win/loss MSE distortion.
  - Native BF16 autocast for Ada/Ampere/Blackwell TensorCores, keeping final action logits
    and HL-Gauss value expectations in FP32.
"""
from __future__ import annotations

import copy
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .actions import get_kit_nvec
from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.w_gate_up = nn.Linear(d, 2 * ff, bias=False)
        self.w_down = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


class SimBaResBlock(nn.Module):
    """Pre-RMSNorm SwiGLU residual block with 1/sqrt(2*L) scaled output init."""

    def __init__(self, width: int, n_blocks: int):
        super().__init__()
        self.norm = RMSNorm(width)
        self.ffn = SwiGLU(width, width)
        scale = 1.0 / math.sqrt(2.0 * max(1, n_blocks))
        nn.init.normal_(self.ffn.w_down.weight, std=0.02 * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ffn(self.norm(x))


class SimBaTrunk(nn.Module):
    def __init__(self, in_dim: int, width: int, n_blocks: int):
        super().__init__()
        self.in_norm = RMSNorm(in_dim)
        self.in_proj = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList([SimBaResBlock(width, n_blocks) for _ in range(n_blocks)])
        self.final_norm = RMSNorm(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(self.in_norm(x))
        for blk in self.blocks:
            h = blk(h)
        return self.final_norm(h)


class SwordActorCritic(nn.Module):
    """Separate SimBa Actor & SimBa HL-Gauss Critic for MCSim Sword PvP."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.obs_dim = int(cfg.obs_dim)
        self.nvec = get_kit_nvec(cfg.kit)
        self.logit_dim = sum(self.nvec)
        self.amp_dtype = torch.bfloat16 if cfg.amp == "bf16" else None

        # Actor
        self.pi_trunk = SimBaTrunk(self.obs_dim, cfg.actor_width, cfg.actor_blocks)
        self.pi_head = nn.Linear(cfg.actor_width, self.logit_dim)
        nn.init.normal_(self.pi_head.weight, std=0.01)
        nn.init.zeros_(self.pi_head.bias)

        # Critic
        self.v_trunk = SimBaTrunk(self.obs_dim, cfg.critic_width, cfg.critic_blocks)
        self.critic_bins = int(cfg.critic_bins)
        if self.critic_bins > 0:
            self.v_head = nn.Linear(cfg.critic_width, self.critic_bins)
            edges = torch.linspace(cfg.critic_vmin, cfg.critic_vmax, self.critic_bins + 1, dtype=torch.float32)
            centers = 0.5 * (edges[:-1] + edges[1:])
            bin_w = (cfg.critic_vmax - cfg.critic_vmin) / float(self.critic_bins)
            self.v_sigma = float(cfg.critic_sigma) if cfg.critic_sigma > 0.0 else 0.75 * bin_w
            self.register_buffer("v_edges", edges)
            self.register_buffer("v_support", centers)
        else:
            self.v_head = nn.Linear(cfg.critic_width, 1)
            self.v_sigma = 0.0
            self.v_edges = None
            self.v_support = None
        nn.init.normal_(self.v_head.weight, std=0.01)
        nn.init.zeros_(self.v_head.bias)

    def actor_logits(self, obs: torch.Tensor) -> torch.Tensor:
        if self.amp_dtype is not None and obs.is_cuda:
            with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                z = self.pi_trunk(obs)
            return F.linear(z.float(), self.pi_head.weight.float(), self.pi_head.bias.float())
        z = self.pi_trunk(obs.float())
        return self.pi_head(z)

    def critic_raw(self, obs: torch.Tensor) -> torch.Tensor:
        """Returns [..., bins] logits if HL-Gauss else [...] scalar values (FP32)."""
        if self.amp_dtype is not None and obs.is_cuda:
            with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                z = self.v_trunk(obs)
            out = F.linear(z.float(), self.v_head.weight.float(), self.v_head.bias.float())
        else:
            z = self.v_trunk(obs.float())
            out = self.v_head(z)
        return out if self.critic_bins > 0 else out.squeeze(-1)

    def value_from_raw(self, v_raw: torch.Tensor) -> torch.Tensor:
        if self.critic_bins > 0:
            probs = torch.softmax(v_raw.float(), dim=-1)
            return (probs * self.v_support).sum(dim=-1)
        return v_raw.float()

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value_from_raw(self.critic_raw(obs))

    def forward_train(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (logits [..., 32], v_raw [..., bins] or [...])."""
        return self.actor_logits(obs), self.critic_raw(obs)

    def forward_rollout(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (logits [..., 32], scalar value [...])."""
        return self.actor_logits(obs), self.value(obs)

    def make_inference_copy(self) -> "SwordActorCritic":
        """Create a BF16-weighted inference copy for CUDA-Graphed rollouts (avoids per-step FP32->BF16 casts)."""
        inf = copy.deepcopy(self)
        inf.eval()
        for p in inf.parameters():
            p.requires_grad_(False)
        if self.amp_dtype is not None:
            # Cast trunk Linear weights to BF16 while keeping RMSNorm and output heads in FP32
            for trunk in (inf.pi_trunk, inf.v_trunk):
                for m in trunk.modules():
                    if isinstance(m, nn.Linear):
                        m.weight.data = m.weight.data.to(self.amp_dtype)
                        if m.bias is not None:
                            m.bias.data = m.bias.data.to(self.amp_dtype)
        return inf

    @torch.no_grad()
    def sync_inference_copy(self, inf: "SwordActorCritic") -> None:
        for dst, src in zip(inf.parameters(), self.parameters()):
            dst.copy_(src)
        for dst, src in zip(inf.buffers(), self.buffers()):
            dst.copy_(src)

    def parameter_groups(self, lr: float, critic_lr_mult: float, weight_decay: float):
        """Build decoupled AdamW parameter groups: decay only on 2D+ Linear weights, separate critic LR."""
        pi_decay, pi_nodecay = [], []
        v_decay, v_nodecay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_v = name.startswith(("v_trunk.", "v_head."))
            use_decay = (p.ndim >= 2) and not name.endswith(("bias",))
            if is_v:
                (v_decay if use_decay else v_nodecay).append(p)
            else:
                (pi_decay if use_decay else pi_nodecay).append(p)
        v_lr = lr * critic_lr_mult
        groups = []
        if pi_decay:
            groups.append({"params": pi_decay, "lr": lr, "weight_decay": weight_decay, "role": "pi"})
        if pi_nodecay:
            groups.append({"params": pi_nodecay, "lr": lr, "weight_decay": 0.0, "role": "pi"})
        if v_decay:
            groups.append({"params": v_decay, "lr": v_lr, "weight_decay": weight_decay, "role": "v"})
        if v_nodecay:
            groups.append({"params": v_nodecay, "lr": v_lr, "weight_decay": 0.0, "role": "v"})
        return groups
