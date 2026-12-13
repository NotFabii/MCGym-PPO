"""Evaluate a trained MCGym-PPO checkpoint against Scripted W-Tapper or another checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mcgym_ppo import ModelConfig, SwordActorCritic, evaluate_vs_scripted, export_policy_mcgym, export_policy_onnx
from mcgym_ppo.actions import SWORD_NUM_HEADS
from mcgym_ppo.config import EnvConfig
from mcgym_ppo.distributions import FactorizedCategorical
from mcgym_ppo.env import MCSimSwordEnv
from mcgym_ppo.rewards import FLAG_DIED, FLAG_KILLED_OPPONENT


def load_model(ckpt_path: Path, device: torch.device) -> SwordActorCritic:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m_dict = dict(ckpt["config"]["model"])
    m_dict.setdefault("kit", ckpt["config"].get("env", {}).get("kit", "sword"))
    mcfg = ModelConfig(**m_dict)
    model = SwordActorCritic(mcfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


@torch.no_grad()
def head_to_head(m0: SwordActorCritic, m1: SwordActorCritic, device: torch.device, n_envs: int, n_steps: int, deterministic: bool = False) -> None:
    kit = getattr(m0.cfg, "kit", "sword").lower()
    env = MCSimSwordEnv(EnvConfig(kit=kit, n_envs=n_envs, max_ticks=1200 if kit == "diapot" else 800, seed=12345), device)
    obs = env.reset()
    p0_idx = torch.arange(0, 2 * n_envs, 2, device=device)
    p1_idx = torch.arange(1, 2 * n_envs, 2, device=device)
    all_act = torch.zeros((2 * n_envs, env.act_dim), dtype=torch.int16, device=device)
    w0 = w1 = 0.0
    for _ in range(n_steps):
        d0 = FactorizedCategorical(m0.actor_logits(obs[p0_idx]), m0.nvec)
        d1 = FactorizedCategorical(m1.actor_logits(obs[p1_idx]), m1.nvec)
        a0 = d0.mode() if deterministic else d0.sample()
        a1 = d1.mode() if deterministic else d1.sample()
        all_act[p0_idx] = a0
        all_act[p1_idx] = a1
        obs, _, _, _, flags = env.step(all_act)
        f0 = flags[p0_idx].int()
        w0 += float(((f0 & FLAG_KILLED_OPPONENT) != 0).sum().item())
        w1 += float(((f0 & FLAG_DIED) != 0).sum().item())
    stats = env.pop_stats()
    env.close()
    print(f"H2H Result: Model A {w0/(max(1.0,w0+w1))*100:.1f}% ({int(w0)}W - {int(w1)}L) | "
          f"hit_acc={stats['hit_acc']*100:.1f}% crit={stats['crit_rate']*100:.1f}% dps={stats['dps']:.2f}")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate MCGym-PPO checkpoints")
    p.add_argument("ckpt", type=Path, help="Path to checkpoint .pt")
    p.add_argument("--vs", type=Path, default=None, help="Optional opponent checkpoint .pt (default: Scripted W-Tapper)")
    p.add_argument("--n-envs", type=int, default=1024)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--export-onnx", type=Path, default=None, help="Optionally export actor to ONNX path")
    p.add_argument("--export-mcgym", type=Path, default=None, help="Optionally export actor to compact .mcgym binary for MCGym-Horizon")
    p.add_argument("--fp16", action="store_true", help="Use FP16 weights for --export-mcgym (~825 KB)")
    p.add_argument("--export-only", action="store_true", help="Skip arena evaluation after exporting")
    p.add_argument("--device", type=str, default="cuda:0")
    a = p.parse_args()

    dev = torch.device(a.device)
    m0 = load_model(a.ckpt, dev)

    if a.export_onnx is not None:
        export_policy_onnx(m0, a.export_onnx)
        print(f"Exported actor ONNX -> {a.export_onnx}")

    if a.export_mcgym is not None:
        export_policy_mcgym(m0, a.export_mcgym, fp16=a.fp16)
        print(f"Exported actor MCGym binary -> {a.export_mcgym} ({a.export_mcgym.stat().st_size:,} bytes)")

    if a.export_only:
        return

    if a.vs is not None:
        m1 = load_model(a.vs, dev)
        head_to_head(m0, m1, dev, a.n_envs, a.steps, deterministic=a.deterministic)
    else:
        res = evaluate_vs_scripted(m0, dev, n_envs=a.n_envs, n_steps=a.steps, deterministic=a.deterministic)
        print(
            f"Eval vs Scripted W-Tapper: winrate={res['eval_winrate']*100:.1f}% "
            f"({int(res['eval_wins'])}W - {int(res['eval_losses'])}L) | "
            f"acc={res['eval_hit_acc']*100:.1f}% crit={res['eval_crit_rate']*100:.1f}% dps={res['eval_dps']:.2f}"
        )


if __name__ == "__main__":
    main()
