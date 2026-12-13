"""CLI entrypoint for training Modern Minecraft Sword PvP agents with MCGym-PPO."""
from __future__ import annotations

import argparse

from mcgym_ppo import EnvConfig, ModelConfig, PPOConfig, TrainConfig, Trainer


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(description="MCGym-PPO: GPU-Resident PPO Trainer for MCSim Sword PvP")
    # Env & Rewards
    p.add_argument("--kit", choices=["sword", "axe", "diapot"], default="sword", help="PvP kit preset")
    p.add_argument("--n-envs", type=int, default=4096, help="Parallel 1v1 CUDA arenas")
    p.add_argument("--tick-skip", type=int, default=1, help="Physics ticks per policy decision")
    p.add_argument("--max-ticks", type=int, default=None, help="Max duel ticks before truncation (auto per kit)")
    p.add_argument("--no-regen", action="store_true", help="Disable vanilla FoodData natural regen")
    p.add_argument(
        "--kdo",
        action="store_true",
        help="Kill/Death Only (KDO) pure sparse terminal reward mode (zero damage/crit/shaping rewards)",
    )
    p.add_argument("--w-kill", type=float, default=None, help="Override kill reward weight")
    p.add_argument("--w-timeout", type=float, default=None, help="Override anti-stall timeout penalty")
    p.add_argument("--seed", type=int, default=42)
    # Model
    p.add_argument("--actor-width", type=int, default=256)
    p.add_argument("--actor-blocks", type=int, default=2)
    p.add_argument("--critic-width", type=int, default=256)
    p.add_argument("--critic-blocks", type=int, default=2)
    p.add_argument("--critic-bins", type=int, default=51, help="HL-Gauss bins (0 = scalar MSE)")
    p.add_argument("--amp", choices=["bf16", "none"], default="bf16")
    # PPO
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--minibatches", type=int, default=16)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lr-final", type=float, default=5e-5)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--ent-coef-final", type=float, default=0.001)
    p.add_argument("--pool-frac", type=float, default=0.25)
    p.add_argument("--pool-scripted-prob", type=float, default=0.35)
    p.add_argument("--pool-scripted-final", type=float, default=0.05)
    p.add_argument("--no-graphs", action="store_true", help="Disable CUDA Graphs (eager debug mode)")
    p.add_argument("--w-time-penalty", type=float, default=0.0, help="Per-tick time cost to prevent passive mirror standoffs in long KDO kits")
    # Run
    p.add_argument("--total-steps", type=int, default=50_000_000, help="Total learner agent-steps")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--ckpt-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--out-dir", type=str, default="runs/sword_v1")
    p.add_argument("--resume", type=str, default="")
    p.add_argument(
        "--reset-opt",
        action="store_true",
        help="Reset optimizer state & LR/entropy schedule when resuming (ideal for dense -> KDO transitions)",
    )
    p.add_argument("--device", type=str, default="cuda:0")

    a = p.parse_args()
    default_ticks = {"sword": 1200, "axe": 2400, "diapot": 3600}[a.kit]
    obs_dim = 44 if a.kit == "sword" else 76
    env_cfg = EnvConfig(
        kit=a.kit,
        n_envs=a.n_envs,
        tick_skip=a.tick_skip,
        max_ticks=default_ticks if a.max_ticks is None else a.max_ticks,
        enable_natural_regen=not a.no_regen,
        seed=a.seed,
    )
    env_cfg.w_time_penalty = a.w_time_penalty
    if a.kdo:
        # Pure Kill/Death Only (KDO): zero intermediate damage, crit, KB, or shaping rewards
        env_cfg.w_kill = 15.0 if a.w_kill is None else a.w_kill
        env_cfg.aggression_bias = 0.0
        env_cfg.w_timeout = 3.0 if a.w_timeout is None else a.w_timeout
        env_cfg.w_damage = 0.0
        env_cfg.w_crit_bonus = 0.0
        env_cfg.w_sprint_kb_bonus = 0.0
        env_cfg.w_approach = 0.0
        env_cfg.w_out_of_combat = 0.0
        env_cfg.w_aim = 0.0
        env_cfg.w_whiff = 0.0
        env_cfg.shaping_decay_start = 0
        env_cfg.shaping_decay_iters = 1
        env_cfg.shaping_final = 0.0
    else:
        if a.w_kill is not None:
            env_cfg.w_kill = a.w_kill
        if a.w_timeout is not None:
            env_cfg.w_timeout = a.w_timeout

    return TrainConfig(
        env=env_cfg,
        model=ModelConfig(
            kit=a.kit,
            obs_dim=obs_dim,
            actor_width=a.actor_width,
            actor_blocks=a.actor_blocks,
            critic_width=a.critic_width,
            critic_blocks=a.critic_blocks,
            critic_bins=a.critic_bins,
            amp=a.amp,
        ),
        ppo=PPOConfig(
            horizon=a.horizon,
            epochs=a.epochs,
            minibatches=a.minibatches,
            gamma=a.gamma,
            lam=a.lam,
            lr=a.lr,
            lr_final=a.lr_final,
            ent_coef=a.ent_coef,
            ent_coef_final=a.ent_coef_final,
            pool_frac=a.pool_frac,
            pool_scripted_prob=a.pool_scripted_prob,
            pool_scripted_final=a.pool_scripted_final,
            graph_rollout=not a.no_graphs,
            graph_gae=not a.no_graphs,
            graph_update=not a.no_graphs,
        ),
        device=a.device,
        total_steps=a.total_steps,
        log_every=a.log_every,
        ckpt_every=a.ckpt_every,
        eval_every=a.eval_every,
        out_dir=a.out_dir,
        resume=a.resume,
        reset_optimizer=a.reset_opt,
    )


if __name__ == "__main__":
    cfg = parse_args()
    Trainer(cfg).train()
