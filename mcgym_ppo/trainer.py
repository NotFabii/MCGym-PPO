"""End-to-end GPU-resident PPO Trainer for MCSim Sword PvP."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, Optional

import torch

from .actions import PITCH_BINS_DEG, SWORD_NUM_HEADS, YAW_BINS_DEG
from .buffer import EagerPolicy, GraphedPolicy, RolloutBuffer
from .config import EnvConfig, TrainConfig
from .distributions import FactorizedCategorical
from .env import MCSimSwordEnv
from .gae import GraphedGAE, compute_gae
from .model import SwordActorCritic
from .opponent_pool import OpponentPool, scripted_wtap_actions_gpu
from .ppo import EagerPPOUpdater, GraphedPPOUpdater, build_optimizer
from .rewards import FLAG_DIED, FLAG_KILLED_OPPONENT


@torch.no_grad()
def evaluate_vs_scripted(
    model: SwordActorCritic,
    device: torch.device,
    n_envs: int = 512,
    n_steps: int = 0,
    seed: int = 99999,
    deterministic: bool = False,
) -> Dict[str, float]:
    """Run a fast GPU head-to-head match: Learner (P0) vs Scripted Bot for model's kit (P1)."""
    kit = getattr(model.cfg, "kit", "sword").lower()
    if n_steps <= 0:
        n_steps = {"sword": 400, "axe": 700, "diapot": 1800}.get(kit, 400)
    eval_cfg = EnvConfig(
        kit=kit,
        n_envs=n_envs,
        max_ticks=2400 if kit == "diapot" else 1200,
        seed=seed,
        enable_natural_regen=True,
    )
    eval_env = MCSimSwordEnv(eval_cfg, device)
    yaw_bins = torch.tensor(YAW_BINS_DEG, dtype=torch.float32, device=device)
    pitch_bins = torch.tensor(PITCH_BINS_DEG, dtype=torch.float32, device=device)

    was_training = model.training
    model.eval()
    obs = eval_env.reset()  # [2*n_envs, obs_dim]
    p0_idx = torch.arange(0, 2 * n_envs, 2, device=device)
    p1_idx = torch.arange(1, 2 * n_envs, 2, device=device)
    all_act = torch.zeros((2 * n_envs, eval_env.act_dim), dtype=torch.int16, device=device)

    wins = torch.zeros((), dtype=torch.float32, device=device)
    losses = torch.zeros((), dtype=torch.float32, device=device)

    for _ in range(n_steps):
        logits = model.actor_logits(obs[p0_idx])
        dist = FactorizedCategorical(logits, model.nvec)
        a0 = dist.mode() if deterministic else dist.sample()
        a1 = scripted_wtap_actions_gpu(obs[p1_idx], yaw_bins, pitch_bins, kit=kit)
        all_act[p0_idx] = a0
        all_act[p1_idx] = a1

        obs, _, _, _, hit_flags = eval_env.step(all_act)
        f0 = hit_flags[p0_idx].int()
        wins += ((f0 & FLAG_KILLED_OPPONENT) != 0).float().sum()
        losses += ((f0 & FLAG_DIED) != 0).float().sum()

    stats = eval_env.pop_stats()
    eval_env.close()
    model.train(was_training)

    w = float(wins.item())
    l = float(losses.item())
    return {
        "eval_winrate": w / max(1.0, w + l),
        "eval_wins": w,
        "eval_losses": l,
        "eval_hit_acc": stats["hit_acc"],
        "eval_crit_rate": stats["crit_rate"],
        "eval_dps": stats["dps"],
    }


def export_policy_onnx(model: SwordActorCritic, out_path: Path) -> None:
    """Export actor network (obs [B, obs_dim] -> logits [B, logit_dim]) to ONNX for deployment."""
    class _ActorExport(torch.nn.Module):
        def __init__(self, ac: SwordActorCritic):
            super().__init__()
            self.pi_trunk = ac.pi_trunk
            self.pi_head = ac.pi_head

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            return self.pi_head(self.pi_trunk(obs))

    wrapper = _ActorExport(model).cpu().float().eval()
    dummy = torch.zeros((1, model.obs_dim), dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        input_names=["obs"],
        output_names=["logits"],
        dynamic_axes={"obs": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    try:
        torch.onnx.export(wrapper, dummy, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(out_path), **export_kwargs)


def export_policy_mcgym(model: SwordActorCritic, out_path: Path, fp16: bool = False) -> None:
    """Export actor-only SimBa weights to the compact zero-dependency `.mcgym` binary format.

    Binary layout (little-endian):
      - Magic: 8 bytes `b"MCGYM01\\x00"`
      - Header: 6 x u32 = (kit_id, obs_dim, actor_width, actor_blocks, logit_dim, dtype)
        where kit_id in {0=sword, 1=axe, 2=diapot} and dtype in {0=f32, 1=f16}.
      - Tensors (row-major contiguous):
        in_norm.weight, in_proj.weight, in_proj.bias,
        [blk.norm.weight, blk.ffn.w_gate_up.weight, blk.ffn.w_down.weight] * actor_blocks,
        final_norm.weight, pi_head.weight, pi_head.bias.
    """
    import struct

    kit_map = {"sword": 0, "axe": 1, "diapot": 2}
    kit_name = getattr(model.cfg, "kit", "sword").lower()
    kit_id = kit_map.get(kit_name, 0)
    obs_dim = int(model.obs_dim)
    width = int(model.cfg.actor_width)
    n_blocks = int(model.cfg.actor_blocks)
    logit_dim = int(model.logit_dim)
    dtype_code = 1 if fp16 else 0
    tdtype = torch.float16 if fp16 else torch.float32

    tensors = [
        model.pi_trunk.in_norm.weight,
        model.pi_trunk.in_proj.weight,
        model.pi_trunk.in_proj.bias,
    ]
    for blk in model.pi_trunk.blocks:
        tensors.append(blk.norm.weight)
        tensors.append(blk.ffn.w_gate_up.weight)
        tensors.append(blk.ffn.w_down.weight)
    tensors.extend([
        model.pi_trunk.final_norm.weight,
        model.pi_head.weight,
        model.pi_head.bias,
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"MCGYM01\x00")
        f.write(struct.pack("<6I", kit_id, obs_dim, width, n_blocks, logit_dim, dtype_code))
        for t in tensors:
            arr = t.detach().cpu().to(tdtype).contiguous().numpy()
            f.write(arr.tobytes())


class Trainer:
    """High-throughput GPU-resident PPO Trainer for MCSim."""

    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        assert self.device.type == "cuda", "MCGym-PPO requires a CUDA device"

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(cfg.env.seed)
        torch.cuda.manual_seed_all(cfg.env.seed)

        self.out_dir = Path(cfg.out_dir)
        self.ckpt_dir = self.out_dir / "checkpoints"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

        # 1. Environment & Opponent Pool
        self.env = MCSimSwordEnv(cfg.env, self.device)
        cfg.model.kit = self.env.kit
        cfg.model.obs_dim = self.env.obs_dim
        self.pool = OpponentPool(self.env.n_envs, cfg.ppo, cfg.model, self.device)
        self.n_learn = self.pool.n_learn
        self.obs_dtype = torch.bfloat16 if cfg.model.amp == "bf16" else torch.float32

        # 2. Model & Optimizer
        self.model = SwordActorCritic(cfg.model).to(self.device)
        if cfg.model.compile_model:
            self.model.pi_trunk = torch.compile(self.model.pi_trunk)
            self.model.v_trunk = torch.compile(self.model.v_trunk)
        self.opt = build_optimizer(self.model, cfg.ppo)

        self.iteration = 0
        self.total_env_steps = 0
        self.total_agent_steps = 0
        self._schedule_start_steps = 0

        if cfg.resume:
            self.load_checkpoint(Path(cfg.resume), load_opt=not cfg.reset_optimizer)
            if cfg.reset_optimizer:
                self._schedule_start_steps = self.total_agent_steps
            # Seed PFSP opponent pool with the initial resumed policy for anti-forgetting
            if self.pool.enabled:
                self.pool.add_snapshot(f"init_it{self.iteration}", self.model)

        # 3. Pre-allocated GPU RolloutBuffer
        self.buf = RolloutBuffer(
            horizon=cfg.ppo.horizon,
            n_learn=self.n_learn,
            obs_dim=self.env.obs_dim,
            act_dim=self.env.act_dim,
            device=self.device,
            obs_dtype=self.obs_dtype,
        )

        # 4. CUDA-Graphed (or Eager) Policy, GAE, and PPO Updater
        if cfg.ppo.graph_rollout:
            self.policy = GraphedPolicy(self.model, self.n_learn, self.env.obs_dim, self.device, self.obs_dtype)
        else:
            self.policy = EagerPolicy(self.model)

        if cfg.ppo.graph_gae:
            self.gae_fn = GraphedGAE(self.buf, cfg.ppo.gamma, cfg.ppo.lam)
        else:
            self.gae_fn = None

        if cfg.ppo.graph_update:
            self.updater = GraphedPPOUpdater(self.model, self.opt, self.buf, cfg.ppo)
        else:
            self.updater = EagerPPOUpdater(self.model, self.opt, self.buf, cfg.ppo)

        # Initial environment reset & pool opponent selection
        self.obs = self.env.reset()
        self.pool.select_opponent(0.0)
        self._metrics_path = self.out_dir / "metrics.jsonl"

    def save_checkpoint(self, tag: str) -> Path:
        path = self.ckpt_dir / f"ckpt_{tag}.pt"
        payload = {
            "iteration": self.iteration,
            "total_env_steps": self.total_env_steps,
            "total_agent_steps": self.total_agent_steps,
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "config": self.cfg.to_dict(),
        }
        torch.save(payload, path)
        return path

    def load_checkpoint(self, path: Path, load_opt: bool = True) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        if load_opt and "optimizer" in ckpt:
            self.opt.load_state_dict(ckpt["optimizer"])
        self.iteration = int(ckpt.get("iteration", 0))
        self.total_env_steps = int(ckpt.get("total_env_steps", 0))
        self.total_agent_steps = int(ckpt.get("total_agent_steps", 0))

    @torch.no_grad()
    def collect_rollout(self) -> Tuple[float, float]:
        """Collect `horizon` GPU steps with zero host-device syncs inside the loop."""
        self.policy.sync()
        buf = self.buf
        T = buf.T
        obs = self.obs
        pool = self.pool
        use_pool = pool.enabled

        pool_wins = torch.zeros((), dtype=torch.float32, device=self.device)
        pool_losses = torch.zeros((), dtype=torch.float32, device=self.device)
        # Pool learner agents live at the end of learn_idx (env_id >= n_envs - n_pool_envs)
        pool_learn_start = (self.env.n_envs - pool.n_pool_envs) * 2

        for t in range(T):
            learn_obs = obs.index_select(0, pool.learn_idx) if use_pool else obs
            buf.obs[t].copy_(learn_obs)

            actions, logp, values = self.policy.act(learn_obs)
            buf.actions[t].copy_(actions)
            buf.logp[t].copy_(logp)
            buf.values[t].copy_(values)

            if use_pool:
                opp_obs = obs.index_select(0, pool.opp_idx)
                full_actions = pool.merge_actions(actions, opp_obs)
            else:
                full_actions = actions

            obs, rewards, terminated, truncated, hit_flags = self.env.step(full_actions)

            if use_pool:
                buf.rewards[t].copy_(rewards.index_select(0, pool.learn_idx))
                buf.terminated[t].copy_(terminated.index_select(0, pool.learn_idx))
                buf.truncated[t].copy_(truncated.index_select(0, pool.learn_idx))
                # Track pool learner wins/losses for online PFSP
                pf = hit_flags.index_select(0, pool.learn_idx[pool_learn_start:]).int()
                pool_wins += ((pf & FLAG_KILLED_OPPONENT) != 0).float().sum()
                pool_losses += ((pf & FLAG_DIED) != 0).float().sum()
            else:
                buf.rewards[t].copy_(rewards)
                buf.terminated[t].copy_(terminated)
                buf.truncated[t].copy_(truncated)

        # Bootstrap value at t = T
        last_obs = obs.index_select(0, pool.learn_idx) if use_pool else obs
        buf.last_value.copy_(self.policy.value(last_obs))
        self.obs = obs

        # Compute GAE on GPU
        if self.gae_fn is not None:
            self.gae_fn()
        else:
            adv, ret = compute_gae(
                buf.rewards, buf.values, buf.last_value,
                buf.terminated, buf.truncated,
                self.cfg.ppo.gamma, self.cfg.ppo.lam,
            )
            buf.adv.copy_(adv)
            buf.ret.copy_(ret)

        return float(pool_wins.item()) if use_pool else 0.0, float(pool_losses.item()) if use_pool else 0.0

    def train(self) -> Dict[str, float]:
        cfg = self.cfg
        steps_per_iter = cfg.ppo.horizon * self.n_learn
        env_steps_per_iter = cfg.ppo.horizon * self.env.n_envs * self.env.tick_skip
        n_params = sum(p.numel() for p in self.model.parameters())

        print(
            f"MCGym-PPO starting | device={torch.cuda.get_device_name(self.device)} | "
            f"envs={self.env.n_envs} (learn_agents={self.n_learn}, pool_envs={self.pool.n_pool_envs}) | "
            f"horizon={cfg.ppo.horizon} (batch={steps_per_iter:,}) | params={n_params:,} | "
            f"amp={cfg.model.amp} | graphs=(rollout={cfg.ppo.graph_rollout}, gae={cfg.ppo.graph_gae}, upd={cfg.ppo.graph_update})"
        )

        t_start = time.perf_counter()
        t_log = t_start
        steps_since_log = 0
        env_steps_since_log = 0
        last_summary: Dict[str, float] = {}

        while self.total_agent_steps < cfg.total_steps:
            span = max(1, cfg.total_steps - self._schedule_start_steps)
            progress = min(1.0, max(0.0, (self.total_agent_steps - self._schedule_start_steps) / span))

            # Schedules: cosine LR, linear entropy, linear shaping decay
            lr_now = cfg.ppo.lr_final + 0.5 * (cfg.ppo.lr - cfg.ppo.lr_final) * (1.0 + math.cos(math.pi * progress))
            ent_now = cfg.ppo.ent_coef + progress * (cfg.ppo.ent_coef_final - cfg.ppo.ent_coef)
            self.updater.set_lr(lr_now)
            self.updater.set_ent_coef(ent_now)
            shape_now = self.env.reward_fn.update_shaping_scale(self.iteration)

            # Switch pool opponent periodically
            if self.pool.enabled and self.iteration > 0 and (self.iteration % cfg.ppo.pool_switch_every == 0):
                self.pool.select_opponent(progress)

            # 1. Rollout + GAE
            t0 = time.perf_counter()
            pw, pl = self.collect_rollout()
            if self.pool.enabled:
                self.pool.record_pool_outcome(pw, pl)
            t1 = time.perf_counter()

            # 2. PPO Update
            ppo_info = self.updater.update()
            torch.cuda.synchronize(self.device)
            t2 = time.perf_counter()

            self.iteration += 1
            self.total_agent_steps += steps_per_iter
            self.total_env_steps += env_steps_per_iter
            steps_since_log += steps_per_iter
            env_steps_since_log += env_steps_per_iter

            # Logging
            if self.iteration % cfg.log_every == 0 or self.total_agent_steps >= cfg.total_steps:
                now = time.perf_counter()
                dt = max(1e-6, now - t_log)
                agent_sps = steps_since_log / dt
                env_sps = env_steps_since_log / dt
                env_stats = self.env.pop_stats()
                info_f = {k: float(v.item()) for k, v in ppo_info.items()}

                row = {
                    "iter": self.iteration,
                    "agent_steps": self.total_agent_steps,
                    "env_steps": self.total_env_steps,
                    "agent_sps": agent_sps,
                    "env_sps": env_sps,
                    "rollout_ms": (t1 - t0) * 1e3,
                    "update_ms": (t2 - t1) * 1e3,
                    "lr": lr_now,
                    "ent_coef": ent_now,
                    "shape_scale": shape_now,
                    "pool_opp": self.pool.active_name,
                    **info_f,
                    **env_stats,
                }
                with self._metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")

                print(
                    f"[it {self.iteration:5d} | {self.total_agent_steps/1e6:6.2f}M steps] "
                    f"SPS: {agent_sps/1e3:7.1f}k ag/s ({env_sps/1e3:6.1f}k env/s) | "
                    f"roll={row['rollout_ms']:4.1f}ms upd={row['update_ms']:4.1f}ms | "
                    f"ent={info_f['entropy']:.2f} kl={info_f['approx_kl']:.4f} ev={info_f['explained_var']:.2f} | "
                    f"acc={env_stats['hit_acc']*100:4.1f}% crit={env_stats['crit_rate']*100:4.1f}% "
                    f"dps={env_stats['dps']:.2f} kills={env_stats['kill_rate']*100:4.0f}%"
                )
                t_log = now
                steps_since_log = 0
                env_steps_since_log = 0
                last_summary = row

            # Checkpointing + adding snapshot to historical PFSP pool
            if cfg.ckpt_every > 0 and self.iteration % cfg.ckpt_every == 0:
                tag = f"{self.iteration:06d}"
                self.save_checkpoint(tag)
                self.pool.add_snapshot(f"it{self.iteration}", self.model)

            # Evaluation vs Scripted Bot
            if cfg.eval_every > 0 and self.iteration % cfg.eval_every == 0:
                ev = evaluate_vs_scripted(self.model, self.device)
                print(
                    f"  >> EVAL vs Scripted ({self.env.kit}): winrate={ev['eval_winrate']*100:5.1f}% "
                    f"({int(ev['eval_wins'])}W-{int(ev['eval_losses'])}L) | "
                    f"acc={ev['eval_hit_acc']*100:4.1f}% crit={ev['eval_crit_rate']*100:4.1f}% dps={ev['eval_dps']:.2f}"
                )
                last_summary.update(ev)

        final_ckpt = self.save_checkpoint("final")
        total_time = time.perf_counter() - t_start
        print(f"Training complete in {total_time:.1f}s -> saved {final_ckpt}")
        self.env.close()
        return last_summary
