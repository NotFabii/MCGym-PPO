from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict


@dataclass
class EnvConfig:
    kit: str = "sword"                 # "sword" | "axe" | "diapot"
    n_envs: int = 4096                 # Parallel 1v1 arenas on GPU (= 2 * n_envs agents)
    tick_skip: int = 1                 # Physics ticks per policy decision (1 = full 20 TPS control)
    arena_half_x: float = 12.0
    arena_half_z: float = 12.0
    arena_height: float = 16.0
    max_ticks: int = 1200              # 60s max duel length @ 20 TPS
    spawn_distance_min: float = 4.0
    spawn_distance_max: float = 8.0
    spawn_yaw_noise_deg: float = 20.0
    max_turn_deg_per_tick: float = 45.0
    enable_natural_regen: bool = True
    enable_entity_push: bool = True
    enable_fall_damage: bool = True
    seed: int = 42

    # Zero-sum core rewards (never decay)
    w_kill: float = 10.0               # +w_kill for killer, -(1 - aggression_bias)*w_kill for victim
    aggression_bias: float = 0.2       # Favor aggressive kills over passive timeouts
    w_timeout: float = 2.0             # Penalty to both players if duel truncates with no kill (anti-stall)
    w_time_penalty: float = 0.0        # Optional per-tick time cost (prevents passive standoffs in long KDO kits)
    w_damage: float = 1.5              # Zero-sum per HP delta: +(dmg_dealt - dmg_taken) * w_damage
    w_crit_bonus: float = 0.2          # Small zero-sum bonus for landing critical hits
    w_sprint_kb_bonus: float = 0.1     # Small zero-sum bonus for sprint-reset knockback hits

    # Early shaping rewards (linearly decayed to shaping_final over shaping_decay_iters)
    w_approach: float = 0.25           # Potential-based distance closing (when outside reach)
    w_out_of_combat: float = 0.015     # Per-tick penalty when > 3.5 blocks apart (prevents kiting/running away)
    w_aim: float = 0.05                # Potential-based 3D yaw+pitch alignment + zero-sum reach-aim
    w_whiff: float = 0.005             # Gentle penalty for swinging & missing or hitting i-frames
    shaping_decay_start: int = 80      # Iteration to start decaying shaping (-1 = never decay)
    shaping_decay_iters: int = 600     # Iterations over which shaping decays to shaping_final
    shaping_final: float = 0.0


@dataclass
class ModelConfig:
    kit: str = "sword"                 # "sword" (8 heads) | "axe" (10 heads) | "diapot" (10 heads)
    obs_dim: int = 44                  # 44 for Sword, 76 for Axe & DiaPot
    actor_width: int = 256             # SimBa actor residual width
    actor_blocks: int = 2              # Number of Pre-RMSNorm SwiGLU residual blocks
    critic_width: int = 256            # SimBa critic residual width (scale up for complex kits)
    critic_blocks: int = 2
    critic_bins: int = 51              # HL-Gauss distributional critic bins (0 = scalar MSE)
    critic_vmin: float = -22.0
    critic_vmax: float = 22.0
    critic_sigma: float = 0.0          # <= 0: auto 0.75 * bin_width
    amp: str = "bf16"                  # "bf16" (fast on RTX 30/40/50) | "none" (FP32)
    compile_model: bool = False        # Optional torch.compile on actor/critic


@dataclass
class PPOConfig:
    horizon: int = 64                  # T: decisions per agent per rollout
    epochs: int = 1                    # 1 epoch maximizes wall-clock SPS on GPU-resident sims
    minibatches: int = 16              # Minibatches per epoch (16 AdamW steps/iter)
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    ent_coef_final: float = 0.001      # Linear entropy decay over total_steps
    lr: float = 5e-4
    lr_final: float = 5e-5             # Cosine LR floor
    critic_lr_mult: float = 1.5        # Separate faster critic LR multiplier
    adam_eps: float = 1e-5
    weight_decay: float = 1e-4         # Decoupled AdamW on 2D+ Linear weights only
    max_grad_norm: float = 0.5
    adv_norm: str = "minibatch"        # "minibatch" | "rollout" | "none"
    fused_adam: bool = True
    graph_rollout: bool = True         # Capture rollout inference + sampling as CUDA Graph
    graph_gae: bool = True             # Capture backward GAE loop as ONE CUDA Graph
    graph_update: bool = True          # Capture PPO minibatch step as ONE CUDA Graph

    # Historical Self-Play + PFSP + Scripted Bot Curriculum
    pool_frac: float = 0.25            # Fraction of arenas playing frozen historical / scripted opponents
    pool_mode: str = "pfsp"            # "pfsp" | "uniform"
    pool_pfsp_power: float = 2.0
    pool_pfsp_floor: float = 0.2
    pool_scripted_prob: float = 0.35   # Initial probability of drawing GPU scripted W-tapper bot
    pool_scripted_final: float = 0.05  # Final scripted bot prob (keeps anti-forgetting anchor)
    pool_switch_every: int = 4         # Switch pool opponent every N iterations
    pool_max_ckpts: int = 32           # Max historical checkpoints kept in RAM pool


@dataclass
class TrainConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    device: str = "cuda:0"
    total_steps: int = 50_000_000      # Total learner agent-steps
    log_every: int = 10                # Print/write metrics every N iterations
    ckpt_every: int = 50               # Save checkpoint + add to opponent pool every N iters
    eval_every: int = 50               # Run head-to-head GPU eval vs scripted bot every N iters
    out_dir: str = "runs/sword_v1"
    resume: str = ""                   # Path to checkpoint .pt to resume from
    reset_optimizer: bool = False      # Reset optimizer & LR schedule on resume (e.g. dense -> KDO stage)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
