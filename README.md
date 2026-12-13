<p align="center">
  <img src="docs/logo.png" alt="MCGym Logo" width="140" />
</p>

# MCGym-PPO — Ultra-Fast GPU-Resident PPO for Modern Minecraft PvP

A zero-copy, CUDA-Graphed Proximal Policy Optimization (PPO) framework built specifically for [MCSim](https://github.com/NotFabii/MCSim). Every step of the pipeline — environment simulation, action decoding, rollout inference, GAE, PPO loss, backpropagation, gradient clipping, and fused AdamW updates — stays **100% resident in GPU VRAM** with zero host-device transfers during rollouts and updates.

---

## Verified Performance (NVIDIA RTX 4060, 8 GB VRAM, CUDA 12.8, BF16)

| Config | Agent-Steps / sec | Env-Steps / sec | Rollout (64 ticks) | PPO Update (16 MBs) |
| :--- | ---: | ---: | ---: | ---: |
| `4,096` arenas (`7,168` learner agents, `832k` params, `horizon=64`, `batch=458,752`) | **~500k–534k ag/s** | **~285k–305k env/s** | `~155–215 ms` | `~690 ms` |

18.35M agent-steps of full 1v1 Minecraft Sword PvP self-play complete in **38 seconds** on a single RTX 4060.

---

## Key Features

- **Zero-Copy Shared CUDA Stream:** `MCSim` executes directly on PyTorch's active CUDA stream (`sim.set_cuda_stream(...)`) — zero host synchronization stalls between simulation and neural network steps.
- **Triple CUDA-Graph Pipeline** (eliminates Windows/WDDM kernel-launch bottlenecks):
  1. **`GraphedPolicy`**: Rollout forward + padded Gumbel-max sampling + log-prob + value + BF16 synced inference copy captured as **1 CUDA Graph**.
  2. **`GraphedGAE`**: Full reverse `T`-step FP32 GAE loop captured as **1 CUDA Graph**.
  3. **`GraphedPPOUpdater`**: Complete minibatch gather + forward + PPO clip + HL-Gauss critic loss + entropy + backward + grad-norm clip + capturable fused AdamW step captured as **1 CUDA Graph** (with tensor LRs so cosine LR decay runs without re-capture).
- **SimBa Actor + Wide HL-Gauss Distributional Critic:**
  - Separate Pre-RMSNorm SwiGLU residual trunks for Actor (`256 × 3`) and Critic (`512 × 3`).
  - **HL-Gauss 51-bin distributional critic** prevents critic plasticity collapse and bimodal win/loss MSE distortion.
  - **BF16 mixed precision** on Ada/Ampere/Blackwell TensorCores with FP32 master weights, logits, GAE, and HL-Gauss loss.
- **Factorized 8-Head Sword PvP Action Space (`32` logits):**
  - `forward(3)`, `strafe(3)`, `jump(2)`, `sprint(2)`, `sneak(2)`, `attack(2)`, `delta_yaw(11)` (`±1.5°` micro-aim to `±40°/tick` flicks), `delta_pitch(7)` — evaluated as one padded tensor.
- **Pluggable GPU Reward Module:**
  - Ships with a minimal zero-sum Kill/Death + HP damage starter reward in `mcgym_ppo/rewards.py` — plug in your own custom reward/shaping function (or keep it private locally in a gitignored `mcgym_ppo/rewards_private.py`).
- **Anti-Forgetting Historical Self-Play + Online PFSP + GPU Scripted W-Tapper Bot:**
  - Fraction `pool_frac` of arenas fight frozen historical checkpoints (prioritized via live win-rate EMA) or a pure-GPU scripted Sword PvP W-tapper bot, keeping PPO strictly on-policy on `learn_idx`.
- **ONNX Export:** Export any trained actor checkpoint to ONNX for deployment into real Minecraft 26.4 bots/mods.

---

## Quickstart

### Train (Sword, Axe, or DiaPot — plus `--kdo` Kill/Death Only Mode)
```bash
# Sword PvP (dense -> KDO sparse terminal fine-tuning)
python train.py --kit sword --n-envs 4096 --total-steps 150000000 --out-dir runs/sword_v1
python train.py --kit sword --resume runs/sword_v1/checkpoints/ckpt_final.pt --reset-opt --kdo --gamma 0.995 --lam 0.97 --total-steps 1000000000 --out-dir runs/sword_kdo_1b

# Axe & Shield PvP (MCTiers standard)
python train.py --kit axe --n-envs 4096 --total-steps 200000000 --out-dir runs/axe_v1

# DiaPot PvP (MCTiers standard)
python train.py --kit diapot --n-envs 4096 --total-steps 200000000 --out-dir runs/diapot_v1
```

### Evaluate & Export ONNX
```bash
# Evaluate against GPU Scripted W-Tapper
python eval.py runs/sword_v1/checkpoints/ckpt_final.pt

# Head-to-head between two checkpoints
python eval.py runs/sword_v1/checkpoints/ckpt_000500.pt --vs runs/sword_v1/checkpoints/ckpt_000100.pt

# Export actor to ONNX
python eval.py runs/sword_v1/checkpoints/ckpt_final.pt --export-onnx sword_policy.onnx
```

### Live Visualization
Watch trained checkpoints and live training runs in 3D with [MCViser](https://github.com/NotFabii/MCViser):
```bash
python ../MCViser/server.py --port 8765
```

---

## Layout

```text
MCGym-PPO/
├── train.py                  # Training CLI
├── eval.py                   # Evaluation vs Scripted Bot / H2H / ONNX export
├── mcgym_ppo/
│   ├── config.py             # EnvConfig, ModelConfig, PPOConfig, TrainConfig
│   ├── actions.py            # 8-head Sword action space + GPU lookup decoder
│   ├── distributions.py      # Padded FactorizedCategorical (Gumbel-max)
│   ├── model.py              # SimBa SwiGLU Actor + HL-Gauss Critic (BF16)
│   ├── rewards.py            # Minimal zero-sum starter reward (pluggable)
│   ├── env.py                # Zero-copy GPU wrapper over MCSim
│   ├── buffer.py             # GPU RolloutBuffer + GraphedPolicy
│   ├── gae.py                # FP32 GAE + GraphedGAE
│   ├── ppo.py                # Clipped PPO + HL-Gauss + GraphedPPOUpdater
│   ├── opponent_pool.py      # Historical PFSP Pool + GPU Scripted W-Tapper
│   └── trainer.py            # End-to-end trainer, metrics JSONL, eval, ONNX
└── tests/
    └── test_framework.py     # Unit tests, CUDA Graph parity, live training test
```
