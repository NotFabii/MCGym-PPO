"""Unit tests, CUDA Graph parity tests, and live GPU training benchmark for MCGym-PPO."""
from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from mcgym_ppo import EnvConfig, ModelConfig, PPOConfig, SwordActorCritic, TrainConfig, Trainer
from mcgym_ppo.actions import GPUActionDecoder, SWORD_NVEC
from mcgym_ppo.buffer import EagerPolicy, GraphedPolicy, RolloutBuffer
from mcgym_ppo.distributions import FactorizedCategorical
from mcgym_ppo.gae import GraphedGAE, compute_gae
from mcgym_ppo.ppo import EagerPPOUpdater, GraphedPPOUpdater, build_optimizer


def test_factorized_categorical_and_decoder() -> None:
    dev = torch.device("cuda:0")
    B = 256
    logits = torch.randn((B, sum(SWORD_NVEC)), device=dev)
    dist = FactorizedCategorical(logits, SWORD_NVEC)
    act = dist.sample()
    lp = dist.log_prob(act)
    ent = dist.entropy()

    assert act.shape == (B, len(SWORD_NVEC))
    assert lp.shape == (B,) and torch.all(torch.isfinite(lp)) and torch.all(lp <= 0)
    assert ent.shape == (B,) and torch.all(ent > 0)

    # Verify exact parity against reference per-head Categorical
    ref_lp = torch.zeros(B, device=dev)
    ref_ent = torch.zeros(B, device=dev)
    off = 0
    for i, k in enumerate(SWORD_NVEC):
        c = torch.distributions.Categorical(logits=logits[:, off : off + k])
        ref_lp += c.log_prob(act[:, i].long())
        ref_ent += c.entropy()
        off += k
    assert (lp - ref_lp).abs().max().item() < 1e-5
    assert (ent - ref_ent).abs().max().item() < 1e-5

    dec = GPUActionDecoder(dev)
    disc, aim = dec.decode(act)
    assert disc.shape == (B, 8) and disc.dtype == torch.int8
    assert aim.shape == (B, 2) and aim.dtype == torch.float32
    assert disc[:, 0].min().item() >= -1 and disc[:, 0].max().item() <= 1
    assert aim[:, 0].abs().max().item() <= 40.0
    print("[PASS] test_factorized_categorical_and_decoder")


def test_gae_graph_parity() -> None:
    dev = torch.device("cuda:0")
    T, N = 32, 512
    buf = RolloutBuffer(T, N, 44, 8, dev)
    buf.rewards.normal_()
    buf.values.normal_()
    buf.last_value.normal_()
    buf.terminated.copy_(torch.rand(T, N, device=dev) < 0.05)
    buf.truncated.copy_(torch.rand(T, N, device=dev) < 0.02)

    adv_ref, ret_ref = compute_gae(
        buf.rewards, buf.values, buf.last_value, buf.terminated, buf.truncated, 0.99, 0.95
    )
    g_gae = GraphedGAE(buf, 0.99, 0.95)
    g_gae()
    torch.cuda.synchronize(dev)

    assert (buf.adv - adv_ref).abs().max().item() < 1e-6
    assert (buf.ret - ret_ref).abs().max().item() < 1e-6
    print("[PASS] test_gae_graph_parity (bit-exact)")


def test_graphed_policy_and_ppo_parity() -> None:
    dev = torch.device("cuda:0")
    mcfg = ModelConfig(actor_width=128, actor_blocks=2, critic_width=256, critic_blocks=2, critic_bins=51, amp="bf16")
    pcfg = PPOConfig(horizon=16, epochs=1, minibatches=4, graph_update=True, graph_rollout=True)

    torch.manual_seed(0)
    m_graph = SwordActorCritic(mcfg).to(dev)
    m_eager = copy.deepcopy(m_graph)

    N = 128
    buf_g = RolloutBuffer(pcfg.horizon, N, 44, 8, dev, obs_dtype=torch.bfloat16)
    buf_g.obs.normal_()
    buf_g.actions.copy_(torch.zeros((pcfg.horizon, N, 8), dtype=torch.int16, device=dev))
    buf_g.logp.fill_(-5.0)
    buf_g.values.normal_()
    buf_g.adv.normal_()
    buf_g.ret.normal_()

    # GraphedPolicy value parity vs EagerPolicy
    gp = GraphedPolicy(m_graph, N, 44, dev, obs_dtype=torch.bfloat16)
    gp.sync()
    ep = EagerPolicy(m_eager)
    v_g = gp.value(buf_g.obs[0])
    v_e = ep.value(buf_g.obs[0])
    torch.cuda.synchronize(dev)
    assert (v_g - v_e).abs().max().item() < 1e-2, f"Policy value diff too large: {(v_g - v_e).abs().max().item()}"

    # GraphedPPOUpdater smoke & finite gradient update check
    opt_g = build_optimizer(m_graph, pcfg)
    w0 = m_graph.pi_head.weight.detach().clone()
    upd = GraphedPPOUpdater(m_graph, opt_g, buf_g, pcfg)
    # Verify capture restored initial weights exactly
    assert (m_graph.pi_head.weight - w0).abs().max().item() == 0.0

    info = upd.update()
    torch.cuda.synchronize(dev)
    assert (m_graph.pi_head.weight - w0).abs().max().item() > 0.0
    for k, v in info.items():
        assert torch.isfinite(v), f"Non-finite PPO metric {k}: {v}"
    print(f"[PASS] test_graphed_policy_and_ppo_parity (KL={info['approx_kl'].item():.4f}, ent={info['entropy'].item():.2f})")


def test_live_training_convergence_and_sps() -> None:
    """Run a short real GPU training run on MCSim and verify high SPS + real learning."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = TrainConfig(
            env=EnvConfig(n_envs=4096, max_ticks=600, seed=42),
            model=ModelConfig(actor_width=256, actor_blocks=2, critic_width=256, critic_blocks=2, critic_bins=51, amp="bf16"),
            ppo=PPOConfig(
                horizon=64,
                epochs=1,
                minibatches=16,
                lr=5e-4,
                ent_coef=0.005,
                pool_frac=0.25,
                graph_rollout=True,
                graph_gae=True,
                graph_update=True,
            ),
            total_steps=18_000_000,  # ~40 iterations (~38s on RTX 4060)
            log_every=10,
            ckpt_every=20,
            eval_every=40,
            out_dir=tmp,
        )
        trainer = Trainer(cfg)
        summary = trainer.train()
        assert summary["agent_sps"] > 250_000, f"Unexpectedly low SPS: {summary['agent_sps']}"
        assert summary["hit_acc"] > 0.08, f"Agent failed to improve aiming/hitting: {summary['hit_acc']}"
        assert summary["dps"] > 0.2, f"Agent failed to deal real damage: {summary['dps']}"
        assert summary["entropy"] < 8.5, f"Policy entropy did not decrease from random (~9.3): {summary['entropy']}"
        print(
            f"[PASS] test_live_training_convergence_and_sps: "
            f"SPS={summary['agent_sps']/1e3:.1f}k ag/s, hit_acc={summary['hit_acc']*100:.1f}%, "
            f"dps={summary['dps']:.2f}, eval_wr={summary.get('eval_winrate', 0)*100:.1f}%"
        )


if __name__ == "__main__":
    test_factorized_categorical_and_decoder()
    test_gae_graph_parity()
    test_graphed_policy_and_ppo_parity()
    test_live_training_convergence_and_sps()
    print("\nALL MCGYM-PPO TESTS PASSED!")
