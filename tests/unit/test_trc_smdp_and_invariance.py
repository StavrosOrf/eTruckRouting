"""Tests for TR-C SMDP formulation, continuous-time GAE, ID-free invariance, and variable-shape eval."""

from __future__ import annotations

import copy
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from algo.canonical_policy import CanonicalActorCritic, CanonicalPolicyConfig
from algo.canonical_ppo import CanonicalPPO, PPOConfig, RewardShaping
from algo.canonical_state import (
    ACTION_FEATURE_DIM,
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIMS,
    flat_observation_slices,
)
from EVRoutingEnv.baselines.heuristics.canonical_baselines import (
    GreedyHeuristicPolicy,
    HeuristicParameters,
)
from EVRoutingEnv.evaluation.artifacts import (
    canonical_json_sha256,
    collect_run_manifest,
)
from EVRoutingEnv.evaluation.metrics import extract_operational_metrics
from EVRoutingEnv.evaluation.runner import run_evaluation_campaign
from EVRoutingEnv.models.environment.event_driven_env import EventDrivenTruckEnv
from EVRoutingEnv.state.action_mask import policy_action_mask
from EVRoutingEnv.state.features import (
    ACTION_FEATURES,
    CHARGER_FEATURES,
    CUSTOMER_FEATURES,
    NODE_TYPES,
    RELATION_TYPES,
    TRUCK_FEATURES,
)
from EVRoutingEnv.utils.utils import load_config


def _make_small_trc_config(num_trucks: int = 2, num_stops: int = 4) -> dict:
    cfg = copy.deepcopy(load_config("EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c.yaml"))
    cfg["environment"]["num_trucks"] = num_trucks
    cfg["environment"]["num_stops"] = num_stops
    cfg["environment"]["max_time"] = 120.0
    cfg["charging"]["port_capacity_scale"] = 1.0
    return cfg


def test_smdp_sojourn_telescoping_and_non_anticipative_nominal_eta():
    cfg = _make_small_trc_config(num_trucks=2, num_stops=4)
    env = EventDrivenTruckEnv(cfg, verbose=False, enable_plotting=False)
    policy = GreedyHeuristicPolicy(HeuristicParameters(energy_safety_factor=1.15, target_soc=0.8))
    try:
        obs, info = env.reset(seed=7)
        sojourn_sum = 0.0
        work_sum = 0.0
        reward_sum = 0.0
        saw_inflight_nominal_check = False

        done = False
        while not done:
            action = policy(env, obs, info)
            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            assert info["sojourn_time"] >= 0.0
            assert info["elapsed_work"] >= 0.0
            sojourn_sum += float(info["sojourn_time"])
            work_sum += float(info["elapsed_work"])
            reward_sum += float(reward)

            # Check non-anticipative nominal_eta on any currently routing truck
            slices = flat_observation_slices(env.canonical_shape)
            truck_mat = obs[slices["truck_features"]].reshape(
                env.canonical_shape.max_trucks, NODE_FEATURE_DIMS["truck"]
            )
            curr_idx = TRUCK_FEATURES.index("current_node")
            dest_idx = TRUCK_FEATURES.index("route_destination")
            arr_idx = TRUCK_FEATURES.index("route_arrival_at")
            start_idx = TRUCK_FEATURES.index("routing_started_at")
            p_energy_idx = TRUCK_FEATURES.index("pending_discharge_kwh")
            for t in env.trucks:
                if env.truck_states.get(t.truck_id) == "routing":
                    src = int(truck_mat[t.truck_id, curr_idx])
                    dst = int(truck_mat[t.truck_id, dest_idx])
                    nom_tau = float(env.transport_graph.get_time_distance(src, dst))
                    nom_e = float(env.transport_graph.get_path_energy(src, dst))
                    obs_tau = float(truck_mat[t.truck_id, arr_idx] - truck_mat[t.truck_id, start_idx])
                    obs_e = float(truck_mat[t.truck_id, p_energy_idx])
                    assert obs_tau == pytest.approx(nom_tau, abs=1e-4)
                    assert obs_e == pytest.approx(nom_e, abs=1e-3)
                    saw_inflight_nominal_check = True

        metrics = extract_operational_metrics(env)
        assert sojourn_sum == pytest.approx(float(env.global_clock), abs=1e-5)
        assert work_sum == pytest.approx(float(metrics.total_operating_time), abs=1e-5)
        if info.get("successful"):
            expected_return = (
                -float(cfg["rewards"]["time_multiplier"]) * float(metrics.total_operating_time)
                + float(cfg["rewards"]["delivery_bonus"]) * float(metrics.customers_served)
            )
            assert reward_sum == pytest.approx(expected_return, abs=1e-3)
        assert saw_inflight_nominal_check
    finally:
        env.close()


def test_continuous_time_smdp_gae_matches_analytical(tmp_path):
    cfg = _make_small_trc_config(num_trucks=2, num_stops=4)
    env = EventDrivenTruckEnv(cfg, verbose=False, enable_plotting=False)
    env.reset(seed=3)
    policy_cfg = CanonicalPolicyConfig.from_env(
        env,
        state_encoder="hetero_graph",
        action_head="complete_gcn",
        hidden_dim=16,
        encoder_output_dim=16,
        encoder_layers=1,
        action_head_layers=1,
        action_entity_links=True,
        id_free_features=True,
    )
    env.close()

    def factory():
        return EventDrivenTruckEnv(cfg, verbose=False, enable_plotting=False)

    # 1. Analytical SMDP-GAE verification
    ppo_exp = CanonicalPPO(
        policy_cfg,
        PPOConfig(
            total_timesteps=32,
            num_envs=1,
            rollout_steps=3,
            epochs=1,
            minibatch_size=3,
            gamma=0.99,
            smdp_discount_mode="exp_rate",
            discount_rate=0.25,
            gae_lambda=0.8,
        ),
        factory,
        device="cpu",
    )
    try:
        rewards = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32)
        values = torch.tensor([[0.5], [1.0], [1.5]], dtype=torch.float32)
        dones = torch.tensor([[0.0], [0.0], [0.0]], dtype=torch.float32)
        last_value = torch.tensor([2.0], dtype=torch.float32)
        dts = np.array([0.0, 2.0, 4.0], dtype=np.float32)
        discounts = torch.as_tensor(ppo_exp._step_discounts(dts)).unsqueeze(1)
        adv = ppo_exp._compute_advantages(
            rewards, values, dones, last_value, discounts=discounts
        )
        g0 = math.exp(-0.25 * 0.0)
        g1 = math.exp(-0.25 * 2.0)
        g2 = math.exp(-0.25 * 4.0)
        d2 = 3.0 + g2 * 2.0 - 1.5
        d1 = 2.0 + g1 * 1.5 - 1.0 + g1 * 0.8 * d2
        d0 = 1.0 + g0 * 1.0 - 0.5 + g0 * 0.8 * d1
        assert adv[2, 0].item() == pytest.approx(d2, abs=1e-5)
        assert adv[1, 0].item() == pytest.approx(d1, abs=1e-5)
        assert adv[0, 0].item() == pytest.approx(d0, abs=1e-5)
    finally:
        ppo_exp.close()

    # 2. WorkerCanonicalVecEnv 2-update smoke train + checkpoint round-trip
    ppo_workers = CanonicalPPO(
        policy_cfg,
        PPOConfig(
            total_timesteps=64,
            num_envs=2,
            rollout_steps=16,
            epochs=1,
            minibatch_size=16,
            gamma=0.99,
            smdp_discount_mode="exp_rate",
            discount_rate=0.05,
            gae_lambda=0.95,
        ),
        factory,
        device="cpu",
        shaping=RewardShaping(enabled=False),
        rollout_workers=2,
    )
    try:
        history = ppo_workers.learn()
        assert len(history.policy_loss) == 2
        assert all(math.isfinite(x) for x in history.policy_loss)
        ckpt_dir = tmp_path / "smdp_ckpt"
        ppo_workers.save(ckpt_dir, prefix="best")
        loaded = CanonicalActorCritic.load(ckpt_dir, prefix="best")
        assert loaded.config.id_free_features is True
        assert loaded.config.action_entity_links is True
        train_pt = tmp_path / "training.pt"
        ppo_workers.save_training(train_pt)
        ppo_workers.load_training(train_pt)
        assert ppo_workers.config.smdp_discount_mode == "exp_rate"
        assert ppo_workers.config.discount_rate == pytest.approx(0.05)
    finally:
        ppo_workers.close()


def _repack_observation(
    shape,
    nodes: dict[str, np.ndarray],
    node_masks: dict[str, np.ndarray],
    action: np.ndarray,
    action_mask: np.ndarray,
    pairwise: dict[tuple[str, str], np.ndarray],
    pairwise_mask: dict[tuple[str, str], np.ndarray],
    global_features: np.ndarray,
) -> np.ndarray:
    parts = [nodes[nt].reshape(-1) for nt in NODE_TYPES]
    parts.append(action.reshape(-1))
    parts.extend(node_masks[nt].astype(np.float32).reshape(-1) for nt in NODE_TYPES)
    parts.append(action_mask.astype(np.float32).reshape(-1))
    parts.extend(pairwise[rel].reshape(-1) for rel in RELATION_TYPES)
    parts.extend(pairwise_mask[rel].astype(np.float32).reshape(-1) for rel in RELATION_TYPES)
    parts.append(global_features.reshape(-1))
    return np.concatenate(parts, axis=0).astype(np.float32)


@pytest.mark.parametrize("encoder_name", ["hetero_graph", "attention", "deep_sets"])
def test_strict_node_id_and_permutation_invariance(encoder_name):
    cfg = _make_small_trc_config(num_trucks=2, num_stops=4)
    env = EventDrivenTruckEnv(cfg, verbose=False, enable_plotting=False)
    try:
        _obs, _ = env.reset(seed=11)
        shape = env.canonical_shape
        policy = CanonicalActorCritic(
            CanonicalPolicyConfig.from_env(
                env,
                state_encoder=encoder_name,
                action_head="complete_gcn",
                hidden_dim=16,
                encoder_output_dim=16,
                encoder_layers=2,
                action_head_layers=2,
                action_entity_links=(encoder_name == "hetero_graph"),
                id_free_features=True,
            )
        )
        policy.eval()

        # Populate non-trivial running normalizer stats before testing
        obs_batch = []
        policy_action_mask(env)
        for seed in (11, 12):
            o, _ = env.reset(seed=seed)
            obs_batch.append(o)
        obs_tensor = torch.as_tensor(np.stack(obs_batch), dtype=torch.float32)
        policy.observe(obs_tensor)

        # Unpack single state
        o0 = obs_batch[0]
        slices = flat_observation_slices(shape)
        limits = shape.node_limits
        nodes = {
            nt: o0[slices[f"{nt}_features"]].reshape(limits[nt], NODE_FEATURE_DIMS[nt]).copy()
            for nt in NODE_TYPES
        }
        node_masks = {
            nt: (o0[slices[f"{nt}_mask"]] > 0.5).copy() for nt in NODE_TYPES
        }
        action = o0[slices["action_features"]].reshape(shape.max_actions, ACTION_FEATURE_DIM).copy()
        action_mask = (o0[slices["action_mask"]] > 0.5).copy()
        pairwise = {
            (s, t): o0[slices[f"pairwise_{s}_{t}"]].reshape(
                limits[s], limits[t], EDGE_FEATURE_DIM
            ).copy()
            for s, t in RELATION_TYPES
        }
        pairwise_mask = {
            (s, t): (o0[slices[f"pairwise_mask_{s}_{t}"]] > 0.5).reshape(
                limits[s], limits[t]
            ).copy()
            for s, t in RELATION_TYPES
        }
        global_feat = o0[slices["global_features"]].copy()

        # Apply arbitrary node-ID relabeling + entity-row permutations
        rng = np.random.default_rng(123)
        perms = {nt: rng.permutation(limits[nt]) for nt in NODE_TYPES}
        inv_truck = np.argsort(perms["truck"])
        act_perm = rng.permutation(shape.max_actions)

        def remap_node_id(val: float) -> float:
            return float(round(val) * 17 + 1000) if val >= 0.0 else float(val)

        p_nodes = {nt: nodes[nt][perms[nt]].copy() for nt in NODE_TYPES}
        p_node_masks = {nt: node_masks[nt][perms[nt]].copy() for nt in NODE_TYPES}

        # Relabel graph node IDs & remapped truck slot IDs
        for r in range(limits["truck"]):
            p_nodes["truck"][r, TRUCK_FEATURES.index("current_node")] = remap_node_id(
                p_nodes["truck"][r, TRUCK_FEATURES.index("current_node")]
            )
            p_nodes["truck"][r, TRUCK_FEATURES.index("route_destination")] = remap_node_id(
                p_nodes["truck"][r, TRUCK_FEATURES.index("route_destination")]
            )
        for r in range(limits["customer"]):
            p_nodes["customer"][r, CUSTOMER_FEATURES.index("task_id")] += 99.0
            p_nodes["customer"][r, CUSTOMER_FEATURES.index("node_id")] = remap_node_id(
                p_nodes["customer"][r, CUSTOMER_FEATURES.index("node_id")]
            )
            for col in ("claimed_by", "preassigned_to"):
                idx = CUSTOMER_FEATURES.index(col)
                old = p_nodes["customer"][r, idx]
                if old >= 0.0:
                    p_nodes["customer"][r, idx] = float(inv_truck[round(old)])
        for r in range(limits["charger"]):
            p_nodes["charger"][r, CHARGER_FEATURES.index("node_id")] = remap_node_id(
                p_nodes["charger"][r, CHARGER_FEATURES.index("node_id")]
            )

        p_action = action[act_perm].copy()
        p_action_mask = action_mask[act_perm].copy()
        t_col = ACTION_FEATURES.index("target_node")
        for r in range(shape.max_actions):
            p_action[r, t_col] = remap_node_id(p_action[r, t_col])

        p_pairwise = {
            (s, t): pairwise[(s, t)][np.ix_(perms[s], perms[t])].copy()
            for s, t in RELATION_TYPES
        }
        p_pairwise_mask = {
            (s, t): pairwise_mask[(s, t)][np.ix_(perms[s], perms[t])].copy()
            for s, t in RELATION_TYPES
        }
        p_global = global_feat.copy()
        p_global[1] = float(inv_truck[round(p_global[1])]) if p_global[1] >= 0.0 else p_global[1]

        obs_perm = _repack_observation(
            shape,
            p_nodes,
            p_node_masks,
            p_action,
            p_action_mask,
            p_pairwise,
            p_pairwise_mask,
            p_global,
        )

        with torch.no_grad():
            out_orig = policy(torch.as_tensor(o0).unsqueeze(0))
            out_perm = policy(torch.as_tensor(obs_perm).unsqueeze(0))

        assert torch.allclose(out_orig.values, out_perm.values, atol=1e-5)
        feasible_orig = out_orig.feasible_mask[0]
        feasible_perm = out_perm.feasible_mask[0]
        assert torch.equal(feasible_orig[act_perm], feasible_perm)
        assert torch.allclose(
            out_orig.logits[0, act_perm][feasible_perm],
            out_perm.logits[0][feasible_perm],
            atol=1e-5,
        )
    finally:
        env.close()


@pytest.fixture(scope="module")
def variable_shape_envs():
    test_cases = [
        ("EVRoutingEnv/config_files/trc/trc_mode2_corridor_seq.yaml", 1, 3),
        ("EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c.yaml", 10, 30),
        ("EVRoutingEnv/config_files/trc/trc_ood_texas.yaml", 6, 18),
        ("EVRoutingEnv/config_files/trc/trc_ood_pnw.yaml", 6, 18),
    ]
    opened = []
    try:
        for cfg_path, n_trucks, n_stops in test_cases:
            cfg = copy.deepcopy(load_config(cfg_path))
            cfg["environment"]["num_trucks"] = n_trucks
            cfg["environment"]["num_stops"] = n_stops
            env = EventDrivenTruckEnv(cfg, verbose=False, enable_plotting=False)
            obs, _ = env.reset(seed=2)
            opened.append((env, obs))
        yield opened
    finally:
        for env, _ in opened:
            env.close()


@pytest.mark.parametrize("encoder_name", ["hetero_graph", "attention"])
def test_zero_shot_variable_shape_forward_and_act(encoder_name, variable_shape_envs):
    train_cfg = load_config("EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c.yaml")
    train_env = EventDrivenTruckEnv(train_cfg, verbose=False, enable_plotting=False)
    try:
        train_env.reset(seed=1)
        policy = CanonicalActorCritic(
            CanonicalPolicyConfig.from_env(
                train_env,
                state_encoder=encoder_name,
                action_head="complete_gcn",
                hidden_dim=16,
                encoder_output_dim=16,
                encoder_layers=1,
                action_head_layers=1,
                action_entity_links=(encoder_name == "hetero_graph"),
                id_free_features=True,
            )
        )
        policy.eval()
    finally:
        train_env.close()

    # Evaluate on 1T3S, 10T30C, Texas (432 chargers), and PNW (323 chargers)
    for env, obs in variable_shape_envs:
        batch = torch.as_tensor(np.expand_dims(obs, 0), dtype=torch.float32)
        mask = torch.as_tensor(np.expand_dims(policy_action_mask(env), 0), dtype=torch.bool)
        actions, logp, values = policy.act(
            batch, mask, deterministic=True, shape=env.canonical_shape
        )
        act_idx = int(actions[0].item())
        assert bool(mask[0, act_idx].item())
        assert torch.isfinite(logp).all()
        assert torch.isfinite(values).all()


def test_runner_truncate_on_max_steps_opt_in(tmp_path):
    cfg = {"seed": 1}
    cfg_sha = canonical_json_sha256(cfg)

    class _LoopingEnv:
        def __init__(self):
            self.global_clock = 1.5
            self.max_time = 100.0
            self.termination_reason = None
            self.invalid_action_count = 0
            self.trucks = []
            self.truck_states = {}
            self.waiting_start_times = {}
            self.event_queue = []
            self.task_registry = SimpleNamespace(
                tasks=lambda: [SimpleNamespace(is_served=False)]
            )

        def reset(self, seed=None):
            return np.zeros(2, dtype=np.float32), {
                "scenario": {"seed": seed, "config_sha256": cfg_sha}
            }

        def step(self, _action):
            self.global_clock += 0.5
            return np.zeros(2, dtype=np.float32), 0.0, False, False, {"successful": False}

        def close(self):
            pass

    manifest = collect_run_manifest(
        run_id="loop-test",
        algorithm="loop-policy",
        split="test",
        command=("pytest",),
        resolved_config=cfg,
        scenario_seeds=[42],
        repository_root=".",
    )

    with pytest.raises(RuntimeError, match="exceeded max_policy_steps=2"):
        run_evaluation_campaign(
            environment_factory=_LoopingEnv,
            policy=lambda _env, _obs, _info: 0,
            manifest=manifest,
            output_directory=tmp_path / "strict",
            max_policy_steps=2,
            truncate_on_max_steps=False,
        )
    assert (tmp_path / "strict" / "failure.json").is_file()

    artifacts = run_evaluation_campaign(
        environment_factory=_LoopingEnv,
        policy=lambda _env, _obs, _info: 0,
        manifest=manifest,
        output_directory=tmp_path / "truncated",
        max_policy_steps=2,
        truncate_on_max_steps=True,
    )
    assert artifacts.summary_path.is_file()
    rows = [
        json.loads(line)
        for line in artifacts.episode_rows_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1
    row = rows[0]
    assert row["truncated"] is True
    assert row["terminated"] is False
    assert row["success"] is False
    assert row["fleet_makespan"] is None
    assert row["termination_reason"] == "max_policy_steps_exceeded:2"
    assert row["policy_calls"] == 2
