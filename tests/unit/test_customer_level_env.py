"""Customer-level long-haul decisions (suite_v13): one step per customer choice, rules in between, no planner."""

import numpy as np
import pytest
import torch
from generalist_harness import small_config

from algo.generalist_customer_level import (
    CUSTOMER_LEVEL_FEATURE_NAMES,
    DEPOT,
    CustomerLevelController,
    LonghaulCustomerTeacher,
    nearest_feasible,
    parse_customer_level,
    plan_follower,
)
from algo.generalist_observation import GeneralistEnv, ObservationSpec, collate, feature_dims
from algo.generalist_policy import GeneralistActorCritic, GeneralistPolicyConfig
from EVRoutingEnv.state.feasibility import ActionKind

SPEC = ObservationSpec(charger_budget=4, customer_level=("lh_plain",))


def _env(component="static", spec=SPEC, **sizes):
    return GeneralistEnv(small_config(component, **{"trucks": 2, "stops": 4, **sizes}), spec)


def _routes(env) -> dict[int, list[int]]:
    """Customers dealt to the trucks in slot order, alternately."""
    nodes = [int(task.node_id) for task in env.joint_instance.tasks]
    return {int(truck.truck_id): nodes[index :: len(env.trucks)] for index, truck in enumerate(env.trucks)}


def _play(env, choose, seed=0):
    observation, _ = env.reset(seed=seed)
    observations, actions, rewards = [], [], []
    done = False
    while not done:
        observations.append(observation)
        action = int(choose(env, env.customer_driver, [int(a) for a in observation.action_index]))
        actions.append(action)
        observation, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        done = terminated or truncated
    return observations, actions, rewards


def test_the_view_offers_only_customers_and_the_depot_and_steps_at_customer_events() -> None:
    env = _env()
    assert env.customer_driver is not None
    generator = np.random.default_rng(0)
    observations, actions, _ = _play(env, lambda env, driver, options: options[generator.integers(len(options))])
    from algo.generalist_observation import ACTION_FEATURE_NAMES

    allowed = [ACTION_FEATURE_NAMES.index(f"kind_{kind}") for kind in (ActionKind.CUSTOMER, ActionKind.DEPOT)]
    kind_columns = [index for index, name in enumerate(ACTION_FEATURE_NAMES) if name.startswith("kind_")]
    width = feature_dims(SPEC)["action"]
    for observation in observations:
        assert observation.actions.shape[1] == width and observation.num_actions >= 1
        kinds = observation.actions[:, kind_columns].argmax(axis=1)
        assert set(np.asarray(kind_columns)[kinds].tolist()) <= set(allowed)
        assert observation.actions[-1, ACTION_FEATURE_NAMES.index("kind_depot")] == 1.0  # the depot comes last
    driver = env.customer_driver
    assert driver.stats["decisions"] == len(actions) < driver.stats["primitive_steps"]
    assert env.episode_steps == driver.stats["primitive_steps"]


def test_a_reserved_customer_is_offered_to_no_other_truck() -> None:
    env = _env()
    observation, _ = env.reset(seed=1)
    driver = env.customer_driver
    executor = driver.executor
    active = int(env.active_truck_id)
    other = next(int(truck.truck_id) for truck in env.trucks if int(truck.truck_id) != active)
    customer = int(next(a for a in observation.action_index if a != executor.depot_action))
    node = int(executor.tasks[customer - executor.n_chargers].node_id)
    driver.reservations[other] = node
    assert customer not in driver.candidates(env)
    assert observation.candidate(customer) is not None  # the view built before the reservation offered it
    view = env._get_observation()
    assert view.candidate(customer) is None
    with pytest.raises(ValueError, match="reserved by another truck"):
        driver.assign(env, customer)


def test_the_customer_level_view_and_the_controller_play_the_same_episode() -> None:
    from scripts.campaigns.generalist_bks_common import fast_env_class
    from algo.generalist_ppo import episode_summary

    env = _env()
    env.reset(seed=2)
    routes = _routes(env)
    _, actions, rewards = _play(env, plan_follower(routes), seed=2)
    macro_summary = episode_summary(env)
    primitive = fast_env_class()(small_config("static", trucks=2, stops=4), verbose=False, enable_plotting=False)
    primitive.reset(seed=2)
    controller = CustomerLevelController(plan_follower(routes))
    total, done = 0.0, False
    while not done:
        _, reward, terminated, truncated, _ = primitive.step(controller(primitive))
        total += reward
        done = terminated or truncated
    assert controller.macro == actions
    reference = episode_summary(primitive)
    for key in ("success", "served", "hours", "steps", "failed"):
        assert macro_summary[key] == reference[key], key
    assert sum(rewards) == pytest.approx(total)


def test_no_planner_runs_at_decision_time(monkeypatch) -> None:
    from EVRoutingEnv.baselines.optimization.longhaul import continuation, planner

    def refuse(*args, **kwargs):
        raise AssertionError("a planner ran at decision time")

    monkeypatch.setattr(planner.LonghaulPlanner, "solve", refuse)
    monkeypatch.setattr(continuation.ContinuationSearch, "solve", refuse)
    env = _env()
    _play(env, nearest_feasible, seed=3)
    assert env.customer_driver.stats["decisions"] > 0


def test_replaying_the_choices_reproduces_the_states() -> None:
    env = _env()
    generator = np.random.default_rng(4)
    first, actions, _ = _play(env, lambda env, driver, options: options[generator.integers(len(options))], seed=4)
    replay = iter(actions)
    second, again, _ = _play(env, lambda env, driver, options: next(replay), seed=4)
    assert again == actions
    for a, b in zip(first, second, strict=True):
        assert np.array_equal(a.action_index, b.action_index) and np.array_equal(a.actions, b.actions)


def test_the_teacher_labels_a_candidate_and_respects_reservations() -> None:
    env = _env()
    teacher = LonghaulCustomerTeacher()
    observation, _ = env.reset(seed=5)
    labelled = 0
    done = False
    while not done:
        action = teacher(env)
        assert observation.candidate(action) is not None, (action, observation.action_index)
        labelled += 1
        observation, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    assert labelled == env.customer_driver.stats["decisions"]


def test_a_policy_scores_customer_level_and_primitive_states_together() -> None:
    torch.manual_seed(0)
    policy = GeneralistActorCritic(GeneralistPolicyConfig(hidden_dim=16, encoder_layers=1, charger_budget=4,
                                                          customer_level=("lh_plain",), actor_heads="class",
                                                          critic_heads="class")).eval()
    macro = _play(_env(), nearest_feasible, seed=6)[0][:3]
    hos = GeneralistEnv(small_config("hos", trucks=2, stops=4), SPEC)  # an hours-of-service problem stays primitive
    assert hos.customer_driver is None
    observation, _ = hos.reset(seed=0)
    assert np.all(observation.actions[:, -len(CUSTOMER_LEVEL_FEATURE_NAMES):] == 0)
    with torch.no_grad():
        output = policy(collate([*macro, observation]))
    assert torch.isfinite(output.values).all()
    assert policy.config.observation_spec.customer_level == ("lh_plain",)


def test_customer_level_entries_are_checked() -> None:
    assert parse_customer_level(["lh_plain", "lh_hos:R3"]) == {"lh_plain": "R2", "lh_hos": "R3"}
    for bad in (["sameday"], ["lh_plain:R9"], ["lh_plain", "lh_plain:R1"]):
        with pytest.raises(ValueError):
            parse_customer_level(bad)


def test_customer_choices_replay_as_demonstrations_with_no_misses(tmp_path) -> None:
    import yaml

    from algo.generalist_imitation import demonstration_episodes
    from algo.generalist_ppo import SuiteProblem, replay_demonstrations
    from scripts.campaigns.generalist_bks_common import fast_env_class

    config = small_config("static", trucks=2, stops=4)
    path = tmp_path / "x_plain.yaml"
    path.write_text(yaml.safe_dump(config))
    problem = SuiteProblem("x_plain", str(path))
    primitive = fast_env_class()(str(path), verbose=False, enable_plotting=False)
    rows = []
    for seed in (0, 1, 2):
        primitive.reset(seed=seed)
        controller = CustomerLevelController(plan_follower(_routes(primitive)))
        done = False
        while not done:
            _, _, terminated, truncated, _ = primitive.step(controller(primitive))
            done = terminated or truncated
        rows.append({"problem": "x_plain", "seed": seed, "actions": list(controller.macro), "failed": False})
    (tmp_path / "x_plain").mkdir()
    import json

    (tmp_path / "x_plain" / "customer_demonstrations.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="customer level"):
        demonstration_episodes([problem], [[0, 1, 2]], 3, demonstrations=tmp_path / "missing",
                               customer_problems=["x_plain"])
    episodes, sources = demonstration_episodes([problem], [[0, 1, 2]], 3, demonstrations=tmp_path,
                                               customer_problems=["x_plain"])
    assert sources["x_plain"]["used"] == 3 and sources["x_plain"]["source"].endswith("customer_demonstrations.json")
    observations, labels, coverage = replay_demonstrations([problem], SPEC, episodes)
    assert coverage["misses"] == {} and coverage["kept"] == sum(len(row["actions"]) for row in rows) == len(labels)
    assert all(observation.candidate(int(observation.action_index[label])) == label
               for observation, label in zip(observations, labels, strict=True))
