"""The long wait of amendment 61: a second wait for the policy, its input column, the wait cost and the fork."""

import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from generalist_harness import small_config

from algo.canonical_ppo import PPOConfig
from algo.checkpoint_io import load_trusted_training, save_torch_atomic
from algo.generalist_imitation import store_fingerprint
from algo.generalist_observation import (
    ACTION_FEATURE_NAMES,
    GeneralistEnv,
    ObservationSpec,
    collate,
    feature_dims,
    imitation_view,
)
from algo.generalist_policy import GeneralistActorCritic, GeneralistPolicyConfig
from algo.generalist_ppo import GeneralistPPO, ReferenceTable, SuiteProblem, SuiteReward, SuiteVecEnv, run_reference_episodes
from EVRoutingEnv.state.feasibility import ActionKind, joint_action_feasibility

SEED = 1_000_000_003
LONG = ObservationSpec(charger_budget=4, long_wait_hours=2.0)
PLAIN = ObservationSpec(charger_budget=4)
WAIT_ONE_HOT = [f"kind_{kind}" for kind in ActionKind if kind is not ActionKind.WAIT_LONG].index("kind_wait")


def _env(spec):
    return GeneralistEnv(small_config("same_day", trucks=2, stops=4), spec, problem="same_day")


def _kind(env, action):
    return joint_action_feasibility(env)[int(action)].action_kind


def _first_action(observation, env, avoid=(ActionKind.WAIT_LONG,)):
    """The first candidate that is not of an ``avoid`` kind (a fixed, policy-free rollout)."""
    return next(int(action) for action in observation.action_index if _kind(env, action) not in avoid)


def test_without_the_long_wait_the_actions_and_the_view_are_unchanged() -> None:
    plain, longer = _env(PLAIN), _env(LONG)
    assert ActionKind.WAIT_LONG not in plain.extra_action_kinds
    assert longer.extra_action_kinds == (*plain.extra_action_kinds, ActionKind.WAIT_LONG)
    assert longer.action_space.n == plain.action_space.n + 1
    assert feature_dims(PLAIN)["action"] == len(ACTION_FEATURE_NAMES)
    assert feature_dims(LONG)["action"] == len(ACTION_FEATURE_NAMES) + 1
    # The same seed and the same actions: the same states; the long-wait view is the plain one plus the
    # long-wait row (last) and its flag column, which imitation_view takes away again.
    first, _ = plain.reset(seed=SEED)
    second, _ = longer.reset(seed=SEED)
    seen_long = 0
    for _ in range(60):
        kinds = [_kind(longer, action) for action in second.action_index]
        if ActionKind.WAIT_LONG in kinds:
            seen_long += 1
            assert kinds[-1] is ActionKind.WAIT_LONG and kinds.count(ActionKind.WAIT_LONG) == 1
            wait, flagged = kinds.index(ActionKind.WAIT), len(kinds) - 1
            assert second.actions[flagged, WAIT_ONE_HOT] == 1.0 and second.actions[flagged, -1] == 1.0
            assert second.actions[wait, -1] == 0.0
            np.testing.assert_array_equal(second.actions[flagged, :-1], second.actions[wait, :-1])
        view = imitation_view(second, LONG)
        np.testing.assert_array_equal(view.actions[:, :-1], first.actions)
        assert not view.actions[:, -1].any()
        np.testing.assert_array_equal(view.action_index, first.action_index)
        for name in ("trucks", "tasks", "chargers", "context", "edges"):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
        action = _first_action(first, plain)
        first, _, done, truncated, _ = plain.step(action)
        second, _, done_long, truncated_long, _ = longer.step(action)
        assert (done, truncated) == (done_long, truncated_long)
        if done or truncated:
            break
    assert seen_long > 0
    assert plain.wait_decisions == longer.wait_decisions


def test_a_long_wait_lasts_until_news_or_its_hours_and_is_counted() -> None:
    env = _env(LONG)
    observation, _ = env.reset(seed=SEED)
    for _ in range(200):
        long = [a for a in observation.action_index if _kind(env, a) is ActionKind.WAIT_LONG]
        if long:
            break
        observation, _, done, truncated, _ = env.step(_first_action(observation, env, (ActionKind.WAIT_LONG, ActionKind.WAIT)))
        assert not (done or truncated)
    else:
        pytest.fail("no long wait was offered")
    truck, now = env.active_truck_id, float(env.global_clock)
    upcoming = env.request_engine.next_information_time(now)
    expected = min(now + 2.0, upcoming) if upcoming is not None else now + 2.0
    before = env.wait_decisions
    env.step(int(long[0]))
    assert env.wait_decisions == before + 1
    event = min(event for event in env.event_queue if event.truck_id == truck)
    assert event.data == {"reason": "wait_complete", "start": now, "hours": 2.0}
    assert event.time == pytest.approx(expected)


def test_imitation_view_pads_a_plain_state_and_refuses_another_width() -> None:
    observation, _ = _env(PLAIN).reset(seed=SEED)
    view = imitation_view(observation, LONG)
    assert view.actions.shape == (observation.actions.shape[0], observation.actions.shape[1] + 1)
    assert not view.actions[:, -1].any()
    assert imitation_view(observation, PLAIN) is observation
    with pytest.raises(ValueError, match="action columns"):
        imitation_view(observation, ObservationSpec(charger_budget=4, plan_conditioned=True, long_wait_hours=2.0))


def test_a_view_without_the_long_wait_keeps_its_store_fingerprint(tmp_path) -> None:
    config = tmp_path / "same_day.yaml"
    config.write_text(yaml.safe_dump(small_config("same_day")))
    problems = [SuiteProblem("same_day", str(config))]
    episodes = [(0, 1, [3, 4, 5])]
    legacy = hashlib.sha256()
    legacy.update(b"same_day")
    legacy.update(hashlib.sha256(config.read_bytes()).hexdigest().encode())
    view = asdict(PLAIN)
    del view["long_wait_hours"]
    del view["customer_level"]  # the view of the stores written before either field existed (suite_v13 too)
    assert set(view) == {"charger_budget", "fleet_assignment", "plan_conditioned", "charge_plan"}
    legacy.update(json.dumps(view, sort_keys=True).encode())
    legacy.update(json.dumps([0, 1, [3, 4, 5]]).encode())
    assert store_fingerprint(problems, PLAIN, episodes) == legacy.hexdigest()
    assert store_fingerprint(problems, LONG, episodes) != legacy.hexdigest()


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    folder = tmp_path_factory.mktemp("suite")
    path = folder / "same_day.yaml"
    path.write_text(yaml.safe_dump(small_config("same_day", trucks=2, stops=4)))
    problems = [SuiteProblem("same_day", str(path))]
    rows = {"same_day": {row["seed"]: row for row in run_reference_episodes(problems[0], range(6))}}
    return problems, rows


def test_the_return_is_the_score_with_the_wait_cost(suite) -> None:
    problems, rows = suite
    reward = SuiteReward(reference="scenario", wait_cost=0.5)
    envs = SuiteVecEnv(problems, [(0, [1]), (0, [2])], LONG, reward, ReferenceTable(rows), cycle=False)
    generator = np.random.default_rng(0)
    observations, totals, records = envs.reset(), np.zeros(2), []
    def choose(index, observation):
        if observation is None:
            return None
        # A long wait's one-hot is the wait's (its flag column tells them apart).
        waiting = [int(a) for row, a in zip(observation.actions, observation.action_index) if row[WAIT_ONE_HOT] == 1.0]
        if waiting and generator.random() < 0.5:
            return int(generator.choice(waiting))  # waits half the time they are offered
        return int(generator.choice(observation.action_index))

    while any(observation is not None for observation in observations):
        actions = [choose(index, observation) for index, observation in enumerate(observations)]
        observations, rewards, _, finished = envs.step(actions)
        totals += rewards
        records.extend((index, record) for index, record in enumerate(finished) if record is not None)
    envs.close()
    assert len(records) == 2 and any(record["waits"] > 0 for _, record in records)
    for index, record in records:
        assert totals[index] == pytest.approx(record["score"], abs=1e-4)
        free = SuiteReward(reference="scenario").score(record, ReferenceTable(rows).scale("same_day", record["seed"], "scenario")[0])
        scale = ReferenceTable(rows).scale("same_day", record["seed"], "scenario")[0]
        assert record["score"] == pytest.approx(free - 0.5 * record["waits"] / scale.tasks)
    # A stored summary without a wait count (the planner's) counts none.
    summary = {key: value for key, value in records[0][1].items() if key != "waits"}
    scale = ReferenceTable(rows).scale("same_day", records[0][1]["seed"], "scenario")[0]
    assert reward.score(summary, scale) == pytest.approx(SuiteReward(reference="scenario").score(summary, scale))


def _trainer(problems, rows, spec):
    config = PPOConfig(total_timesteps=2 * 8 * 2, num_envs=2, rollout_steps=8, minibatch_size=8, epochs=1, seed=3)
    policy = GeneralistPolicyConfig(hidden_dim=16, encoder_layers=1, charger_budget=spec.charger_budget,
                                    long_wait_hours=spec.long_wait_hours)
    return GeneralistPPO(policy, config, problems, ReferenceTable(rows), SuiteReward(reference="scenario"),
                         [list(range(6))] * len(problems))


def test_a_long_wait_is_added_at_update_0_only_with_its_column_at_zero(suite, tmp_path) -> None:
    problems, rows = suite
    first = _trainer(problems, rows, PLAIN)
    first.learn(lambda record: record["update"] == 1)  # moves the statistics and Adam's moments
    first.completed_updates = 0  # stands for the state after the imitation stage
    first.save_training(tmp_path / "update0.pt")
    first.learn(lambda record: record["update"] == 2)
    first.save_training(tmp_path / "update1.pt")
    old = first.policy
    first.close()

    second = _trainer(problems, rows, LONG)
    with pytest.raises(ValueError, match="policy configuration differs"):
        second.load_training(tmp_path / "update0.pt")
    with pytest.raises(ValueError, match="update 0 only"):
        second.load_training(tmp_path / "update1.pt", allow_long_wait=True)
    second.load_training(tmp_path / "update0.pt", allow_long_wait=True)
    assert second.long_wait_added_on_resume
    saved = load_trusted_training(tmp_path / "update0.pt")
    width = feature_dims(PLAIN)["action"]
    weight = second.policy.action_head.action_proj.weight.detach()
    assert not weight[:, width].any()
    torch.testing.assert_close(weight[:, :width], saved["policy"]["action_head.action_proj.weight"][:, :width])
    torch.testing.assert_close(weight[:, width + 1:], saved["policy"]["action_head.action_proj.weight"][:, width:])

    # Same states, same scores: the old policy on the plain view, the widened one on the long-wait view
    # without its long-wait row; and the long wait ties with the wait it flags.
    reference = GeneralistActorCritic(old.config)
    reference.load_state_dict(saved["policy"])
    reference.eval()
    second.policy.eval()
    plain, longer = _env(PLAIN), _env(LONG)
    first_view, _ = plain.reset(seed=SEED)
    second_view, _ = longer.reset(seed=SEED)
    ties = 0
    with torch.no_grad():
        for _ in range(40):
            before = reference(collate([first_view])).logits[0, : first_view.num_actions]
            after = second.policy(collate([imitation_view(second_view, LONG)])).logits[0, : first_view.num_actions]
            torch.testing.assert_close(after, before, rtol=1e-5, atol=1e-5)
            kinds = [_kind(longer, action) for action in second_view.action_index]
            if ActionKind.WAIT_LONG in kinds:
                full = second.policy(collate([second_view])).logits[0, : second_view.num_actions]
                assert full[-1].item() == pytest.approx(full[kinds.index(ActionKind.WAIT)].item(), abs=1e-6)
                ties += 1
            action = _first_action(first_view, plain)
            first_view, _, done, truncated, _ = plain.step(action)
            second_view, *_ = longer.step(action)
            if done or truncated:
                break
    assert ties > 0
    second.close()

    # A checkpoint written before the field existed holds its default and resumes plainly.
    state = load_trusted_training(tmp_path / "update1.pt")
    del state["policy_config"]["long_wait_hours"]
    save_torch_atomic(state, tmp_path / "older.pt")
    third = _trainer(problems, rows, PLAIN)
    third.load_training(tmp_path / "older.pt")
    assert not third.long_wait_added_on_resume
    third.close()


def test_the_cli_forks_a_long_wait_arm_from_update_0(suite, tmp_path) -> None:
    """The arm of amendment 61 end to end: imitation (stored demonstrations in the plain view, DAgger states in the
    long-wait view), the fork with a new reward and the long wait, PPO with the imitation term, and the final policy's
    view."""
    from scripts.training import train_generalist_ppo as cli

    problems, rows = suite
    (tmp_path / "problems.json").write_text(json.dumps([asdict(problem) for problem in problems]))
    references = tmp_path / "references"
    references.mkdir()
    for name, values in rows.items():
        (references / f"{name}.json").write_text(json.dumps({str(seed): row for seed, row in values.items()}))
    demonstrations = tmp_path / "bks" / "same_day"
    demonstrations.mkdir(parents=True)
    (demonstrations / "train_demonstrations.json").write_text(json.dumps(list(rows["same_day"].values())))
    common = [
        "--problems", str(tmp_path / "problems.json"), "--references", str(references),
        "--num-envs", "2", "--rollout-steps", "4", "--minibatch-size", "4", "--epochs", "1",
        "--hidden-dim", "16", "--encoder-layers", "1", "--charger-budget", "4",
        "--bc-episodes", "2", "--pretrain-epochs", "1", "--demonstrations", str(tmp_path / "bks"),
        "--demonstration-store", str(tmp_path / "store"),
        "--bc-coefficient", "0.5", "--bc-batch-size", "8",
        "--dagger-expert", "same_day=algo.generalist_experts:rolling_request",
        "--dagger-every", "1", "--dagger-episodes", "1", "--dagger-envs-per-problem", "1",
        "--dagger-pretrain-rounds", "1", "--dagger-pretrain-epochs", "1",
        "--train-scenarios", "6", "--validation-scenarios", "1", "--validate-every", "100",
        "--rollout-workers", "1", "--total-timesteps", "16", "--output", str(tmp_path / "training"),
    ]
    cli.main([*common, "--run-name", "main"])
    run = tmp_path / "training" / "main"
    stores = sorted(path.name for path in (tmp_path / "store").iterdir())
    fork = tmp_path / "training" / "fork"
    fork.mkdir()
    shutil.copy2(run / "training_update0.pt", fork / "training.pt")
    forked = [*common, "--run-name", "fork", "--long-wait-hours", "2", "--wait-cost", "0.01",
              "--resume", str(fork / "training.pt")]
    with pytest.raises(ValueError, match="policy configuration differs"):
        cli.main(forked)
    shutil.copy2(run / "training_update0.pt", fork / "training.pt")
    # The wait cost changes the reward too: the arm forks with both flags.
    with pytest.raises(ValueError, match="reward differs"):
        cli.main([*forked, "--resume-with-long-wait"])
    shutil.copy2(run / "training_update0.pt", fork / "training.pt")
    cli.main([*forked, "--resume-with-long-wait", "--resume-with-new-reward"])
    # The demonstrations came from the same store (the plain view's fingerprint).
    assert sorted(path.name for path in (tmp_path / "store").iterdir()) == stores
    record = json.loads((fork / "run_config.json").read_text())
    assert record["forked_long_wait_hours"] == 2.0 and record["reward"]["wait_cost"] == 0.01
    assert [row["update"] for row in json.loads((fork / "validation_history.json").read_text())][0] == 0
    final = GeneralistPolicyConfig.load(fork / "final_config.json")
    assert final.long_wait_hours == 2.0
    env = GeneralistEnv(problems[0].config, final.observation_spec, problem="same_day")
    assert ActionKind.WAIT_LONG in env.extra_action_kinds
    # A later plain resume of the fork (its own state now has the long wait) needs no flag.
    cli.main(forked)
    assert Path(fork / "final.pt").exists()
