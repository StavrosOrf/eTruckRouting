"""The hours-aware reward of amendment 56: weight, hinge, return identity, and forks with a new reward."""

import shutil
from dataclasses import asdict, replace

import numpy as np
import pytest
import yaml
from generalist_harness import small_config

from algo.canonical_ppo import PPOConfig
from algo.generalist_observation import ObservationSpec
from algo.generalist_policy import GeneralistPolicyConfig
from algo.generalist_ppo import (
    GeneralistPPO,
    ReferenceScale,
    ReferenceTable,
    SuiteProblem,
    SuiteReward,
    SuiteVecEnv,
    load_gate_hours,
    planner_baseline,
    run_reference_episodes,
)


COMPONENTS = ("static", "same_day")


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    folder = tmp_path_factory.mktemp("suite")
    problems = []
    for component in COMPONENTS:
        path = folder / f"{component}.yaml"
        path.write_text(yaml.safe_dump(small_config(component, trucks=2, stops=4)))
        problems.append(SuiteProblem(component, str(path)))
    rows = {problem.name: {row["seed"]: row for row in run_reference_episodes(problem, range(6))} for problem in problems}
    return problems, rows


def _gate(rows, factor):
    return {name: {seed: factor * row["hours"] for seed, row in values.items()} for name, values in rows.items()}


REWARDS = [
    SuiteReward(reference="scenario"),
    SuiteReward(reference="scenario", hours_weight=2.5, late_weight=1.0),
    # Planner hours at half the reference's: the hinge binds on every episode.
    SuiteReward(reference="scenario", hours_excess_penalty=3.0, hours_excess_margin=0.04, late_weight=1.0),
]


@pytest.mark.parametrize("reward", REWARDS)
def test_the_return_is_the_score_with_the_hours_terms(suite, reward) -> None:
    problems, rows = suite
    table = ReferenceTable(rows, gate_hours=_gate(rows, 0.5))
    envs = SuiteVecEnv(problems, [(index, [1]) for index in range(len(problems))],
                       ObservationSpec(charger_budget=4), reward, table, cycle=False)
    generator = np.random.default_rng(0)
    observations, totals, records = envs.reset(), np.zeros(len(problems)), []
    while any(observation is not None for observation in observations):
        actions = [None if o is None else int(generator.choice(o.action_index)) for o in observations]
        observations, rewards, _, finished = envs.step(actions)
        totals += rewards
        records.extend((index, record) for index, record in enumerate(finished) if record is not None)
    envs.close()
    assert len(records) == len(problems)
    for index, record in records:
        assert totals[index] == pytest.approx(record["score"], abs=1e-4)


def test_the_weight_and_the_hinge_by_hand() -> None:
    summary = {"hours": 110.0, "served": 9, "late": 2, "lost": 1, "failed": False, "dynamic": True, "unserved": 3,
               "success": False, "completed_fraction": 0.5}
    scale = ReferenceScale(hours=100.0, tasks=10.0, gate_hours=100.0)
    base = (2 * 9 - 0.5 * 2 - 1 * 1) / 10 - 1 * 3 / 10
    assert SuiteReward().score(summary, scale) == pytest.approx(1 - 1.1 + base)
    assert SuiteReward(hours_weight=3.0).score(summary, scale) == pytest.approx(3 * (1 - 1.1) + base)
    # 10 % over the planner, 4 % free: 6 % charged at L = 5.
    hinge = SuiteReward(hours_excess_penalty=5.0, hours_excess_margin=0.04)
    assert hinge.score(summary, scale) == pytest.approx(1 - 1.1 + base - 5 * 0.06)
    assert hinge.score(summary, replace(scale, gate_hours=120.0)) == pytest.approx(1 - 1.1 + base)
    with pytest.raises(ValueError, match="gate_hours"):
        hinge.score(summary, replace(scale, gate_hours=None))


def test_reward_weights_are_checked() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        SuiteReward(hours_weight=-1.0)
    with pytest.raises(ValueError, match="nonnegative"):
        SuiteReward(hours_excess_penalty=float("nan"))
    with pytest.raises(ValueError, match="below 1"):
        SuiteReward(hours_excess_margin=1.0)


def test_gate_hours_are_read_per_seed_and_carried_by_every_scale(suite, tmp_path) -> None:
    import json

    problems, rows = suite
    name = problems[1].name
    (tmp_path / name).mkdir()
    (tmp_path / name / "planner_train.json").write_text(json.dumps([{"seed": 2, "hours": 40.0}]))
    (tmp_path / name / "planner_validation.json").write_text(json.dumps([{"seed": 10**9, "hours": 41.0}]))
    gate = load_gate_hours(tmp_path, problems)
    assert gate == {problems[0].name: {}, name: {2: 40.0, 10**9: 41.0}}
    table = ReferenceTable(rows, gate_hours=gate)
    assert table.scale(name, 2, "scenario")[0].gate_hours == 40.0
    assert table.scale(name, 2, "problem")[0].gate_hours == 40.0  # paired whatever the reference mode
    assert table.scale(name, 10**9, "scenario")[0].gate_hours == 41.0  # a median scale keeps the seed's hours
    assert table.scale(problems[0].name, 2, "scenario")[0].gate_hours is None


def test_the_planner_baseline_is_scored_with_the_hinge(suite, tmp_path) -> None:
    import json

    problems, rows = suite
    for problem in problems:
        (tmp_path / problem.name).mkdir()
        (tmp_path / problem.name / "planner_train.json").write_text(json.dumps(list(rows[problem.name].values())))
    reward = SuiteReward(reference="scenario", hours_excess_penalty=4.0)
    table = ReferenceTable(rows, gate_hours=load_gate_hours(tmp_path, problems))
    scores = planner_baseline(tmp_path, problems, table, reward)
    # Against its own hours the planner is never over: the hinge leaves its score alone.
    plain = planner_baseline(tmp_path, problems, table, replace(reward, hours_excess_penalty=0.0))
    assert scores == plain


def _trainer(problems, rows, reward):
    config = PPOConfig(total_timesteps=2 * 8 * 4, num_envs=4, rollout_steps=8, minibatch_size=16, epochs=1, seed=3)
    policy = GeneralistPolicyConfig(hidden_dim=16, encoder_layers=1, charger_budget=4)
    return GeneralistPPO(policy, config, problems, ReferenceTable(rows, gate_hours=_gate(rows, 1.0)), reward,
                         [list(range(6))] * len(problems))


def test_a_new_reward_is_accepted_at_update_0_only_and_configs_match_by_content(suite, tmp_path) -> None:
    problems, rows = suite
    old, new = SuiteReward(reference="scenario"), SuiteReward(reference="scenario", hours_excess_penalty=2.0)
    first = _trainer(problems, rows, old)
    first.save_training(tmp_path / "update0.pt", {"best_score": 1.0})
    first.learn(lambda record: record["update"] == 1)
    first.save_training(tmp_path / "update1.pt")
    first.close()

    second = _trainer(problems, rows, new)
    with pytest.raises(ValueError, match="reward differs"):
        second.load_training(tmp_path / "update0.pt")
    with pytest.raises(ValueError, match="update 0 only"):
        second.load_training(tmp_path / "update1.pt", allow_reward_change=True)
    assert second.load_training(tmp_path / "update0.pt", allow_reward_change=True) == {"best_score": 1.0}
    assert second.reward_changed_on_resume == asdict(old)
    second.close()

    # A checkpoint written before the hours fields existed holds their defaults.
    from algo.checkpoint_io import load_trusted_training, save_torch_atomic

    state = load_trusted_training(tmp_path / "update1.pt")
    for key in ("hours_weight", "hours_excess_penalty", "hours_excess_margin"):
        del state["reward"][key]
    save_torch_atomic(state, tmp_path / "old.pt")
    third = _trainer(problems, rows, old)
    third.load_training(tmp_path / "old.pt")
    assert third.reward_changed_on_resume is None

    # The same configurations copied to another folder (a new campaign) match; a changed one does not.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    copies = []
    for problem in problems:
        shutil.copy2(problem.config, elsewhere / f"{problem.name}.yaml")
        copies.append(SuiteProblem(problem.name, str(elsewhere / f"{problem.name}.yaml"), problem.teacher))
    third.close()
    fourth = _trainer(copies, rows, old)
    fourth.load_training(tmp_path / "update1.pt")
    fourth.close()
    (elsewhere / "static.yaml").write_text((elsewhere / "static.yaml").read_text() + "# another configuration\n")
    fifth = _trainer(copies, rows, old)
    with pytest.raises(ValueError, match="problem suite differs"):
        fifth.load_training(tmp_path / "update1.pt")
    fifth.close()
