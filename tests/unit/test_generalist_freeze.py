"""A frozen encoder with per-class heads (suite_v13): only the trained class's heads move, and the guard sees it."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
import yaml
from generalist_harness import small_config

from algo.canonical_ppo import PPOConfig
from algo.generalist_imitation import ImitationConfig, balanced_rows, class_weights
from algo.generalist_policy import GeneralistActorCritic, GeneralistPolicyConfig
from algo.generalist_ppo import (
    GeneralistPPO,
    ReferenceTable,
    SuiteProblem,
    SuiteReward,
    replay_demonstrations,
    run_reference_episodes,
)

# Names that problem_category reads as the class their configuration routes to.
COMPONENTS = {"x_plain": "static", "x_hos": "hos", "x_sameday": "same_day"}
POLICY = GeneralistPolicyConfig(hidden_dim=16, encoder_layers=1, charger_budget=4, actor_heads="class",
                                critic_heads="class")


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    folder = tmp_path_factory.mktemp("classes")
    problems = []
    for name, component in COMPONENTS.items():
        path = folder / f"{name}.yaml"
        path.write_text(yaml.safe_dump(small_config(component, trucks=2, stops=4)))
        problems.append(SuiteProblem(name, str(path)))
    rows = {problem.name: {row["seed"]: row for row in run_reference_episodes(problem, range(6))} for problem in problems}
    return problems, rows


def _trainer(problems, rows, imitation=None, **ppo):
    config = PPOConfig(**{"total_timesteps": 2 * 8 * 3, "num_envs": 2, "rollout_steps": 8, "minibatch_size": 8,
                          "epochs": 1, "seed": 5, **ppo})
    torch.manual_seed(0)
    return GeneralistPPO(POLICY, config, problems, ReferenceTable(rows), SuiteReward(reference="scenario"),
                         [list(range(6))] * len(problems), imitation=imitation)


def _hos(suite):
    problems, rows = suite
    return [problem for problem in problems if problem.name == "x_hos"], rows


def test_only_the_trained_class_is_trainable_and_optimised(suite) -> None:
    problems, rows = _hos(suite)
    trainer = _trainer(problems, rows)
    try:
        trainer.freeze(["lh_hos"])
        trainable = [name for name, parameter in trainer.policy.named_parameters() if parameter.requires_grad]
        assert trainable and all(name.startswith(("action_heads.lh_hos.", "value_heads.lh_hos.")) for name in trainable)
        optimised = [parameter for group in trainer.optimizer.param_groups for parameter in group["params"]]
        assert len(optimised) == len(trainable) == len(trainer._parameters)
        assert trainer.policy.encoder_frozen
        with pytest.raises(ValueError, match="train-classes"):
            trainer.freeze(["no_such_class"])
    finally:
        trainer.close()
    shared = GeneralistPPO(GeneralistPolicyConfig(hidden_dim=16, encoder_layers=1, charger_budget=4),
                           PPOConfig(total_timesteps=16, num_envs=1, rollout_steps=8, minibatch_size=8),
                           problems, ReferenceTable(rows), SuiteReward(), [list(range(6))])
    try:
        with pytest.raises(ValueError, match="actor-heads class"):
            shared.freeze(["lh_hos"])
    finally:
        shared.close()


def test_updates_cloning_and_the_anchor_move_only_the_trained_class(suite) -> None:
    problems, rows = _hos(suite)
    episodes = [(0, int(seed), list(row["actions"])) for seed, row in rows["x_hos"].items() if int(seed) < 2]
    observations, labels, _ = replay_demonstrations(problems, POLICY.observation_spec, episodes)
    trainer = _trainer(problems, rows, imitation=ImitationConfig(bc_coefficient=0.5, bc_coefficient_final=0.5,
                                                                 bc_batch_size=8))
    try:
        trainer.freeze(["lh_hos"])
        trainer.set_demonstrations(observations, labels)
        before = {name: tensor.clone() for name, tensor in trainer.policy.state_dict().items()}
        digest = trainer.frozen_digest()
        trainer.pretrain(observations, labels, epochs=1, learning_rate=1e-2, batch_size=8)
        trainer.learn(lambda record: record["update"] == 1)
        after = trainer.policy.state_dict()
        assert trainer.frozen_digest() == digest
        moved = {name for name in after if not torch.equal(after[name], before[name])}
        assert moved and all(name.startswith(("action_heads.lh_hos.", "value_heads.lh_hos.")) for name in moved)
        assert any(name.startswith("action_heads.lh_hos.") for name in moved)
        # The input statistics are part of the frozen state: observing changes nothing.
        trainer._observe(observations)
        assert trainer.frozen_digest() == digest
        # The guard sees any change to a frozen tensor.
        with torch.no_grad():
            trainer.policy.action_heads["drayage"].state_proj.bias.add_(1e-3)
        assert trainer.frozen_digest() != digest
    finally:
        trainer.close()


def test_a_frozen_run_resumes_only_when_frozen_the_same_way(suite, tmp_path) -> None:
    problems, rows = _hos(suite)
    first = _trainer(problems, rows)
    try:
        first.freeze(["lh_hos"])
        first.learn(lambda record: record["update"] == 1)
        first.save_training(tmp_path / "training.pt")
        digest = first.frozen_digest()
    finally:
        first.close()
    same = _trainer(problems, rows)
    try:
        same.freeze(["lh_hos"])
        same.load_training(tmp_path / "training.pt")
        assert same.frozen_digest() == digest and same.completed_updates == 1
        same.learn()
        assert same.frozen_digest() == digest
    finally:
        same.close()
    for classes in (None, ["lh_plain", "lh_hos"]):
        other = _trainer(problems, rows)
        try:
            if classes:
                other.freeze(classes)
            with pytest.raises(ValueError, match="frozen classes"):
                other.load_training(tmp_path / "training.pt")
        finally:
            other.close()


def test_class_balance_draws_and_weighs_every_class_equally() -> None:
    classes = np.asarray([0] * 90 + [3] * 9 + [4] * 1)
    rows = balanced_rows(classes, np.random.default_rng(0), 30_000)
    shares = np.bincount(classes[rows], minlength=5)[[0, 3, 4]] / len(rows)
    assert np.allclose(shares, 1 / 3, atol=0.02)
    weights = class_weights(classes)
    assert weights.mean() == pytest.approx(1.0)
    totals = [weights[classes == value].sum() for value in (0, 3, 4)]
    assert np.allclose(totals, totals[0])
    with pytest.raises(ValueError, match="bc_balance"):
        ImitationConfig(bc_balance="problem")


def test_the_cli_trains_one_frozen_class_from_a_class_checkpoint(suite, tmp_path) -> None:
    from scripts.training.train_generalist_ppo import main

    problems, rows = suite
    (tmp_path / "problems.json").write_text(json.dumps([asdict(problem) for problem in problems]))
    for name, values in rows.items():
        (tmp_path / f"{name}.json").write_text(json.dumps({str(seed): row for seed, row in values.items()}))
    torch.manual_seed(0)
    GeneralistActorCritic(POLICY).save(tmp_path / "source", prefix="pretrained")
    common = [
        "--problems", str(tmp_path / "problems.json"), "--references", str(tmp_path),
        "--rollout-steps", "4", "--minibatch-size", "4", "--epochs", "1",
        "--hidden-dim", "16", "--encoder-layers", "1", "--charger-budget", "4", "--bc-episodes", "0",
        "--train-scenarios", "6", "--validation-scenarios", "1", "--validate-every", "100",
        "--actor-heads", "class", "--critic-heads", "class", "--output", str(tmp_path / "training"),
    ]
    with pytest.raises(SystemExit, match="outside --train-classes"):
        main([*common, "--num-envs", "3", "--total-timesteps", "12", "--freeze-encoder",
              "--train-classes", "lh_hos", "--run-name", "wrong"])
    main([*common, "--num-envs", "1", "--total-timesteps", "8", "--train-problems", "x_hos",
          "--validation-problems", "trained", "--freeze-encoder", "--train-classes", "lh_hos",
          "--init-from", str(tmp_path / "source"), "--init-prefix", "pretrained", "--run-name", "cls_hos"])
    run = tmp_path / "training" / "cls_hos"
    assert json.loads((run / "frozen_digest.json").read_text())["classes"] == ["lh_hos"]
    start = GeneralistActorCritic.load(tmp_path / "source", prefix="pretrained").state_dict()
    final = GeneralistActorCritic.load(run, prefix="final").state_dict()
    changed = {name for name in start if not torch.equal(start[name], final[name])}
    assert changed and all(name.startswith(("action_heads.lh_hos.", "value_heads.lh_hos.")) for name in changed)
    validations = json.loads((run / "validation_history.json").read_text())
    assert set(validations[0]) >= {"x_hos"} and "x_plain" not in validations[0]


def test_cloning_with_the_long_wait_from_the_start_keeps_its_column_neutral(suite) -> None:
    """Stage I offers the long wait from the first update: demonstrations (stored without it) are observed and
    cloned with its column at zero, its statistics stay at (0, 1) and its weights at zero (suite_v13)."""
    from dataclasses import replace

    problems, rows = suite
    same_day = [problem for problem in problems if problem.name == "x_sameday"]
    config = replace(POLICY, long_wait_hours=2.0)
    episodes = [(0, int(seed), list(row["actions"])) for seed, row in rows["x_sameday"].items() if int(seed) < 2]
    observations, labels, _ = replay_demonstrations(same_day, replace(config.observation_spec, long_wait_hours=0.0),
                                                    episodes)
    ppo = PPOConfig(total_timesteps=16, num_envs=1, rollout_steps=8, minibatch_size=8, epochs=1, seed=5)
    trainer = GeneralistPPO(config, ppo, same_day, ReferenceTable(rows), SuiteReward(reference="scenario"),
                            [list(range(6))])
    try:
        column = trainer.policy.encoder.fixed_action_columns
        assert column == [observations[0].actions.shape[1]]  # the flag is the column the stored states lack
        trainer.pretrain(observations, labels, epochs=1, learning_rate=1e-2, batch_size=8)
        normalizer = trainer.policy.encoder.normalizer
        assert float(normalizer.action_mean[column[0]]) == 0.0 and float(normalizer.action_var[column[0]]) == 1.0
        for head in trainer.policy.action_heads.values():
            assert torch.count_nonzero(head.action_proj.weight[:, column[0]]) == 0
        trainer.learn(lambda record: record["update"] == 1)  # rollouts offer the long wait; statistics stay
        assert float(normalizer.action_mean[column[0]]) == 0.0 and float(normalizer.action_var[column[0]]) == 1.0
    finally:
        trainer.close()
