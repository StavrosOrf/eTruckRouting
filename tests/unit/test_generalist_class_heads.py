"""Five class action heads on one encoder (suite_v13): routing by published parameters, adoption, isolation."""

import glob
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from generalist_harness import random_observations, small_config, small_env

from algo.generalist_observation import CONTEXT_FEATURE_NAMES, ObservationSpec, collate
from algo.generalist_policy import (
    PROBLEM_CLASSES,
    GeneralistActorCritic,
    GeneralistPolicyConfig,
    config_class,
    problem_class,
)
from algo.generalist_ppo import problem_category

ROOT = Path(__file__).resolve().parents[2]
SPEC = ObservationSpec(charger_budget=4)
SMALL = dict(hidden_dim=32, encoder_layers=2, charger_budget=4)


def _as_drayage(observation):
    """A same-day state relabelled as drayage (the harness has no drayage problem): only the mode flags change."""
    context = observation.context.copy()
    context[CONTEXT_FEATURE_NAMES.index("mode_same_day")] = 0.0
    context[CONTEXT_FEATURE_NAMES.index("mode_drayage")] = 1.0
    return replace(observation, context=context)


def _by_class() -> dict[str, list]:
    """A few real states of each of the five classes."""
    hos = random_observations(small_env("hos", spec=SPEC, trucks=3, stops=7), seed=1, steps=3)
    same_day = random_observations(small_env("same_day", spec=SPEC), seed=2, steps=3)
    return {
        "lh_plain": random_observations(small_env("static", spec=SPEC), seed=0, steps=3),
        "lh_congested": random_observations(small_env("public", spec=SPEC), seed=3, steps=3),
        "lh_hos": hos,
        "sameday": same_day,
        "drayage": [_as_drayage(observation) for observation in same_day],
    }


def test_every_campaign_config_routes_by_its_published_parameters() -> None:
    seen = set()
    for directory in ("generalist_suite", "generalist_broad", "generalist_heldout", "generalist_heldout_large"):
        for path in sorted(glob.glob(str(ROOT / "EVRoutingEnv/config_files" / directory / "*.yaml"))):
            name = Path(path).stem
            config = yaml.safe_load(Path(path).read_text())
            assert config_class(config) == problem_category(name), name
            seen.add(config_class(config))
    assert seen == set(PROBLEM_CLASSES)


def test_the_context_route_agrees_with_the_config_route() -> None:
    for component, expected in (("static", "lh_plain"), ("public", "lh_congested"), ("hos", "lh_hos"),
                                ("same_day", "sameday")):
        assert config_class(small_config(component)) == expected
        observations = random_observations(small_env(component, spec=SPEC), seed=0, steps=2)
        route = problem_class(collate(observations).context)
        assert [PROBLEM_CLASSES[int(index)] for index in route] == [expected] * len(observations)


def test_a_row_without_exactly_one_mode_flag_has_no_class() -> None:
    context = torch.zeros(2, len(CONTEXT_FEATURE_NAMES))
    with pytest.raises(ValueError, match="mode flag"):
        problem_class(context)
    context[:, CONTEXT_FEATURE_NAMES.index("mode_static")] = 1.0
    context[1, CONTEXT_FEATURE_NAMES.index("mode_drayage")] = 1.0
    with pytest.raises(ValueError, match="mode flag"):
        problem_class(context)
    with pytest.raises(ValueError, match="no problem class"):
        config_class({"requests": {"mode": "pickup"}})


def test_hours_of_service_wins_over_public_charging_on_static_rows() -> None:
    context = torch.zeros(1, len(CONTEXT_FEATURE_NAMES))
    for name in ("mode_static", "hos_enabled", "public_charging"):
        context[0, CONTEXT_FEATURE_NAMES.index(name)] = 1.0
    assert PROBLEM_CLASSES[int(problem_class(context)[0])] == "lh_hos"


def test_class_heads_adopt_a_shared_policy_and_reproduce_it() -> None:
    torch.manual_seed(0)
    shared = GeneralistActorCritic(GeneralistPolicyConfig(**SMALL)).eval()
    family = GeneralistActorCritic(GeneralistPolicyConfig(**SMALL, critic_heads="family")).eval()
    family.adopt(shared.state_dict())
    classes = GeneralistActorCritic(GeneralistPolicyConfig(**SMALL, actor_heads="class", critic_heads="class")).eval()
    classes.adopt(shared.state_dict())
    from_family = GeneralistActorCritic(GeneralistPolicyConfig(**SMALL, actor_heads="class", critic_heads="class")).eval()
    from_family.adopt(family.state_dict())
    groups = _by_class()
    with torch.no_grad():
        for observations in groups.values():  # one class per batch: the same computation, bit for bit
            batch = collate(observations)
            reference = shared(batch)
            for model in (classes, from_family):
                output = model(batch)
                assert torch.equal(output.logits, reference.logits)
                assert torch.equal(output.values, reference.values)
        mixed = collate([observation for observations in groups.values() for observation in observations])
        reference, output = shared(mixed), classes(mixed)
        finite = torch.isfinite(reference.logits)
        assert torch.equal(finite, torch.isfinite(output.logits))
        assert torch.allclose(output.logits[finite], reference.logits[finite], atol=1e-6)
        assert torch.equal(output.logits.argmax(dim=-1), reference.logits.argmax(dim=-1))
        assert torch.allclose(output.values, reference.values, atol=1e-6)


def test_changing_one_class_head_changes_only_that_class() -> None:
    torch.manual_seed(1)
    policy = GeneralistActorCritic(GeneralistPolicyConfig(**SMALL, actor_heads="class", critic_heads="class")).eval()
    groups = _by_class()
    order = [name for name, observations in groups.items() for _ in observations]
    batch = collate([observation for observations in groups.values() for observation in observations])
    with torch.no_grad():
        before = policy(batch)
        for parameter in [*policy.action_heads["lh_hos"].parameters(), *policy.value_heads["lh_hos"].parameters()]:
            parameter.add_(0.5)
        after = policy(batch)
    for row, name in enumerate(order):
        same_logits = torch.equal(before.logits[row], after.logits[row])
        same_value = torch.equal(before.values[row], after.values[row])
        assert same_logits == same_value == (name != "lh_hos"), name


def test_class_configuration_round_trips_and_refuses_what_it_cannot_do(tmp_path) -> None:
    config = GeneralistPolicyConfig(**SMALL, actor_heads="class", critic_heads="class")
    policy = GeneralistActorCritic(config)
    policy.save(tmp_path, prefix="best")
    loaded = GeneralistActorCritic.load(tmp_path, prefix="best")
    assert loaded.config == config and set(loaded.action_heads) == set(PROBLEM_CLASSES)
    with pytest.raises(ValueError, match="actor_heads"):
        GeneralistPolicyConfig(**SMALL, actor_heads="per_problem")
    with pytest.raises(ValueError, match="plan margin"):
        GeneralistPolicyConfig(**SMALL, actor_heads="class", plan_conditioned=True, plan_default=True)
    shared = GeneralistActorCritic(GeneralistPolicyConfig(**SMALL))
    with pytest.raises(RuntimeError):
        shared.adopt(policy.state_dict())  # class heads do not shrink back to one


def test_an_old_configuration_file_loads_as_a_shared_policy(tmp_path) -> None:
    shared = GeneralistActorCritic(GeneralistPolicyConfig(**SMALL))
    shared.save(tmp_path, prefix="old")
    path = tmp_path / "old_config.json"
    text = path.read_text()
    import json

    payload = json.loads(text)
    payload.pop("actor_heads")
    path.write_text(json.dumps(payload))
    loaded = GeneralistActorCritic.load(tmp_path, prefix="old")
    assert loaded.config.actor_heads == "shared"
    assert np.isclose(sum(p.numel() for p in loaded.parameters()), sum(p.numel() for p in shared.parameters()))
