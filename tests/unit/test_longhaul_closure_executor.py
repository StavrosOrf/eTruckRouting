"""The closure executor of amendment 57: the plan driven without the per-decision route search."""

from dataclasses import replace

import pytest
from generalist_harness import small_config

from algo.generalist_observation import GeneralistEnv, ObservationSpec
from algo.generalist_plans import static_settings
from EVRoutingEnv.baselines.optimization.longhaul.closure_executor import ClosureExecutor
from EVRoutingEnv.baselines.optimization.longhaul.continuation import ContinuationSearch
from EVRoutingEnv.baselines.optimization.longhaul.planner import PlannerSettings

SEED = 1_000_000_003


def _executor(component, rule="R2"):
    env = GeneralistEnv(small_config(component, trucks=2, stops=4), ObservationSpec(charger_budget=4), problem="small")
    env.reset(seed=SEED)
    settings = replace(static_settings(), replan="none", restarts=1,
                       planner=PlannerSettings(iterations=200, time_limit_seconds=2.0))
    executor = ClosureExecutor(settings, charge_rule=rule)
    executor._key = (id(env), int(env.scenario_seed))
    executor._setup(env)  # the time-0 plan (its route durations are verified with the search once)
    return env, executor


@pytest.mark.parametrize("component", ["static", "hos"])
def test_an_episode_is_played_without_the_route_search(component, monkeypatch) -> None:
    env, executor = _executor(component)

    def refuse(*args, **kwargs):
        raise AssertionError("the closure executor called the continuation search")

    monkeypatch.setattr(ContinuationSearch, "solve", refuse)
    for _ in range(5000):
        _, _, terminated, truncated, _ = env.step(executor(env))
        if terminated or truncated:
            break
    assert terminated or truncated
    assert executor.stats["closure_moves"] > 0
    assert executor.stats["decisions"] >= executor.stats["closure_moves"] + executor.stats["fallbacks"]


def test_the_chain_joins_closure_paths_through_every_stop_to_the_depot() -> None:
    env, executor = _executor("static")
    truck = env.trucks[0]
    nodes = executor.remaining(env, truck)
    here = executor.net.position[int(truck.current_node)]
    chain = executor.chain(here, nodes)
    assert chain and chain[-1] == executor.depot
    visited = [executor.net.position[n] for n in nodes]
    positions = [chain.index(stop) for stop in visited]
    assert positions == sorted(positions)  # customers in plan order
    previous = here
    for node in chain:
        assert executor.net.hop_ok(previous, node)
        previous = node


def test_the_charge_rules() -> None:
    env, executor = _executor("static", rule="R1")
    net = executor.net
    station = int(net.chargers[0])
    chain = net.path(station, executor.depot)
    segment = executor._energy(station, chain, to_station=True)
    level = executor.charge_level(0.0, station, chain)
    levels = sorted(executor.levels)
    assert level * net.capacity >= segment - 1e-9
    assert all(value * net.capacity < segment for value in levels if value < level)
    assert executor.charge_level(segment + 1.0, station, chain) is None  # covered: drive on
    executor.charge_rule, executor.top_level = "R3", 0.8
    capped = executor.charge_level(0.0, station, chain)
    assert capped is None or capped <= max(0.8, min(value for value in levels if value * net.capacity >= segment - 1e-9))
