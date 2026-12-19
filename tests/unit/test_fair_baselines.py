"""Verification tests for fair CP-SAT, ALNS, and MPC baselines (Mode I & Mode II)."""

from __future__ import annotations

import os
from copy import deepcopy

import pytest

os.environ.setdefault("MPLCONFIGDIR", "/tmp/evrp_matplotlib")

from EVRoutingEnv.baselines.heuristics.alns import ALNSParameters, ALNSPolicy
from EVRoutingEnv.baselines.heuristics.canonical_baselines import (
    GreedyHeuristicPolicy,
    HeuristicParameters,
    MPCParameters,
    RollingHorizonMPCPolicy,
    decode_feasible_actions,
)
from EVRoutingEnv.baselines.heuristics.route_charging import (
    estimate_station_wait_hours,
)
from EVRoutingEnv.baselines.optimization.exact_optimization import (
    ExactPlannerParameters,
    MathematicalProgrammingPolicy,
    solve_nominal_plan,
)
from EVRoutingEnv.evaluation.metrics import extract_operational_metrics
from EVRoutingEnv.models.environment.event_driven_env import EventDrivenTruckEnv
from EVRoutingEnv.utils.utils import load_config
from scripts.evaluation.canonical_harness import split_seeds


def _run_episode(env: EventDrivenTruckEnv, policy, seed: int, max_steps: int = 1000):
    obs, info = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset()
    terminated = truncated = False
    steps = 0
    while not (terminated or truncated) and steps < max_steps:
        feasible = {a.index for a in decode_feasible_actions(env)}
        action = policy(env, obs, info)
        assert action in feasible, f"{policy.name} picked infeasible action {action}"
        assert bool(env.mask_fn()[action])
        obs, _, terminated, truncated, info = env.step(action)
        steps += 1
    metrics = extract_operational_metrics(env)
    diag = policy.diagnostics() if hasattr(policy, "diagnostics") else {}
    return metrics, diag


def test_estimate_station_wait_zero_when_free() -> None:
    cfg = load_config("EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c.yaml")
    env = EventDrivenTruckEnv(cfg, verbose=False, enable_plotting=False)
    try:
        val_seed = split_seeds("validation", 1)[0]
        env.reset(seed=val_seed)
        for node in env.charging_nodes:
            assert estimate_station_wait_hours(env, int(node)) == 0.0
    finally:
        env.close()


def test_heuristic_uses_effective_safety_multiplier() -> None:
    cfg = load_config("EVRoutingEnv/config_files/trc/trc_mode2_1t3s.yaml")
    env = EventDrivenTruckEnv(cfg, verbose=False, enable_plotting=False)
    try:
        heur = GreedyHeuristicPolicy(
            HeuristicParameters(energy_safety_factor=1.15, target_soc=0.8)
        )
        assert heur._effective_safety(env) == pytest.approx(1.20)
        m, _ = _run_episode(env, heur, split_seeds("validation", 1)[0])
        assert m.success
    finally:
        env.close()


def test_heuristic_effective_safety_prevents_loop_regression() -> None:
    """Ensure the previously-looping 1T3S and 10T3S cases complete cleanly."""
    for cfg_path, seeds in (
        ("EVRoutingEnv/config_files/trc/trc_mode2_1t3s.yaml", [2_000_000_041]),
        (
            "EVRoutingEnv/config_files/trc/trc_mode2_10t3s.yaml",
            [2_000_000_028, 2_000_000_041, 2_000_000_055],
        ),
    ):
        env = EventDrivenTruckEnv(
            load_config(cfg_path), verbose=False, enable_plotting=False
        )
        try:
            heur = GreedyHeuristicPolicy(
                HeuristicParameters(energy_safety_factor=1.15, target_soc=0.8)
            )
            for s in seeds:
                m, _ = _run_episode(env, heur, s, max_steps=2500)
                assert m.success, f"heuristic failed on {cfg_path} seed {s}"
        finally:
            env.close()


def test_symmetry_broken_cpsat_matches_enumeration() -> None:
    from scripts.evaluation.validate_exact_objective import (
        _TIME_SCALE,
        enumerate_optimum,
    )

    cfg = deepcopy(load_config("EVRoutingEnv/config_files/config_joint.yaml"))
    cfg["environment"].update(
        {"num_stops": 5, "num_trucks": 3, "allow_variable_num_stops": False}
    )
    cfg["traffic"].update(
        {"enable_traffic": False, "enable_energy_uncertainty": False, "std_dev_factor": 0.0}
    )
    cfg["delivery"]["enable_stochastic_unloading"] = False

    env = EventDrivenTruckEnv(cfg, verbose=False, enable_plotting=False)
    try:
        params = ExactPlannerParameters(
            time_limit_seconds=30.0, workers=2, objective="total_time"
        )
        tol = (2 * 5 + 3) * 0.5 / _TIME_SCALE
        for seed in (1_000_000_000, 1_000_000_001, 1_000_000_002):
            env.reset(seed=seed)
            opt, _ = enumerate_optimum(env, params.average_charging_power_kw, "total_time")
            plan = solve_nominal_plan(env, params)
            assert plan.status == "OPTIMAL"
            assert abs(plan.objective_hours - opt) <= tol
    finally:
        env.close()


@pytest.mark.integration
def test_mode1_fair_baselines_10_seeds() -> None:
    cfg = load_config("EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c.yaml")
    seeds = split_seeds("validation", 10)
    env = EventDrivenTruckEnv(cfg, verbose=False, enable_plotting=False)
    try:
        policies = {
            "cpsat": MathematicalProgrammingPolicy(
                ExactPlannerParameters(
                    objective="total_time",
                    time_limit_seconds=5.0,
                    workers=4,
                    energy_safety_factor=1.15,
                    target_soc=0.8,
                    respect_planned_routes=True,
                    use_route_charging_dp=True,
                )
            ),
            "alns": ALNSPolicy(
                ALNSParameters(
                    objective="total_time",
                    time_limit_seconds=2.0,
                    energy_safety_factor=1.15,
                    target_soc=0.8,
                    respect_planned_routes=True,
                    use_route_charging_dp=True,
                )
            ),
            "mpc": RollingHorizonMPCPolicy(
                MPCParameters(
                    horizon=4,
                    branching=4,
                    energy_safety_factor=1.15,
                    target_soc=0.8,
                    use_route_charging_dp=True,
                    coordinate_fleet=True,
                )
            ),
        }
        results = {}
        for name, policy in policies.items():
            ms, ds = zip(*(_run_episode(env, policy, s) for s in seeds))
            succ = sum(1 for m in ms if m.success)
            mean_op = sum(m.total_operating_time for m in ms) / len(ms)
            mean_veh = sum(m.vehicles_used for m in ms) / len(ms)
            fb_rate = (
                sum(d.get("plan_fallbacks", 0) for d in ds)
                / max(1, sum(d.get("decisions", 0) for d in ds))
            )
            results[name] = (succ, mean_op, mean_veh, fb_rate)

        assert results["cpsat"][0] >= 9
        assert results["cpsat"][3] < 0.05
        assert results["cpsat"][1] < 115.0
        assert results["alns"][0] >= 9
        assert results["alns"][3] < 0.05
        assert results["alns"][1] < 115.0
        assert results["mpc"][0] >= 9
        assert results["mpc"][1] < 140.0
    finally:
        env.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    "config_path",
    [
        "EVRoutingEnv/config_files/trc/trc_mode2_1t3s.yaml",
        "EVRoutingEnv/config_files/trc/trc_mode2_10t3s.yaml",
    ],
)
def test_mode2_fair_baselines_10_seeds(config_path: str) -> None:
    cfg = load_config(config_path)
    seeds = split_seeds("validation", 10)
    env = EventDrivenTruckEnv(cfg, verbose=False, enable_plotting=False)
    try:
        heur = GreedyHeuristicPolicy(
            HeuristicParameters(energy_safety_factor=1.15, target_soc=0.8)
        )
        h_ms = [_run_episode(env, heur, s)[0] for s in seeds]
        h_op = sum(m.total_operating_time for m in h_ms) / len(h_ms)

        for name, policy in (
            (
                "cpsat",
                MathematicalProgrammingPolicy(
                    ExactPlannerParameters(
                        objective="total_time",
                        time_limit_seconds=2.0,
                        workers=1,
                        energy_safety_factor=1.15,
                        target_soc=0.8,
                        respect_planned_routes=True,
                        use_route_charging_dp=True,
                    )
                ),
            ),
            (
                "alns",
                ALNSPolicy(
                    ALNSParameters(
                        objective="total_time",
                        time_limit_seconds=2.0,
                        energy_safety_factor=1.15,
                        target_soc=0.8,
                        respect_planned_routes=True,
                        use_route_charging_dp=True,
                    )
                ),
            ),
            (
                "mpc",
                RollingHorizonMPCPolicy(
                    MPCParameters(
                        horizon=4,
                        branching=4,
                        energy_safety_factor=1.15,
                        target_soc=0.8,
                        use_route_charging_dp=True,
                        coordinate_fleet=True,
                    )
                ),
            ),
        ):
            ms = [_run_episode(env, policy, s)[0] for s in seeds]
            succ = sum(1 for m in ms if m.success)
            mean_op = sum(m.total_operating_time for m in ms) / len(ms)
            mean_soc = sum(m.mean_terminal_soc for m in ms) / len(ms)
            assert succ == len(seeds), f"{name} failed on {config_path}: {succ}/10"
            assert mean_op <= h_op + 0.5, f"{name} ({mean_op:.2f}) worse than heur ({h_op:.2f})"
            assert mean_soc < 0.35, f"{name} overcharged: soc={mean_soc:.3f}"
    finally:
        env.close()
