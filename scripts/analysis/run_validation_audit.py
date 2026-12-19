"""Run a disjoint validation-split audit of all fair baselines (Mode I & Mode II)."""

from __future__ import annotations

import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from EVRoutingEnv.baselines.heuristics.alns import ALNSParameters, ALNSPolicy
from EVRoutingEnv.baselines.heuristics.canonical_baselines import (
    GreedyHeuristicPolicy,
    HeuristicParameters,
    MPCParameters,
    RollingHorizonMPCPolicy,
)
from EVRoutingEnv.baselines.optimization.exact_optimization import (
    ExactPlannerParameters,
    MathematicalProgrammingPolicy,
)
from EVRoutingEnv.evaluation.metrics import extract_operational_metrics
from EVRoutingEnv.models.environment.event_driven_env import EventDrivenTruckEnv
from EVRoutingEnv.utils.utils import load_config
from scripts.evaluation.canonical_harness import split_seeds


def _build_policy(name: str):
    if name == "cpsat":
        return MathematicalProgrammingPolicy(
            ExactPlannerParameters(
                objective="total_time",
                time_limit_seconds=60.0,
                workers=4,
                energy_safety_factor=1.15,
                target_soc=0.8,
                respect_planned_routes=True,
                use_route_charging_dp=True,
            )
        )
    if name == "alns":
        return ALNSPolicy(
            ALNSParameters(
                objective="total_time",
                iterations=50000,
                time_limit_seconds=60.0,
                energy_safety_factor=1.15,
                target_soc=0.8,
                respect_planned_routes=True,
                use_route_charging_dp=True,
            )
        )
    if name == "mpc":
        return RollingHorizonMPCPolicy(
            MPCParameters(
                horizon=4,
                branching=4,
                energy_safety_factor=1.15,
                target_soc=0.8,
                use_route_charging_dp=True,
                coordinate_fleet=True,
            )
        )
    if name == "heuristic":
        return GreedyHeuristicPolicy(
            HeuristicParameters(energy_safety_factor=1.15, target_soc=0.8)
        )
    raise ValueError(name)


def _eval_job(job: tuple[str, str, str, list[int], int]) -> tuple[str, str, dict]:
    suite, cfg_path, method, seeds, max_steps = job
    cfg = load_config(cfg_path)
    env = EventDrivenTruckEnv(cfg, verbose=False, enable_plotting=False)
    policy = _build_policy(method)
    rows = []
    t0 = time.perf_counter()
    try:
        for seed in seeds:
            obs, info = env.reset(seed=int(seed))
            if hasattr(policy, "reset"):
                policy.reset()
            terminated = truncated = False
            steps = 0
            while not (terminated or truncated) and steps < max_steps:
                action = policy(env, obs, info)
                obs, _, terminated, truncated, info = env.step(action)
                steps += 1
            m = extract_operational_metrics(env)
            d = policy.diagnostics() if hasattr(policy, "diagnostics") else {}
            rows.append(
                {
                    "seed": int(seed),
                    "success": bool(m.success),
                    "completed_fraction": float(m.completed_fraction),
                    "total_operating_time": float(m.total_operating_time),
                    "total_travel_time": float(m.total_travel_time),
                    "total_charging_time": float(m.total_charging_time),
                    "total_queue_time": float(m.total_queue_time),
                    "total_service_time": float(m.total_service_time),
                    "fleet_makespan": float(m.fleet_makespan) if m.fleet_makespan is not None else None,
                    "mean_terminal_soc": float(m.mean_terminal_soc),
                    "vehicles_used": int(m.vehicles_used),
                    "plan_fallbacks": int(d.get("plan_fallbacks", 0)),
                    "decisions": int(d.get("decisions", 0)),
                    "proven_optimal": bool(d.get("proven_optimal", False)),
                    "relative_gap": d.get("relative_gap"),
                }
            )
    finally:
        env.close()

    wall = time.perf_counter() - t0
    gaps = [r["relative_gap"] for r in rows if r["relative_gap"] is not None]
    total_dec = sum(r["decisions"] for r in rows)
    total_fb = sum(r["plan_fallbacks"] for r in rows)
    summary = {
        "episodes": len(rows),
        "success_count": sum(r["success"] for r in rows),
        "success_rate": sum(r["success"] for r in rows) / len(rows),
        "completed_fraction": statistics.mean(r["completed_fraction"] for r in rows),
        "total_operating_time": statistics.mean(r["total_operating_time"] for r in rows),
        "total_travel_time": statistics.mean(r["total_travel_time"] for r in rows),
        "total_charging_time": statistics.mean(r["total_charging_time"] for r in rows),
        "total_queue_time": statistics.mean(r["total_queue_time"] for r in rows),
        "total_service_time": statistics.mean(r["total_service_time"] for r in rows),
        "fleet_makespan": statistics.mean(
            r["fleet_makespan"] for r in rows if r["fleet_makespan"] is not None
        ),
        "mean_terminal_soc": statistics.mean(r["mean_terminal_soc"] for r in rows),
        "vehicles_used": statistics.mean(r["vehicles_used"] for r in rows),
        "fallback_pct": 100.0 * total_fb / max(1, total_dec),
        "proven_optimal_count": sum(r["proven_optimal"] for r in rows),
        "mean_relative_gap": statistics.mean(gaps) if gaps else None,
        "wall_seconds": wall,
    }
    print(
        f"[{suite} / {method}] succ={summary['success_count']}/{summary['episodes']} "
        f"op={summary['total_operating_time']:.2f}h q={summary['total_queue_time']:.2f}h "
        f"fb={summary['fallback_pct']:.1f}% ({wall:.1f}s)",
        flush=True,
    )
    return suite, method, summary


def main() -> None:
    val_seeds = split_seeds("validation", 30)
    jobs = [
        ("mode1_6t18c", "EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c.yaml", m, val_seeds, 1000)
        for m in ("cpsat", "alns", "mpc", "heuristic")
    ] + [
        ("mode2_10t3s", "EVRoutingEnv/config_files/trc/trc_mode2_10t3s.yaml", m, val_seeds, 2500)
        for m in ("cpsat", "alns", "mpc", "heuristic")
    ] + [
        ("mode2_50t3s", "EVRoutingEnv/config_files/trc/trc_mode2_50t3s.yaml", m, val_seeds, 2500)
        for m in ("cpsat", "alns", "mpc", "heuristic")
    ]
    results: dict[str, dict[str, dict]] = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for suite, method, summary in pool.map(_eval_job, jobs):
            results.setdefault(suite, {})[method] = summary

    out_path = Path("results/trc/validation_audit_summary.json")
    out_path.write_text(
        json.dumps({"split": "validation", "seeds": val_seeds, "results": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
