"""Evaluate zero-shot Mode II transfer of a trained GraphPPO policy across (trucks, stops) cells."""

from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from algo.canonical_policy import CanonicalActorCritic
from EVRoutingEnv.baselines.heuristics.canonical_baselines import (
    GreedyHeuristicPolicy,
    HeuristicParameters,
)
from EVRoutingEnv.evaluation.metrics import extract_operational_metrics
from EVRoutingEnv.models.environment.event_driven_env import EventDrivenTruckEnv
from EVRoutingEnv.state.action_mask import policy_action_mask
from EVRoutingEnv.utils.utils import load_config
from scripts.evaluation.canonical_harness import split_seeds


def _evaluate_cell(task: tuple[int, int, str, str, int]) -> dict:
    trucks, stops_per_truck, ckpt_dir, base_cfg_path, scenarios = task
    cfg = copy.deepcopy(load_config(base_cfg_path))
    cfg["environment"]["num_trucks"] = trucks
    cfg["environment"]["num_stops"] = trucks * stops_per_truck

    policy = CanonicalActorCritic.load(Path(ckpt_dir), prefix="best")
    policy.eval()
    heuristic = GreedyHeuristicPolicy(
        HeuristicParameters(energy_safety_factor=1.15, target_soc=0.8)
    )
    env = EventDrivenTruckEnv(cfg, verbose=False, enable_plotting=False)
    seeds = split_seeds("test", scenarios)

    results: dict[str, dict] = {}
    try:
        for method_name, mode in (("graphppo", "rl"), ("heuristic", "heur")):
            succ, comp, op, q, chg, trv = [], [], [], [], [], []
            for seed in seeds:
                obs, info = env.reset(seed=seed)
                done = False
                steps = 0
                while not done and steps < 2500:
                    if mode == "rl":
                        batch = torch.as_tensor(np.expand_dims(obs, 0), dtype=torch.float32)
                        mask = torch.as_tensor(
                            np.expand_dims(policy_action_mask(env), 0), dtype=torch.bool
                        )
                        act, _, _ = policy.act(
                            batch, mask, deterministic=True, shape=env.canonical_shape
                        )
                        action = int(act[0].item())
                    else:
                        action = heuristic(env, obs, info)
                    obs, _, term, trunc, info = env.step(action)
                    done = bool(term or trunc)
                    steps += 1
                met = extract_operational_metrics(env)
                succ.append(float(bool(info.get("successful"))))
                comp.append(float(met.completed_fraction))
                op.append(float(met.total_operating_time))
                q.append(float(met.total_queue_time))
                chg.append(float(met.total_charging_time))
                trv.append(float(met.total_travel_time))

            results[method_name] = {
                "success_rate": float(np.mean(succ)),
                "completed_fraction": float(np.mean(comp)),
                "total_operating_time": float(np.mean(op)),
                "total_queue_time": float(np.mean(q)),
                "total_charging_time": float(np.mean(chg)),
                "total_travel_time": float(np.mean(trv)),
            }
    finally:
        env.close()

    g_op = results["graphppo"]["total_operating_time"]
    h_op = results["heuristic"]["total_operating_time"]
    return {
        "trucks": trucks,
        "stops_per_truck": stops_per_truck,
        "total_customers": trucks * stops_per_truck,
        "scenarios": scenarios,
        "operating_ratio_vs_heuristic": float(g_op / h_op) if h_op > 0 else float("nan"),
        **results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="results/trc/mode2_train/m2_10t3s_graphppo_s0")
    parser.add_argument("--config", default="EVRoutingEnv/config_files/trc/trc_mode2_10t3s.yaml")
    parser.add_argument("--scenarios", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", default="results/trc/mode2_size_grid.json")
    args = parser.parse_args()

    cells = [
        (nt, sp, args.checkpoint, args.config, args.scenarios)
        for nt in (1, 5, 10, 20, 30, 40, 50)
        for sp in (2, 3, 4)
        if nt * sp <= 150
    ]

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(_evaluate_cell, cells))
    else:
        records = [_evaluate_cell(cell) for cell in cells]

    payload = {
        "checkpoint": args.checkpoint,
        "scenarios_per_cell": args.scenarios,
        "cells": records,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"wrote {len(records)} grid cells -> {out}")


if __name__ == "__main__":
    main()
