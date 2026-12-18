"""Fast 30-seed validation diagnostic for v2 pilot checkpoints."""

from __future__ import annotations

import argparse
import copy
import time
from collections import Counter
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


def _eval_one(task: tuple[str, str, str | None, dict[str, int], int, int]) -> dict:
    label, cfg_path, ckpt_dir, env_overrides, n_seeds, max_steps = task
    torch.set_num_threads(1)
    cfg = copy.deepcopy(load_config(cfg_path))
    cfg["environment"].update(env_overrides)

    env = EventDrivenTruckEnv(cfg, verbose=False, enable_plotting=False)
    policy = CanonicalActorCritic.load(Path(ckpt_dir), prefix="best") if ckpt_dir else None
    if policy is not None:
        policy.eval()
    heur = (
        GreedyHeuristicPolicy(HeuristicParameters(energy_safety_factor=1.15, target_soc=0.8))
        if policy is None
        else None
    )

    seeds = split_seeds("validation", n_seeds)
    succ, comp, op, travel, chg, queue, mksp, lat = [], [], [], [], [], [], [], []
    reasons: Counter[str] = Counter()

    try:
        for seed in seeds:
            obs, info = env.reset(seed=seed)
            done = False
            steps = 0
            while not done and steps < max_steps:
                t0 = time.perf_counter()
                if policy is not None:
                    batch = torch.as_tensor(np.expand_dims(obs, 0), dtype=torch.float32)
                    mask = torch.as_tensor(np.expand_dims(policy_action_mask(env), 0), dtype=torch.bool)
                    act, _, _ = policy.act(batch, mask, deterministic=True, shape=env.canonical_shape)
                    action = int(act[0].item())
                else:
                    action = heur(env, obs, info)
                lat.append((time.perf_counter() - t0) * 1000.0)
                obs, _, term, trunc, info = env.step(action)
                done = bool(term or trunc)
                steps += 1
            met = extract_operational_metrics(env)
            ok = bool(info.get("successful"))
            succ.append(float(ok))
            comp.append(float(met.completed_fraction))
            op.append(float(met.total_operating_time))
            travel.append(float(met.total_travel_time))
            chg.append(float(met.total_charging_time))
            queue.append(float(met.total_queue_time))
            if ok and met.fleet_makespan is not None:
                mksp.append(float(met.fleet_makespan))
            if not ok:
                r = info.get("termination_reason") or ("max_steps" if steps >= max_steps else "unknown")
                reasons[str(r)] += 1
    finally:
        env.close()

    return {
        "label": label,
        "succ_pct": 100.0 * float(np.mean(succ)),
        "comp_pct": 100.0 * float(np.mean(comp)),
        "op_h": float(np.mean(op)),
        "travel_h": float(np.mean(travel)),
        "charge_h": float(np.mean(chg)),
        "queue_h": float(np.mean(queue)),
        "makespan_h": float(np.mean(mksp)) if mksp else float("nan"),
        "ms_dec": float(np.mean(lat)) if lat else 0.0,
        "fails": dict(reasons),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-dir", default="results/trc/pilot_v2")
    parser.add_argument("--scenarios", type=int, default=30)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    m1_ckpt = str(Path(args.pilot_dir) / "pilot_m1_s0")
    m2_ckpt = str(Path(args.pilot_dir) / "pilot_m2_10t3s_s0")
    n = args.scenarios

    tasks = [
        ("M1_6T18C_v2", "EVRoutingEnv/config_files/trc/trc_mode1_joint_6t18c.yaml", m1_ckpt, {}, n, 1000),
        ("OOD_TX_v2", "EVRoutingEnv/config_files/trc/trc_ood_texas.yaml", m1_ckpt, {}, n, 1000),
        ("OOD_PNW_v2", "EVRoutingEnv/config_files/trc/trc_ood_pnw.yaml", m1_ckpt, {}, n, 1000),
        ("M2_1T2S_ZS_v2", "EVRoutingEnv/config_files/trc/trc_mode2_10t3s.yaml", m2_ckpt, {"num_trucks": 1, "num_stops": 2}, n, 2500),
        ("M2_1T3S_ZS_v2", "EVRoutingEnv/config_files/trc/trc_mode2_1t3s.yaml", m2_ckpt, {}, n, 2500),
        ("M2_10T3S_v2", "EVRoutingEnv/config_files/trc/trc_mode2_10t3s.yaml", m2_ckpt, {}, n, 2500),
        ("M2_30T3S_ZS_v2", "EVRoutingEnv/config_files/trc/trc_mode2_30t3s.yaml", m2_ckpt, {}, n, 2500),
        ("M2_50T3S_ZS_v2", "EVRoutingEnv/config_files/trc/trc_mode2_50t3s.yaml", m2_ckpt, {}, n, 2500),
        ("M2_30T3S_Heur", "EVRoutingEnv/config_files/trc/trc_mode2_30t3s.yaml", None, {}, n, 2500),
        ("M2_50T3S_Heur", "EVRoutingEnv/config_files/trc/trc_mode2_50t3s.yaml", None, {}, n, 2500),
    ]

    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        results = list(pool.map(_eval_one, tasks))

    print("\n=== V2 PILOT 30-SEED VALIDATION SUMMARY ===", flush=True)
    for r in results:
        print(
            f"{r['label']:16s} | succ={r['succ_pct']:5.1f}% | comp={r['comp_pct']:5.1f}% | "
            f"op={r['op_h']:7.2f}h (trv={r['travel_h']:6.2f}, chg={r['charge_h']:5.2f}, q={r['queue_h']:5.2f}) | "
            f"mksp={r['makespan_h']:5.2f}h | {r['ms_dec']:5.2f}ms/dec | fails={r['fails']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
