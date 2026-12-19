"""Aggregate all TR-C Phase 2 experimental campaigns into verified summary JSON & tables."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from EVRoutingEnv.evaluation.statistics import (
    paired_bootstrap_difference,
    wilson_interval,
)


MODE1_BASELINES = ("cpsat", "alns", "mpc", "heuristic")
MODE1_FAMILIES: dict[str, tuple[str, ...]] = {
    "graphppo_full": ("graphppo_full_s0", "graphppo_full_s1", "graphppo_full_s2"),
    "unmasked_ppo": ("unmasked_ppo_s0", "unmasked_ppo_s1", "unmasked_ppo_s2"),
    "maskppo_flat": ("maskppo_flat_s0", "maskppo_flat_s1", "maskppo_flat_s2"),
    "attention_rl": ("attention_rl_s0", "attention_rl_s1", "attention_rl_s2"),
    "ablate_no_links": ("ablate_no_links_s0", "ablate_no_links_s1", "ablate_no_links_s2"),
    "ablate_indep_head": (
        "ablate_indep_head_s0",
        "ablate_indep_head_s1",
        "ablate_indep_head_s2",
    ),
    "ablate_no_queue": ("ablate_no_queue_s0", "ablate_no_queue_s1", "ablate_no_queue_s2"),
    "ablate_step_disc": (
        "ablate_step_disc_s0",
        "ablate_step_disc_s1",
        "ablate_step_disc_s2",
    ),
}
MODE1_SENSITIVITIES = {
    "sens_soc5": ("mode1_sens_soc5_test", ("sens_soc5_s0",)),
    "sens_duration": ("mode1_sens_duration_test", ("sens_duration_s0",)),
}
OOD_GROUPS: dict[str, tuple[str, ...]] = {
    "cpsat": ("cpsat",),
    "alns": ("alns",),
    "heuristic": ("heuristic",),
    "attention_rl": ("attention_rl_s0", "attention_rl_s1", "attention_rl_s2"),
    "graphppo_full": ("graphppo_full_s0", "graphppo_full_s1", "graphppo_full_s2"),
}
MODE2_EXPECTED_FAMILIES: dict[str, dict[str, tuple[str, ...]]] = {
    "1t3s": {
        "cpsat": ("cpsat",),
        "alns": ("alns",),
        "mpc": ("mpc",),
        "heuristic": ("heuristic",),
        "graphppo_native": (
            "m2_1t3s_graphppo_s0",
            "m2_1t3s_graphppo_s1",
            "m2_1t3s_graphppo_s2",
        ),
        "graphppo_10t3s_zs": (
            "m2_10t3s_graphppo_s0",
            "m2_10t3s_graphppo_s1",
            "m2_10t3s_graphppo_s2",
        ),
        "attention_10t3s_zs": (
            "m2_10t3s_attention_s0",
            "m2_10t3s_attention_s1",
            "m2_10t3s_attention_s2",
        ),
    },
    "10t3s": {
        "cpsat": ("cpsat",),
        "alns": ("alns",),
        "mpc": ("mpc",),
        "heuristic": ("heuristic",),
        "graphppo_native": (
            "m2_10t3s_graphppo_s0",
            "m2_10t3s_graphppo_s1",
            "m2_10t3s_graphppo_s2",
        ),
        "attention_native": (
            "m2_10t3s_attention_s0",
            "m2_10t3s_attention_s1",
            "m2_10t3s_attention_s2",
        ),
    },
    "30t3s": {
        "cpsat": ("cpsat",),
        "alns": ("alns",),
        "mpc": ("mpc",),
        "heuristic": ("heuristic",),
        "graphppo_scratch": (
            "m2_30t3s_graphppo_s0",
            "m2_30t3s_graphppo_s1",
            "m2_30t3s_graphppo_s2",
        ),
        "graphppo_ft": ("m2_30t3s_ft_s0", "m2_30t3s_ft_s1", "m2_30t3s_ft_s2"),
        "graphppo_10t3s_zs": (
            "m2_10t3s_graphppo_s0",
            "m2_10t3s_graphppo_s1",
            "m2_10t3s_graphppo_s2",
        ),
        "attention_10t3s_zs": (
            "m2_10t3s_attention_s0",
            "m2_10t3s_attention_s1",
            "m2_10t3s_attention_s2",
        ),
    },
    "50t3s": {
        "cpsat": ("cpsat",),
        "alns": ("alns",),
        "mpc": ("mpc",),
        "heuristic": ("heuristic",),
        "graphppo_scratch": (
            "m2_50t3s_graphppo_s0",
            "m2_50t3s_graphppo_s1",
            "m2_50t3s_graphppo_s2",
        ),
        "graphppo_ft": ("m2_50t3s_ft_s0", "m2_50t3s_ft_s1", "m2_50t3s_ft_s2"),
        "graphppo_10t3s_zs": (
            "m2_10t3s_graphppo_s0",
            "m2_10t3s_graphppo_s1",
            "m2_10t3s_graphppo_s2",
        ),
        "attention_10t3s_zs": (
            "m2_10t3s_attention_s0",
            "m2_10t3s_attention_s1",
            "m2_10t3s_attention_s2",
        ),
    },
}


def load_run(method_dir: Path) -> dict[str, Any] | None:
    """Load summary.json and episode_rows.jsonl for one completed method directory."""
    summary_path = method_dir / "summary.json"
    rows_path = method_dir / "episode_rows.jsonl"
    if not summary_path.is_file() or not rows_path.is_file():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in rows_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {"name": method_dir.name, "summary": summary, "rows": rows}


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.mean(values)), float(statistics.stdev(values))


def aggregate_family(
    runs: list[dict[str, Any]], expected_count: int
) -> dict[str, Any] | None:
    """Aggregate one or more random seeds belonging to the same method family."""
    if not runs:
        return None
    per_seed = []
    pooled_rows = []
    failure_causes: Counter[str] = Counter()
    for run in runs:
        s = run["summary"]
        agg = s["aggregate"]
        m = agg["metrics"]
        inf = s.get("inference", {})
        ms_dec = (
            float(inf["mean_seconds_per_call"]) * 1000.0
            if inf.get("mean_seconds_per_call") is not None
            else None
        )
        per_seed.append(
            {
                "name": run["name"],
                "episodes": int(agg["episode_count"]),
                "success_rate": float(agg["success_rate"]),
                "completed_fraction": float(m["completed_fraction"]["mean"]),
                "total_operating_time": float(m["total_operating_time"]["mean"]),
                "total_travel_time": float(m["total_travel_time"]["mean"]),
                "total_charging_time": float(m["total_charging_time"]["mean"]),
                "total_queue_time": float(m["total_queue_time"]["mean"]),
                "total_service_time": float(m["total_service_time"]["mean"]),
                "fleet_makespan": (
                    float(m["fleet_makespan"]["mean"])
                    if m["fleet_makespan"]["mean"] is not None
                    else None
                ),
                "charging_sessions": float(m["charging_sessions"]["mean"]),
                "mean_terminal_soc": float(m["mean_terminal_soc"]["mean"]),
                "ms_per_decision": ms_dec,
            }
        )
        pooled_rows.extend(run["rows"])
        failure_causes.update(agg.get("failure_causes", {}))

    total_eps = len(pooled_rows)
    total_succ = sum(bool(r.get("success")) for r in pooled_rows)
    wilson_lo, wilson_hi = wilson_interval(total_succ, total_eps)

    # Mean across available seeds for per-seed fairness (especially makespan & ms/dec)
    metric_keys = (
        "success_rate",
        "completed_fraction",
        "total_operating_time",
        "total_travel_time",
        "total_charging_time",
        "total_queue_time",
        "total_service_time",
        "fleet_makespan",
        "charging_sessions",
        "mean_terminal_soc",
        "ms_per_decision",
    )
    seed_stats: dict[str, dict[str, float | None]] = {}
    for key in metric_keys:
        vals = [float(item[key]) for item in per_seed if item[key] is not None]
        mean_v, std_v = _mean_std(vals)
        seed_stats[key] = {"mean": mean_v, "std": std_v}

    return {
        "available_seeds": len(runs),
        "expected_seeds": expected_count,
        "seed_names": [r["name"] for r in runs],
        "pooled_episodes": total_eps,
        "pooled_successes": total_succ,
        "pooled_success_rate": total_succ / total_eps,
        "pooled_wilson_95": {"low": wilson_lo, "high": wilson_hi},
        "failure_causes": dict(sorted(failure_causes.items())),
        "seed_stats": seed_stats,
        "per_seed": per_seed,
    }


def _index_family_rows_by_seed(
    runs: list[dict[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        for row in run["rows"]:
            by_seed[int(row["scenario_seed"])].append(row)
    return by_seed


def compute_paired_comparison(
    candidate_runs: list[dict[str, Any]],
    baseline_runs: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Compare candidate - baseline paired by scenario_seed without pseudo-replication."""
    if not candidate_runs or not baseline_runs:
        return None
    cand_map = _index_family_rows_by_seed(candidate_runs)
    base_map = _index_family_rows_by_seed(baseline_runs)
    common_seeds = sorted(set(cand_map) & set(base_map))
    if not common_seeds:
        return None

    joint_metrics = (
        "total_operating_time",
        "total_queue_time",
        "total_charging_time",
        "total_travel_time",
        "fleet_makespan",
    )
    joint_cand: dict[str, list[float]] = {m: [] for m in joint_metrics}
    joint_base: dict[str, list[float]] = {m: [] for m in joint_metrics}
    all_cand_op, all_base_op = [], []

    for seed in common_seeds:
        c_rows = cand_map[seed]
        b_rows = base_map[seed]
        all_cand_op.append(float(np.mean([r["total_operating_time"] for r in c_rows])))
        all_base_op.append(float(np.mean([r["total_operating_time"] for r in b_rows])))

        c_succ = [r for r in c_rows if bool(r.get("success"))]
        b_succ = [r for r in b_rows if bool(r.get("success"))]
        if c_succ and b_succ:
            for m in joint_metrics:
                c_vals = [float(r[m]) for r in c_succ if r.get(m) is not None]
                b_vals = [float(r[m]) for r in b_succ if r.get(m) is not None]
                if c_vals and b_vals:
                    joint_cand[m].append(float(np.mean(c_vals)))
                    joint_base[m].append(float(np.mean(b_vals)))

    out: dict[str, Any] = {
        "common_scenarios": len(common_seeds),
        "jointly_solved_scenarios": len(joint_cand["total_operating_time"]),
    }

    # All-scenarios operating-time comparison
    diff_all = np.asarray(all_cand_op) - np.asarray(all_base_op)
    try:
        p_all = float(wilcoxon(diff_all).pvalue) if np.any(diff_all != 0.0) else 1.0
    except ValueError:
        p_all = None
    out["all_scenarios_total_operating_time"] = {
        **paired_bootstrap_difference(all_base_op, all_cand_op, lower_is_better=True),
        "wilcoxon_p": p_all,
    }

    joint_out = {}
    for m in joint_metrics:
        if not joint_cand[m]:
            continue
        diffs = np.asarray(joint_cand[m]) - np.asarray(joint_base[m])
        try:
            pval = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0.0) else 1.0
        except ValueError:
            pval = None
        joint_out[m] = {
            **paired_bootstrap_difference(joint_base[m], joint_cand[m], lower_is_better=True),
            "wilcoxon_p": pval,
        }
    out["jointly_solved"] = joint_out
    return out


def compute_mode2_win_rates(
    runs_by_family: dict[str, list[dict[str, Any]]],
    graphppo_key: str,
) -> dict[str, Any]:
    """Compute episode-wise best-operating-time win rates across competitor families."""
    competitors = {
        "CP-SAT": runs_by_family.get("cpsat", []),
        "ALNS": runs_by_family.get("alns", []),
        "MPC": runs_by_family.get("mpc", []),
        "Heuristic": runs_by_family.get("heuristic", []),
        "Attention-RL": runs_by_family.get(
            "attention_native", runs_by_family.get("attention_10t3s_zs", [])
        ),
        "GraphPPO": runs_by_family.get(graphppo_key, []),
    }
    active = {k: v for k, v in competitors.items() if v}
    if len(active) < 2:
        return {}

    # Align by seed index (each RL family has up to 3 seeds; compare seed i vs seed i + deterministic baselines)
    max_seeds = max(len(v) for v in active.values())
    wins = dict.fromkeys(active, 0.0)
    total_matchups = 0

    by_method_seed: dict[str, list[dict[int, dict[str, Any]]]] = {}
    for name, run_list in active.items():
        by_method_seed[name] = [
            {int(r["scenario_seed"]): r for r in run["rows"]} for run in run_list
        ]

    for s_idx in range(max_seeds):
        seed_maps = {
            name: m_list[s_idx % len(m_list)] for name, m_list in by_method_seed.items()
        }
        common = sorted(set.intersection(*(set(m.keys()) for m in seed_maps.values())))
        for sc_seed in common:
            rows = {name: m[sc_seed] for name, m in seed_maps.items()}
            succ = {name: r for name, r in rows.items() if bool(r.get("success"))}
            total_matchups += 1
            if not succ:
                # Fallback to highest completed fraction, then lowest operating time
                best_score = max(
                    (float(r["completed_fraction"]), -float(r["total_operating_time"]))
                    for r in rows.values()
                )
                winners = [
                    name
                    for name, r in rows.items()
                    if (float(r["completed_fraction"]), -float(r["total_operating_time"]))
                    == best_score
                ]
            else:
                best_op = min(float(r["total_operating_time"]) for r in succ.values())
                winners = [
                    name
                    for name, r in succ.items()
                    if math.isclose(float(r["total_operating_time"]), best_op, rel_tol=1e-9, abs_tol=1e-9)
                ]
            for w in winners:
                wins[w] += 1.0 / len(winners)

    return {
        "total_matchups": total_matchups,
        "win_counts": wins,
        "win_rates_pct": {
            k: (100.0 * v / total_matchups if total_matchups else 0.0)
            for k, v in wins.items()
        },
    }


def _fmt_pct_ci(fam: dict[str, Any] | None) -> str:
    if not fam:
        return "PENDING"
    p = fam["pooled_success_rate"] * 100.0
    lo = fam["pooled_wilson_95"]["low"] * 100.0
    hi = fam["pooled_wilson_95"]["high"] * 100.0
    tag = (
        f" ({fam['available_seeds']}/{fam['expected_seeds']} seeds)"
        if fam["available_seeds"] < fam["expected_seeds"]
        else ""
    )
    return f"{p:.1f} [{lo:.1f}, {hi:.1f}]{tag}"


def _fmt_m(fam: dict[str, Any] | None, key: str, scale: float = 1.0, digits: int = 2) -> str:
    if not fam or fam["seed_stats"][key]["mean"] is None:
        return "--"
    val = fam["seed_stats"][key]["mean"] * scale
    return f"{val:.{digits}f}"


def _p_str(p: float | None) -> str:
    if p is None:
        return "--"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results/trc")
    parser.add_argument("--allow-incomplete", action="store_true", default=False)
    args = parser.parse_args()

    root = Path(args.results_dir)
    missing_items: list[str] = []

    def gather(base: Path, names: tuple[str, ...], label: str) -> list[dict[str, Any]]:
        runs = []
        for n in names:
            run = load_run(base / n)
            if run is None:
                missing_items.append(f"{label}/{n}")
            else:
                runs.append(run)
        return runs

    # 1. Mode I
    mode1_runs: dict[str, list[dict[str, Any]]] = {}
    mode1_summary: dict[str, Any] = {}
    for b in MODE1_BASELINES:
        runs = gather(root / "mode1_baselines_test/test", (b,), "mode1_baselines_test")
        mode1_runs[b] = runs
        mode1_summary[b] = aggregate_family(runs, 1)
    for fam_name, seeds in MODE1_FAMILIES.items():
        runs = gather(root / "mode1_learned_test/test", seeds, "mode1_learned_test")
        mode1_runs[fam_name] = runs
        mode1_summary[fam_name] = aggregate_family(runs, len(seeds))
    for fam_name, (subdir, seeds) in MODE1_SENSITIVITIES.items():
        runs = gather(root / subdir / "test", seeds, subdir)
        mode1_runs[fam_name] = runs
        mode1_summary[fam_name] = aggregate_family(runs, len(seeds))

    mode1_paired = {}
    if mode1_runs.get("graphppo_full"):
        for comp in (
            "cpsat",
            "alns",
            "mpc",
            "heuristic",
            "unmasked_ppo",
            "maskppo_flat",
            "attention_rl",
            "ablate_no_links",
            "ablate_indep_head",
            "ablate_no_queue",
            "ablate_step_disc",
            "sens_soc5",
            "sens_duration",
        ):
            if mode1_runs.get(comp):
                mode1_paired[comp] = compute_paired_comparison(
                    mode1_runs["graphppo_full"], mode1_runs[comp]
                )

    # 2. Mode II
    mode2_summary: dict[str, Any] = {}
    mode2_win_rates: dict[str, Any] = {}
    for scale, fam_dict in MODE2_EXPECTED_FAMILIES.items():
        scale_dir = root / f"mode2_eval_{scale}/test"
        mode2_summary[scale] = {}
        scale_runs: dict[str, list[dict[str, Any]]] = {}
        for fam_name, seeds in fam_dict.items():
            runs = gather(scale_dir, seeds, f"mode2_eval_{scale}")
            scale_runs[fam_name] = runs
            mode2_summary[scale][fam_name] = aggregate_family(runs, len(seeds))
        best_key = (
            "graphppo_native" if scale in ("1t3s", "10t3s") else "graphppo_ft"
        )
        mode2_win_rates[scale] = compute_mode2_win_rates(scale_runs, best_key)

    # Size grid
    grid_path = root / "mode2_size_grid.json"
    grid_data = json.loads(grid_path.read_text()) if grid_path.is_file() else None
    if grid_data is None:
        missing_items.append("mode2_size_grid.json")

    # 3. OOD
    ood_summary: dict[str, Any] = {}
    ood_paired: dict[str, Any] = {}
    for region in ("texas", "pnw"):
        reg_dir = root / f"ood_{region}_test/test"
        ood_summary[region] = {}
        reg_runs: dict[str, list[dict[str, Any]]] = {}
        for fam_name, seeds in OOD_GROUPS.items():
            runs = gather(reg_dir, seeds, f"ood_{region}_test")
            reg_runs[fam_name] = runs
            ood_summary[region][fam_name] = aggregate_family(runs, len(seeds))
        ood_paired[region] = {}
        if reg_runs.get("graphppo_full"):
            for comp in ("cpsat", "alns", "heuristic", "attention_rl"):
                if reg_runs.get(comp):
                    ood_paired[region][comp] = compute_paired_comparison(
                        reg_runs["graphppo_full"], reg_runs[comp]
                    )

    if missing_items and not args.allow_incomplete:
        raise RuntimeError(
            f"Missing {len(missing_items)} required results without --allow-incomplete:\n"
            + "\n".join(f"  - {m}" for m in missing_items)
        )

    payload = {
        "complete": len(missing_items) == 0,
        "missing_items": missing_items,
        "mode1": {"methods": mode1_summary, "paired_vs_graphppo_full": mode1_paired},
        "mode2": {
            "scales": mode2_summary,
            "win_rates": mode2_win_rates,
            "size_grid": grid_data,
        },
        "ood": {"regions": ood_summary, "paired_vs_graphppo_full": ood_paired},
    }

    summary_out = root / "trc_final_summary.json"
    summary_out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    # Render readable Markdown report matching paper tables
    lines: list[str] = [
        "# TR-C Benchmark Final Summary",
        f"Status: **{'COMPLETE' if not missing_items else f'PARTIAL ({len(missing_items)} pending)'}**",
        "",
        "## Table: Mode I (`6T18C`, 500 Test Seeds)",
        "| Method | Success % (95% CI) | Comp % | Total Op (h) | Travel / Charge / Queue / Serv (h) | Makespan (h) | ms/dec |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for label, key in (
        ("CP-SAT (60s)", "cpsat"),
        ("ALNS (60s, 50k)", "alns"),
        ("Rolling-Horizon MPC", "mpc"),
        ("Queue-Aware Heuristic", "heuristic"),
        ("Unmasked PPO", "unmasked_ppo"),
        ("MaskPPO (Flat+Indep.)", "maskppo_flat"),
        ("Attention-RL + CompleteGCN", "attention_rl"),
        ("**GraphPPO (Full, Ours)**", "graphppo_full"),
    ):
        f = mode1_summary.get(key)
        split_t = (
            f"{_fmt_m(f, 'total_travel_time')} / {_fmt_m(f, 'total_charging_time')} / "
            f"{_fmt_m(f, 'total_queue_time')} / {_fmt_m(f, 'total_service_time')}"
        )
        lines.append(
            f"| {label} | {_fmt_pct_ci(f)} | {_fmt_m(f, 'completed_fraction', 100.0, 1)} | "
            f"{_fmt_m(f, 'total_operating_time')} | {split_t} | {_fmt_m(f, 'fleet_makespan')} | {_fmt_m(f, 'ms_per_decision')} |"
        )

    lines.extend(
        [
            "",
            "## Table: Mode I Controlled Ablation & Charging Sensitivity",
            "| Variant | Success % (95% CI) | Total Op (h) | Queue (h) | Charge (h) | Paired Joint Δ Op (h) vs Comp (95% CI, p) |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for label, key in (
        ("**GraphPPO (Full)**", "graphppo_full"),
        ("w/o Entity-Linked Init", "ablate_no_links"),
        ("w/o Action Interaction (indep.)", "ablate_indep_head"),
        ("w/o Queue Features", "ablate_no_queue"),
        ("w/ Discrete Step (gamma=0.99)", "ablate_step_disc"),
        ("Sens: Target-SoC 5% Grid", "sens_soc5"),
        ("Sens: Fixed Durations (15/30/60m)", "sens_duration"),
    ):
        f = mode1_summary.get(key)
        p_info = "--"
        if key == "graphppo_full":
            p_info = "0.00 (ref)"
        elif key in mode1_paired and mode1_paired[key]["jointly_solved"].get(
            "total_operating_time"
        ):
            jt = mode1_paired[key]["jointly_solved"]["total_operating_time"]
            p_info = (
                f"{jt['mean_difference']:+.2f} [{jt['ci_low']:+.2f}, {jt['ci_high']:+.2f}] "
                f"(n={jt['pair_count']}, p={_p_str(jt['wilcoxon_p'])})"
            )
        lines.append(
            f"| {label} | {_fmt_pct_ci(f)} | {_fmt_m(f, 'total_operating_time')} | "
            f"{_fmt_m(f, 'total_queue_time')} | {_fmt_m(f, 'total_charging_time')} | {p_info} |"
        )

    lines.extend(
        [
            "",
            "## Paired Comparisons: GraphPPO (Full) vs Baselines (Mode I Jointly Solved)",
            "| Comparator | N joint | Δ Op (h) [95% CI] | p (Op) | Δ Queue (h) | p (Q) | Δ Makespan (h) |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for comp in ("cpsat", "alns", "mpc", "heuristic", "attention_rl", "maskppo_flat", "unmasked_ppo"):
        pr = mode1_paired.get(comp)
        if not pr or "total_operating_time" not in pr["jointly_solved"]:
            continue
        jt = pr["jointly_solved"]["total_operating_time"]
        jq = pr["jointly_solved"].get("total_queue_time", {})
        jm = pr["jointly_solved"].get("fleet_makespan", {})
        lines.append(
            f"| {comp} | {jt['pair_count']} | {jt['mean_difference']:+.2f} [{jt['ci_low']:+.2f}, {jt['ci_high']:+.2f}] | "
            f"{_p_str(jt['wilcoxon_p'])} | {jq.get('mean_difference', float('nan')):+.2f} | "
            f"{_p_str(jq.get('wilcoxon_p'))} | {jm.get('mean_difference', float('nan')):+.2f} |"
        )

    lines.extend(
        [
            "",
            "## Table: Mode II Corridor Scaling (200 Test Seeds/Scale)",
            "| Scale | CP-SAT | ALNS | MPC | Heuristic | Attention-RL (native/ZS) | GraphPPO (scratch / ZS) | GraphPPO (native / FT) |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for scale in ("1t3s", "10t3s", "30t3s", "50t3s"):
        sc = mode2_summary.get(scale, {})

        def _cell(k: str, _sc: dict = sc) -> str:
            fam = _sc.get(k)
            if not fam:
                return "PENDING"
            return (
                f"{fam['pooled_success_rate']*100:.1f}% / "
                f"{fam['seed_stats']['total_operating_time']['mean']:.2f}h "
                f"(q={fam['seed_stats']['total_queue_time']['mean']:.2f}h)"
            )

        att_k = "attention_native" if scale == "10t3s" else "attention_10t3s_zs"
        scr_k = "graphppo_10t3s_zs" if scale == "1t3s" else (
            "--" if scale == "10t3s" else "graphppo_scratch"
        )
        main_k = "graphppo_native" if scale in ("1t3s", "10t3s") else "graphppo_ft"
        zs_note = f" / ZS: {_cell('graphppo_10t3s_zs')}" if scale in ("30t3s", "50t3s") else ""
        lines.append(
            f"| {scale.upper()} | {_cell('cpsat')} | {_cell('alns')} | {_cell('mpc')} | {_cell('heuristic')} | {_cell(att_k)} | "
            f"{_cell(scr_k) if scr_k != '--' else '--'}{zs_note} | {_cell(main_k)} |"
        )

    lines.extend(
        [
            "",
            "### Mode II Episode-Wise Win Rates (%)",
            json.dumps(mode2_win_rates, indent=2),
            "",
            "## Table: OOD Cross-Region Transfer (200 Test Seeds Each)",
            "| Region | Method | Success % (95% CI) | Total Op (h) | Queue (h) | Makespan (h) | ms/dec |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for region in ("texas", "pnw"):
        for m in ("cpsat", "alns", "heuristic", "attention_rl", "graphppo_full"):
            f = ood_summary[region].get(m)
            lines.append(
                f"| {region.upper()} | {m} | {_fmt_pct_ci(f)} | {_fmt_m(f, 'total_operating_time')} | "
                f"{_fmt_m(f, 'total_queue_time')} | {_fmt_m(f, 'fleet_makespan')} | {_fmt_m(f, 'ms_per_decision')} |"
            )

    md_out = root / "trc_final_tables.md"
    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {summary_out} and {md_out} (missing={len(missing_items)})")


if __name__ == "__main__":
    main()
