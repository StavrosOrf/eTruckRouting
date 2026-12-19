"""Shard and merge a single baseline method across Slurm array tasks.

Produces canonical artifacts (``manifest.json``, ``episode_rows.jsonl``,
``summary.json``) identical in schema to ``run_canonical_campaign.py`` so
``summarize_trc_results.py`` consumes them transparently.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from EVRoutingEnv.evaluation.artifacts import (
    canonical_json_sha256,
    collect_run_manifest,
)
from EVRoutingEnv.evaluation.runner import (
    CAMPAIGN_SUMMARY_VERSION,
    _inference_summary,
    _strict_json,
    _write_json_exclusive,
    run_evaluation_campaign,
)
from EVRoutingEnv.evaluation.statistics import aggregate_episode_metrics
from EVRoutingEnv.models.environment.event_driven_env import EventDrivenTruckEnv
from EVRoutingEnv.utils.utils import load_config
from scripts.evaluation.canonical_harness import split_seeds
from scripts.evaluation.run_canonical_campaign import build_policy


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _shard_slice(total: int, num_shards: int, shard_index: int) -> tuple[int, int]:
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index {shard_index} out of range [0, {num_shards})")
    base, rem = divmod(total, num_shards)
    start = shard_index * base + min(shard_index, rem)
    end = start + base + (1 if shard_index < rem else 0)
    return start, end


def run_worker(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    methods = json.loads(Path(args.methods).read_text(encoding="utf-8"))
    if args.method not in methods:
        raise KeyError(f"method {args.method!r} not found in {args.methods}")
    settings = methods[args.method]

    all_seeds = split_seeds(args.split, args.scenarios, args.base_seed)
    start, end = _shard_slice(len(all_seeds), args.num_shards, args.shard_index)
    shard_seeds = all_seeds[start:end]

    target = Path(args.shard_dir) / args.method / f"shard_{args.shard_index}"
    if (target / "summary.json").is_file() and (target / "episode_rows.jsonl").is_file():
        print(f"skipping {args.method} shard {args.shard_index}: already complete", flush=True)
        return
    if target.exists():
        import shutil
        shutil.rmtree(target)

    manifest = collect_run_manifest(
        run_id=f"{args.method}__{args.split}__shard{args.shard_index}",
        algorithm=args.method,
        split=args.split,
        command=list(sys.argv),
        resolved_config=config,
        scenario_seeds=shard_seeds,
        repository_root=REPOSITORY_ROOT,
    )
    print(
        f"running {args.method} shard {args.shard_index}/{args.num_shards} "
        f"({len(shard_seeds)} scenarios: idx {start}..{end - 1})",
        flush=True,
    )

    def factory():
        return EventDrivenTruckEnv(config, verbose=False, enable_plotting=False)

    artifacts = run_evaluation_campaign(
        environment_factory=factory,
        policy=build_policy(args.method, settings),
        manifest=manifest,
        output_directory=target,
        max_policy_steps=args.max_policy_steps,
        truncate_on_max_steps=args.truncate_on_max_steps,
    )
    summary = json.loads(artifacts.summary_path.read_text(encoding="utf-8"))
    agg = summary["aggregate"]
    print(
        f"  done {args.method} shard {args.shard_index}: "
        f"success={agg['success_rate']:.3f} episodes={artifacts.episode_count}",
        flush=True,
    )


def merge_shards(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    all_seeds = split_seeds(args.split, args.scenarios, args.base_seed)

    merged_rows: list[dict] = []
    for i in range(args.num_shards):
        start, end = _shard_slice(len(all_seeds), args.num_shards, i)
        expected = all_seeds[start:end]
        shard_dir = Path(args.shard_dir) / args.method / f"shard_{i}"
        rows_path = shard_dir / "episode_rows.jsonl"
        sum_path = shard_dir / "summary.json"
        if not rows_path.is_file() or not sum_path.is_file():
            raise FileNotFoundError(f"missing completed shard {i}: {shard_dir}")
        rows = [
            json.loads(line)
            for line in rows_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        got_seeds = [int(r["scenario_seed"]) for r in rows]
        if got_seeds != expected:
            raise RuntimeError(
                f"shard {i} seed mismatch: expected {len(expected)} seeds "
                f"({expected[0]}..{expected[-1]}), got {len(got_seeds)}"
            )
        merged_rows.extend(rows)

    if [int(r["scenario_seed"]) for r in merged_rows] != all_seeds:
        raise RuntimeError("merged seeds do not match full split_seeds exactly")

    run_id = f"{args.method}__{args.split}"
    for idx, row in enumerate(merged_rows):
        row["episode_index"] = idx
        row["run_id"] = run_id

    manifest = collect_run_manifest(
        run_id=run_id,
        algorithm=args.method,
        split=args.split,
        command=list(sys.argv),
        resolved_config=config,
        scenario_seeds=all_seeds,
        repository_root=REPOSITORY_ROOT,
    )
    summary = {
        "schema_version": CAMPAIGN_SUMMARY_VERSION,
        "run_id": manifest.run_id,
        "algorithm": manifest.algorithm,
        "split": manifest.split,
        "manifest_sha256": canonical_json_sha256(manifest.as_dict()),
        "scenario_seeds": list(manifest.scenario_seeds),
        "aggregate": aggregate_episode_metrics(merged_rows),
        "inference": _inference_summary(merged_rows),
    }

    dest = Path(args.output) / args.method
    if dest.exists():
        raise FileExistsError(f"refusing to overwrite existing {dest}")
    dest.mkdir(parents=True, exist_ok=False)
    _write_json_exclusive(dest / "manifest.json", manifest.as_dict())
    (dest / "episode_rows.jsonl").write_text(
        "\n".join(_strict_json(r) for r in merged_rows) + "\n", encoding="utf-8"
    )
    _write_json_exclusive(dest / "summary.json", summary)
    agg = summary["aggregate"]
    ci = agg["success_wilson_95"]
    print(
        f"MERGED {args.method}: {len(merged_rows)} episodes -> {dest} "
        f"(success={agg['success_rate']:.3f} [{ci['low']:.3f}, {ci['high']:.3f}])",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--methods", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--scenarios", type=int, default=500)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--shard-dir", required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--shard-index", type=int, default=None)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-policy-steps", type=int, default=1000)
    parser.add_argument("--truncate-on-max-steps", action="store_true")
    args = parser.parse_args()

    if args.merge:
        if not args.output:
            parser.error("--output is required with --merge")
        merge_shards(args)
    else:
        if args.shard_index is None:
            parser.error("--shard-index is required in worker mode")
        run_worker(args)


if __name__ == "__main__":
    main()
