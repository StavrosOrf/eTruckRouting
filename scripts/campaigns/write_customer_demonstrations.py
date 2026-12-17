"""Customer-level demonstrations of the long-haul problems (suite_v13, amendment 65): the bank's order, one customer at a time.

    PYTHONPATH=. python scripts/campaigns/write_customer_demonstrations.py --bks DIR --problems P [P ...] \\
        --rule lh_plain=R3 lh_hos=R2 ... [--count 256] [--workers 18]

For each problem and train seed the bank's time-0 plan (``<bks>/<problem>/plans_train.json``, the full-budget
long-haul planner) gives each truck's customer order. ``CustomerLevelController`` plays it through the customer-level
driver (the oracle O2 of P0a): at every customer decision the truck's next planned customer that is still a
candidate, else home; the rule-based executor drives in between. The executed customer choices (simulator action
ids) are written to ``<bks>/<problem>/customer_demonstrations.json``, one row per seed with the episode's outcome,
so ``algo.generalist_imitation.demonstration_episodes`` reads them for problems that decide at the customer level.
Replaying them in ``GeneralistEnv`` with that view reproduces the states (the driver is deterministic).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")

from algo.generalist_customer_level import CustomerLevelController, plan_follower  # noqa: E402
from algo.generalist_imitation import CUSTOMER_DEMONSTRATIONS_FILE  # noqa: E402
from algo.generalist_policy import config_class  # noqa: E402
from scripts.campaigns import generalist_bks_common as common  # noqa: E402
from scripts.evaluation.canonical_harness import split_seeds  # noqa: E402

ENVS: dict = {}
PLANS: dict = {}


def episode(task):
    problem, seed, rule, follow = task
    cached = PLANS[problem][str(int(seed))]
    routes = {int(truck): [int(node) for node in nodes] for truck, nodes in cached["routes"].items()}
    controller = CustomerLevelController(plan_follower(routes, skip_infeasible=follow == "skip"), rule,
                                         name=f"customer_{follow}_{rule}")
    row = common.run_episode(ENVS[problem], controller, problem, seed, controller.name)
    return {
        "problem": problem, "seed": int(seed), "policy": controller.name, "actions": list(controller.macro),
        "primitive_decisions": len(row["actions"]), **{key: row[key] for key in
                                                        ("success", "failed", "hours", "served", "tasks", "seconds")},
        "fallbacks": int(controller.stats.get("fallbacks", 0)), **({"error": row["error"]} if "error" in row else {}),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bks", type=Path, required=True)
    parser.add_argument("--problems", nargs="+", required=True)
    parser.add_argument("--rule", nargs="+", required=True, help="CLASS=R1|R2|R3 for every class among the problems")
    parser.add_argument("--follow", choices=("follow", "skip"), default="follow",
                        help="O2 (end the route at a planned customer that is no longer a candidate) or O3a (skip it)")
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--workers", type=int, default=1)
    arguments = parser.parse_args(argv)
    rules = dict(item.split("=", 1) for item in arguments.rule)
    tasks = []
    for problem in arguments.problems:
        path = common.config_path(problem)
        klass = config_class(common.read_config(path))
        if klass not in rules:
            raise SystemExit(f"{problem} is {klass}; give --rule {klass}=R1|R2|R3")
        ENVS[problem] = common.fast_env_class()(path, verbose=False, enable_plotting=False)
        PLANS[problem] = json.loads((arguments.bks / problem / "plans_train.json").read_text())
        seeds = split_seeds("train", arguments.count)
        missing = [seed for seed in seeds if str(int(seed)) not in PLANS[problem]]
        if missing:
            raise SystemExit(f"{problem}: plans_train.json lacks {len(missing)} of the {len(seeds)} train seeds")
        tasks.extend((problem, seed, rules[klass], arguments.follow) for seed in seeds)
    started = time.time()
    pool = mp.get_context("fork").Pool(arguments.workers) if arguments.workers > 1 else None
    rows = list(pool.imap(episode, tasks, chunksize=1) if pool else map(episode, tasks))
    if pool:
        pool.close(); pool.join()
    errors = 0
    for problem in arguments.problems:
        own = [row for row in rows if row["problem"] == problem]
        errors += sum("error" in row for row in own)
        (arguments.bks / problem / CUSTOMER_DEMONSTRATIONS_FILE).write_text(json.dumps(own))
        ok = [row for row in own if row["success"]]
        print(f"{problem}: {len(own)} episodes, success {len(ok) / max(1, len(own)):.3f}, mean customer decisions "
              f"{sum(len(row['actions']) for row in own) / max(1, len(own)):.1f}, fallbacks "
              f"{sum(row['fallbacks'] for row in own)}, errors {sum('error' in row for row in own)}", flush=True)
    print(f"done in {time.time() - started:.0f}s, {errors} errors", flush=True)
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
