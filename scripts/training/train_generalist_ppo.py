"""Train one generalist GraphPPO policy on several problem configurations.

Every problem keeps its own configuration; one policy, one optimizer and one
interaction budget are shared. Training draws scenarios from each problem's
``train`` seed namespace and selection uses ``validation``; ``test`` is never
touched here.

    PYTHONPATH=. python scripts/training/train_generalist_ppo.py \\
        --problems results/generalist_graphppo/<campaign>/problems.json \\
        --references results/generalist_graphppo/<campaign>/references \\
        --output results/generalist_graphppo/<campaign>/training --run-name full_s0

With ``--train-problems`` the policy trains on a subset and the others are
validated zero-shot; they never enter checkpoint selection.

Imitation beyond the greedy warm start (``algo/generalist_imitation.py``; all
off by default):

* ``--demonstrations DIR`` clones ``DIR/<problem>/train_demonstrations.json``
  (strong experts' train-seed episodes), falling back to the references;
* ``--bc-coefficient`` keeps a cross-entropy term on the labelled states in
  every PPO minibatch, annealed linearly over ``--bc-anneal-timesteps``;
* ``--dagger-expert teacher`` (or ``module:factory``, or ``PROBLEM=SPEC``)
  runs DAgger rounds every ``--dagger-every`` updates and aggregates the
  expert-labelled states into that set;
* ``--reward-references DIR`` measures the paired reward against other
  outcomes, e.g. the BKS folder (``DIR/<problem>/{train_demonstrations,validation}.json``).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from algo.canonical_ppo import PPOConfig
from algo.generalist_imitation import (
    ImitationConfig,
    demonstration_episodes,
    peek_imitation_state,
    replay_dagger_archive,
    trainable_archive,
)
from algo.generalist_policy import GeneralistActorCritic, GeneralistPolicyConfig
from algo.generalist_ppo import (
    GeneralistPPO,
    ReferenceTable,
    SuiteProblem,
    SuiteReward,
    evaluate_policy_suite,
    evaluation_envs,
    PAIR_BUDGET,
    load_gate_hours,
    load_or_replay_store,
    planner_baseline,
    replay_demonstrations,
    summarize_suite,
)
from scripts.evaluation.canonical_harness import split_seeds


SUITE = Path("EVRoutingEnv/config_files/generalist_suite")
UPDATE0_CHECKPOINT = "training_update0.pt"
SUITE_PROBLEMS = (
    "ca_sameday", "ca_drayage_combined", "tx_longhaul", "tx_longhaul_congested", "pnw_longhaul_hos",
)


def load_problems(path: str | None) -> list[SuiteProblem]:
    if path is None:
        return [SuiteProblem(name, str(SUITE / f"{name}.yaml")) for name in SUITE_PROBLEMS]
    return [SuiteProblem(**row) for row in json.loads(Path(path).read_text())]


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", default=None, help="JSON list of {name, config, teacher}; default: the suite.")
    parser.add_argument("--train-problems", nargs="*", default=None, help="Train on these only (others zero-shot).")
    parser.add_argument("--references", required=True, help="Directory of <problem>.json reference outcomes.")
    parser.add_argument("--reward-reference", default="problem", choices=["problem", "scenario"])
    parser.add_argument("--service-weight", type=float, default=2.0)
    parser.add_argument("--lost-weight", type=float, default=1.0)
    parser.add_argument("--late-weight", type=float, default=0.5)
    parser.add_argument("--success-bonus", type=float, default=1.0)
    parser.add_argument("--failure-penalty", type=float, default=2.0)
    parser.add_argument("--incompletion-penalty", type=float, default=2.0)
    parser.add_argument("--hours-weight", type=float, default=1.0,
                        help="Weight of the fleet-hours term (per step -w dH/H_ref, +w at the end).")
    parser.add_argument("--hours-excess-penalty", type=float, default=0.0,
                        help="At the end, minus this times max(0, H / H_planner - 1 - margin): the gate's hours rule "
                             "as a hinge, against the default planner's hours on the same seed (amendment 56).")
    parser.add_argument("--hours-excess-margin", type=float, default=0.0,
                        help="With --hours-excess-penalty: the excess over the planner's hours left free.")
    parser.add_argument("--hours-excess-reference", default=None,
                        help="Directory of <problem>/planner_{train,validation}.json (the campaign's bks): the "
                             "planner's hours per seed; needed by --hours-excess-penalty.")
    parser.add_argument("--wait-cost", type=float, default=0.0,
                        help="Each WAIT or WAIT_LONG decision costs this over N_ref (amendment 61; 0.01 is 1/200 of "
                             "an on-time service).")
    parser.add_argument("--long-wait-hours", type=float, default=0.0,
                        help="Above 0, the simulator also offers a wait of up to this many hours (WAIT_LONG) and the "
                             "action rows gain the column kind_wait_long (amendment 61).")
    parser.add_argument("--fleet-assignment", action="store_true", help="Plan 4.2 fleet-assignment features.")
    parser.add_argument("--plan-conditioned", action="store_true",
                        help="Design 4.4/9.5: the planner's route plan in the observation (algo/generalist_plans.py).")
    parser.add_argument("--charge-plan", action="store_true",
                        help="suite_v4: the planner's moves to the active truck's next stop (stations, target SoCs, "
                             "rests) in the observation; needs --plan-conditioned.")
    parser.add_argument("--plan-cache", default=None,
                        help="Directory of <problem>/plans_<split>.json time-0 plans for the static problems.")
    parser.add_argument("--plan-dropout", type=float, default=0.0,
                        help="Probability that an episode on a train seed is played without its plan.")
    parser.add_argument("--safety-mask", action="store_true",
                        help="Train under the decision-time feasibility mask, as the policy is deployed.")
    parser.add_argument("--safety-margin", type=float, default=None, help="With --safety-mask: hours home before the horizon.")
    parser.add_argument("--retire-guard", action="store_true",
                        help="With --safety-mask: train under the retirement guard, as the policy is deployed.")
    parser.add_argument("--public-wake", action="store_true",
                        help="A waiting truck's wake-up from public information only, not the hidden request stream.")
    parser.add_argument("--advantage-by-problem", action="store_true",
                        help="Normalize advantages within each problem, not across the mixture.")
    parser.add_argument("--policy-gradient-weight", type=float, default=1.0,
                        help="Weight of PPO's clipped surrogate in the loss (0: the imitation-only control).")
    parser.add_argument("--group-size", type=int, default=1,
                        help="Sub-environments running each train seed at once (common random numbers).")
    parser.add_argument("--advantage-mode", choices=["gae", "group"], default="gae",
                        help="group: the episode's return minus its seed group's leave-one-out mean "
                             "(needs --group-size > 1); GAE where no group completed in the rollout.")
    parser.add_argument("--rollout-on-cpu", action="store_true",
                        help="Keep the collated rollout on the CPU and move each minibatch to the GPU (long rollouts).")
    parser.add_argument("--slot-costs", default=None,
                        help="JSON of measured costs per problem ({name: {step, episode, dagger}} in seconds): "
                             "sub-environments are dealt to the workers by cost. Timing only, no effect on results.")
    parser.add_argument("--step-together", action="store_true",
                        help="Advance all sub-environments in lockstep (rollouts, DAgger rounds, validation) instead "
                             "of worker by worker. Slower when one environment's step is slow; the same results.")
    parser.add_argument("--accumulate-minibatches", type=int, default=1,
                        help="Gradient steps span this many minibatches (a big batch within GPU memory).")
    parser.add_argument("--save-validation-checkpoints", action="store_true",
                        help="Keep ckpt_<update>.pt at every validation, to select checkpoints afterwards.")
    parser.add_argument("--critic-heads", choices=["shared", "family", "class"], default="shared",
                        help="One value head, one per mechanism family (long-haul, same-day, drayage), or one per "
                             "problem class (plain, congested, hours-of-service long haul, same-day, drayage).")
    parser.add_argument("--freeze-encoder", action="store_true",
                        help="Train only the action and value heads of --train-classes; the encoder, its input "
                             "statistics and every other head stay bit-identical (checked at every checkpoint).")
    parser.add_argument("--train-classes", nargs="*", default=None,
                        help="With --freeze-encoder: the problem classes whose heads train (lh_plain, lh_congested, "
                             "lh_hos, sameday, drayage); every trained problem must belong to one of them.")
    parser.add_argument("--bc-balance", choices=["none", "class"], default="none",
                        help="'class': behaviour cloning weighs, and imitation minibatches draw, every problem class "
                             "equally (suite_v13); 'none': uniformly over the labelled decisions.")
    parser.add_argument("--validation-problems", choices=["all", "trained"], default="all",
                        help="Validate every problem (held-out ones are reported) or the trained ones only.")
    parser.add_argument("--imitation-archive-from", default=None,
                        help="A training checkpoint (e.g. another run's training_update0.pt) whose archived DAgger "
                             "episodes of this run's trained problems join the imitation set at the start.")
    parser.add_argument("--customer-level", nargs="*", default=[],
                        help="Long-haul classes (lh_plain, lh_congested, lh_hos; optionally CLASS:R1|R2|R3, the "
                             "executor's charge rule) whose static problems decide at the customer level: one step "
                             "is one customer choice, rules drive in between (suite_v13). Their demonstrations come "
                             "from customer_demonstrations.json.")
    parser.add_argument("--actor-heads", choices=["shared", "class"], default="shared",
                        help="One action head, or one per problem class, each state scored by its own class's head "
                             "(routed by the published parameters of its context row; suite_v13).")
    parser.add_argument("--plan-default", action="store_true",
                        help="Score the planner's own action with a learned margin (needs --plan-conditioned): "
                             "the policy follows the planner unless its other scores beat the margin.")
    parser.add_argument("--plan-margin-init", type=float, default=4.0,
                        help="With --plan-default: the margin, in nats, in every state at the start.")
    parser.add_argument("--gate-learning-rate", type=float, default=None,
                        help="Learning rate of the plan-margin head (default: --learning-rate).")
    parser.add_argument("--critic-learning-rate", type=float, default=None,
                        help="Learning rate of the value heads (default: --learning-rate).")
    parser.add_argument("--critic-warmup-updates", type=int, default=0,
                        help="First updates that fit the value heads only; every other weight stays as it is.")
    parser.add_argument("--deviation-penalty", type=float, default=0.0,
                        help="Reward taken off every decision that leaves the planner's marked action.")
    parser.add_argument("--planner-baseline", default=None,
                        help="Directory of <problem>.json planner episodes on the train seeds: the planner's score "
                             "on the same seed is taken off each episode's return.")
    parser.add_argument("--charger-budget", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--encoder-layers", type=int, default=3)
    parser.add_argument("--action-head-layers", type=int, default=2)
    parser.add_argument("--nonlinear-edge-messages", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--total-timesteps", type=int, default=2_000_000)
    parser.add_argument("--schedule-timesteps", type=int, default=None)
    parser.add_argument("--stop-after-timesteps", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=40)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--target-kl", type=float, default=0.05)
    parser.add_argument("--train-scenarios", type=int, default=2048, help="Train seeds per problem.")
    parser.add_argument("--validation-scenarios", type=int, default=16, help="Validation seeds per problem.")
    parser.add_argument("--validate-every", type=int, default=25)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--bc-episodes", type=int, default=64, help="Teacher episodes per problem (0: no BC).")
    parser.add_argument("--bc-max-decisions-per-problem", type=int, default=None,
                        help="Stop taking a problem's demonstration episodes once their decisions reach this many "
                             "(whole episodes, at least one); bounds the replayed set held in memory.")
    parser.add_argument("--pretrain-epochs", type=int, default=20)
    parser.add_argument("--pretrain-learning-rate", type=float, default=3e-4)
    parser.add_argument("--pair-budget", type=int, default=PAIR_BUDGET,
                        help="Padded node pairs per forward pass, rows x (trucks + tasks + chargers)^2: minibatches, "
                             "acting and validation run in chunks within it (halved automatically if the device runs out).")
    parser.add_argument("--demonstration-store", default=None,
                        help="Root of replayed-demonstration stores shared by the runs and resumes of a campaign: the "
                             "store of this replay (problems, view, episodes) is loaded when present, built otherwise.")
    parser.add_argument("--build-demonstration-store-only", action="store_true",
                        help="Build or verify the demonstration store, then exit before any worker or training.")
    imitation = parser.add_argument_group("imitation (algo/generalist_imitation.py; off by default)")
    imitation.add_argument("--demonstrations", default=None,
                           help="Folder of <problem>/train_demonstrations.json; problems without one use the references.")
    imitation.add_argument("--reward-references", default=None,
                           help="Outcomes the reward is paired against (default: --references); also a BKS folder.")
    imitation.add_argument("--bc-coefficient", type=float, default=0.0,
                           help="Retained imitation: weight of the cross-entropy term in every PPO minibatch.")
    imitation.add_argument("--bc-coefficient-final", type=float, default=0.0)
    imitation.add_argument("--bc-anneal-timesteps", type=int, default=0,
                           help="Linear anneal of the coefficient to its final value (0: constant).")
    imitation.add_argument("--bc-batch-size", type=int, default=256)
    imitation.add_argument("--dagger-expert", nargs="*", default=[],
                           help="'teacher', a teacher name, 'module:factory', or PROBLEM=SPEC ('none' skips a problem).")
    imitation.add_argument("--dagger-every", type=int, default=10, help="Updates between DAgger rounds.")
    imitation.add_argument("--dagger-episodes", type=int, default=8, help="Episodes per problem per round.")
    imitation.add_argument("--dagger-envs-per-problem", type=int, default=4)
    imitation.add_argument("--dagger-beta", type=float, default=0.5, help="Probability that the expert's action runs.")
    imitation.add_argument("--dagger-beta-final", type=float, default=0.0)
    imitation.add_argument("--dagger-beta-anneal-timesteps", type=int, default=0, help="0: constant beta.")
    imitation.add_argument("--dagger-max-states", type=int, default=200_000,
                           help="DAgger states kept; the oldest episodes go first.")
    imitation.add_argument("--dagger-deterministic", action="store_true", help="The learner acts greedily in rounds.")
    imitation.add_argument("--dagger-pretrain-rounds", type=int, default=0,
                           help="DAgger rounds, each followed by --dagger-pretrain-epochs of cloning, before PPO.")
    imitation.add_argument("--dagger-pretrain-epochs", type=int, default=4)
    imitation.add_argument("--expert-plan-cache", default=None,
                           help="Directory of <problem>/plans_<split>.json for the experts only (algo.generalist_experts:"
                                "longhaul_cached); the policy's observation does not read it.")
    imitation.add_argument("--dagger-pretrain-episodes", type=int, default=None,
                           help="Episodes per problem in a round before PPO (default: --dagger-episodes).")
    imitation.add_argument("--dagger-pretrain-episodes-by", nargs="*", default=[], metavar="PATTERN=N",
                           help="Episodes per round before PPO for the problems whose name holds PATTERN "
                                "(first match wins; the others play --dagger-pretrain-episodes).")
    imitation.add_argument("--dagger-pretrain-beta", type=float, default=None,
                           help="Expert share in the first round before PPO (default: --dagger-beta in every round).")
    imitation.add_argument("--dagger-pretrain-beta-final", type=float, default=None,
                           help="Expert share in the last round before PPO, reached linearly (default: constant).")
    imitation.add_argument("--dagger-pretrain-learning-rate", type=float, default=None,
                           help="Cloning rate of the rounds before PPO (default: --pretrain-learning-rate).")
    imitation.add_argument("--dagger-pretrain-validate-every", type=int, default=0,
                           help="Validate and keep dagger_<round> every this many rounds before PPO (0: never).")
    parser.add_argument("--init-from", default=None, help="Policy directory with best.pt/best_config.json.")
    parser.add_argument("--init-prefix", default="best", help="Checkpoint of --init-from to start from (best, final, ckpt_<update>).")
    parser.add_argument("--resume", default=None, help="Trusted complete training checkpoint.")
    parser.add_argument("--resume-with-new-reward", action="store_true",
                        help="With --resume of an update-0 state (a fork): train this run's reward from there; "
                             "update 0 is scored again under it and the restored validation history is dropped.")
    parser.add_argument("--resume-with-long-wait", action="store_true",
                        help="With --resume of an update-0 state without the long wait (a fork): add it "
                             "(--long-wait-hours), its input column starting at zero weight.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rollout-workers", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--output", default="results/generalist_graphppo/training")
    parser.add_argument("--run-name", default=None)
    return parser


def build_imitation_config(arguments) -> ImitationConfig | None:
    """``None`` unless an imitation flag asks for something (the trainer is then unchanged)."""
    if not (arguments.bc_coefficient > 0 or arguments.bc_coefficient_final > 0 or arguments.dagger_expert):
        if arguments.dagger_pretrain_rounds:
            raise SystemExit("--dagger-pretrain-rounds needs --dagger-expert")
        return None
    config = ImitationConfig(
        bc_coefficient=arguments.bc_coefficient,
        bc_coefficient_final=arguments.bc_coefficient_final,
        bc_anneal_timesteps=arguments.bc_anneal_timesteps,
        bc_batch_size=arguments.bc_batch_size,
        dagger_expert=tuple(arguments.dagger_expert),
        dagger_every=arguments.dagger_every,
        dagger_episodes=arguments.dagger_episodes,
        dagger_envs_per_problem=arguments.dagger_envs_per_problem,
        dagger_beta=arguments.dagger_beta,
        dagger_beta_final=arguments.dagger_beta_final,
        dagger_beta_anneal_timesteps=arguments.dagger_beta_anneal_timesteps,
        dagger_max_states=arguments.dagger_max_states,
        dagger_deterministic=arguments.dagger_deterministic,
        bc_balance=arguments.bc_balance,
    )
    retained = config.bc_coefficient > 0 or config.bc_coefficient_final > 0
    if retained and arguments.bc_episodes <= 0 and not config.dagger:
        raise SystemExit("--bc-coefficient needs demonstrations (--bc-episodes > 0) or --dagger-expert")
    if config.dagger and not retained:
        print("warning: DAgger labels train the policy only through --bc-coefficient or "
              "--dagger-pretrain-rounds; otherwise rounds only measure expert agreement", flush=True)
    return config


def pretrain_beta(arguments, number: int) -> float | None:
    """The expert's share in round ``number`` (1-based) of the imitation stage before PPO.

    ``None`` leaves the configured DAgger schedule in charge. With only a
    first value the share is constant; with both it moves linearly from the
    first round to the last.
    """
    first, last = arguments.dagger_pretrain_beta, arguments.dagger_pretrain_beta_final
    if first is None:
        return None
    rounds = arguments.dagger_pretrain_rounds
    if last is None or rounds <= 1:
        return float(first)
    return float(first + (last - first) * (number - 1) / (rounds - 1))


def pretrain_episodes(arguments, problems) -> list[int] | None:
    """Episodes per problem in a round of the imitation stage before PPO; ``None`` keeps ``--dagger-episodes``."""
    default = arguments.dagger_pretrain_episodes
    rules = []
    for entry in arguments.dagger_pretrain_episodes_by:
        pattern, separator, number = entry.partition("=")
        if not separator or not pattern or not number.isdigit():
            raise SystemExit(f"--dagger-pretrain-episodes-by takes PATTERN=N entries, not {entry!r}")
        rules.append((pattern, int(number)))
    if default is None and not rules:
        return None
    if default is None:
        default = arguments.dagger_episodes
    return [next((number for pattern, number in rules if pattern in problem.name), int(default)) for problem in problems]


def gpu_report() -> str:
    """The peak memory this process allocated on the GPU so far, when it has one."""
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return ""
    return f" gpu_peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GB"


def memory_report() -> str:
    """This job's resident memory: the cgroup's anonymous, file-cache and peak bytes when Slurm exposes them
    (what its OOM killer counts), else the resident set of this process tree."""
    try:
        path = Path("/proc/self/cgroup").read_text().strip().split(":", 2)[2]
        base = Path("/sys/fs/cgroup") / path.lstrip("/")
        stat = dict(line.split() for line in (base / "memory.stat").read_text().splitlines() if line)
        anon, file = int(stat["anon"]) / 2**30, int(stat["file"]) / 2**30
        peak = f" peak={int((base / 'memory.peak').read_text()) / 2**30:.1f}GB" if (base / "memory.peak").exists() else ""
        return f"mem anon={anon:.1f}GB file={file:.1f}GB{peak}{gpu_report()}"
    except (OSError, ValueError, IndexError, KeyError):
        pass
    try:
        import psutil

        process = psutil.Process()
        total = process.memory_info().rss + sum(child.memory_info().rss for child in process.children(recursive=True))
        return f"mem rss={total / 2**30:.1f}GB{gpu_report()}"
    except Exception:  # noqa: BLE001 - a report, never a failure
        return "mem=?"


def print_dagger(record: dict) -> None:
    problems = sorted({key.split("/")[1] for key in record if key.count("/") == 2})
    print(
        f"[dagger] round={record['dagger/round']} beta={record['dagger/beta']:.2f} "
        f"episodes={record['dagger/episodes']} labelled={record['dagger/labelled']}/{record['dagger/decisions']} "
        f"misses={record['dagger/misses']} errors={record['dagger/expert_errors']} "
        f"set={record['dagger/set_states']} {record['dagger/seconds']:.0f}s "
        + " ".join(
            f"{name}={record.get(f'dagger/{name}/served_fraction', float('nan')):.2f}"
            f"/agree{record.get(f'dagger/{name}/agreement', float('nan')):.2f}"
            for name in problems
        ),
        flush=True,
    )


def configure_filters(arguments) -> None:
    """Decision-time filters for every environment of this process and its forked workers (algo/generalist_search.py)."""
    if (arguments.safety_margin is not None or arguments.retire_guard) and not arguments.safety_mask:
        raise SystemExit("--safety-margin and --retire-guard need --safety-mask")
    if arguments.retire_guard and not arguments.plan_conditioned:
        raise SystemExit("--retire-guard needs --plan-conditioned")
    os.environ["EVRP_SAFETY_MASK"] = "on" if arguments.safety_mask else "off"
    os.environ["EVRP_SAFETY_MARGIN"] = str(float(arguments.safety_margin or 0.0))
    os.environ["EVRP_RETIRE_GUARD"] = "on" if arguments.retire_guard else "off"
    os.environ["EVRP_PUBLIC_WAKE"] = "on" if arguments.public_wake else "off"


def configure_plans(arguments, problems) -> None:
    """Plan settings for every environment of this process and its forked workers (algo/generalist_plans.py)."""
    if not arguments.plan_conditioned:
        if arguments.plan_cache or arguments.plan_dropout or arguments.charge_plan or arguments.plan_default:
            raise SystemExit("--plan-cache, --plan-dropout, --charge-plan and --plan-default need --plan-conditioned")
        if arguments.expert_plan_cache:
            # The teacher's plans only: without plan_conditioned the observation has no plan column to fill.
            os.environ["EVRP_PLAN_CACHE"] = str(Path(arguments.expert_plan_cache).resolve())
        return
    if arguments.expert_plan_cache:
        raise SystemExit("--expert-plan-cache is for a policy that does not read the plan; use --plan-cache")
    if not 0.0 <= arguments.plan_dropout <= 1.0:
        raise SystemExit("--plan-dropout must lie in [0, 1]")
    if arguments.plan_cache:
        os.environ["EVRP_PLAN_CACHE"] = str(Path(arguments.plan_cache).resolve())
    os.environ["EVRP_PLAN_DROPOUT"] = str(arguments.plan_dropout)
    os.environ["EVRP_PLAN_MODE"] = "on"
    # A learned plan margin needs the planner's own action located in every observation.
    os.environ["EVRP_PLAN_MARK"] = "on" if arguments.plan_default else "off"
    if arguments.plan_default and arguments.plan_dropout:
        raise SystemExit("--plan-default needs --plan-dropout 0 (the margin is added to the planner's action)")
    from algo.generalist_plans import plan_cache

    counts = {problem.name: len(plan_cache(problem.name)) for problem in problems}
    print(f"plan-conditioned: cache {os.environ.get('EVRP_PLAN_CACHE')}, dropout {arguments.plan_dropout}, "
          f"cached time-0 plans per problem {counts} (dynamic problems plan online)", flush=True)


def problem_class_of(problem) -> str:
    """The class a problem's states route to (``algo.generalist_policy.config_class`` of its configuration)."""
    from algo.generalist_policy import config_class
    from EVRoutingEnv.utils.utils import load_config

    config = problem.config if isinstance(problem.config, dict) else load_config(str(problem.config))
    return config_class(config)


def customer_level_problems(problems, entries) -> list[str]:
    """The names of the static problems whose class decides at the customer level."""
    if not entries:
        return []
    from algo.generalist_customer_level import parse_customer_level

    classes = parse_customer_level(entries)
    return [problem.name for problem in problems if problem_class_of(problem) in classes]


def check_problem_classes(problems) -> None:
    """Refuse a problem whose published parameters route it to another class than its name says (suite_v13)."""
    from algo.generalist_ppo import problem_category

    wrong = {problem.name: problem_class_of(problem) for problem in problems
             if problem_class_of(problem) != problem_category(problem.name)}
    if wrong:
        raise SystemExit(f"problems whose parameters route them to another class than their names: {wrong}")


def main(argv: list[str] | None = None) -> None:
    arguments = build_argument_parser().parse_args(argv)
    torch.set_num_threads(arguments.torch_threads)
    problems = load_problems(arguments.problems)
    configure_plans(arguments, problems)
    configure_filters(arguments)
    names = [problem.name for problem in problems]
    trained = names if arguments.train_problems is None else list(arguments.train_problems)
    if not trained or not set(trained) <= set(names) or len(set(names)) != len(names):
        raise SystemExit(f"--train-problems must name distinct problems among {names}")
    training_problems = [problem for problem in problems if problem.name in trained]
    scored_problems = training_problems if arguments.validation_problems == "trained" else problems
    scored_names = [problem.name for problem in scored_problems]
    if arguments.actor_heads == "class" or arguments.critic_heads == "class":
        check_problem_classes(problems)
    if arguments.freeze_encoder:
        if arguments.actor_heads != "class" or arguments.critic_heads != "class" or not arguments.train_classes:
            raise SystemExit("--freeze-encoder needs --actor-heads class, --critic-heads class and --train-classes")
        outside = {problem.name: problem_class_of(problem) for problem in training_problems
                   if problem_class_of(problem) not in arguments.train_classes}
        if outside:
            raise SystemExit(f"trained problems outside --train-classes {arguments.train_classes}: {outside}")
    elif arguments.train_classes:
        raise SystemExit("--train-classes needs --freeze-encoder")
    run_name = arguments.run_name or f"generalist_{int(time.time())}"
    destination = Path(arguments.output) / run_name
    destination.mkdir(parents=True, exist_ok=True)

    references = ReferenceTable.load(arguments.references, problems)
    missing = [name for name in names if name not in references.medians]
    if missing:
        raise SystemExit(f"no reference outcomes for {missing} in {arguments.references}")
    reward_references = references
    if arguments.reward_references:
        reward_references = ReferenceTable.load(arguments.reward_references, problems)
        missing = [name for name in names if name not in reward_references.medians]
        if missing:
            raise SystemExit(f"no reward reference outcomes for {missing} in {arguments.reward_references}")
    if arguments.resume_with_new_reward and not arguments.resume:
        raise SystemExit("--resume-with-new-reward needs --resume")
    if arguments.resume_with_long_wait and not (arguments.resume and arguments.long_wait_hours > 0):
        raise SystemExit("--resume-with-long-wait needs --resume and --long-wait-hours")
    if arguments.hours_excess_penalty > 0:
        if not arguments.hours_excess_reference:
            raise SystemExit("--hours-excess-penalty needs --hours-excess-reference")
        reward_references.gate_hours = load_gate_hours(arguments.hours_excess_reference, problems)
        train_needed = set(split_seeds("train", arguments.train_scenarios))
        validation_needed = set(split_seeds("validation", arguments.validation_scenarios))
        short = {problem.name: f"train {len(train_needed - set(reward_references.gate_hours[problem.name]))}, "
                               f"validation {len(validation_needed - set(reward_references.gate_hours[problem.name]))}"
                 for problem in problems
                 if (problem.name in trained and train_needed - set(reward_references.gate_hours[problem.name]))
                 or validation_needed - set(reward_references.gate_hours[problem.name])}
        if short:
            raise SystemExit(f"--hours-excess-reference lacks the planner's hours on seeds (missing counts): {short}")
    imitation = build_imitation_config(arguments)
    reward = SuiteReward(
        reference=arguments.reward_reference,
        service_weight=arguments.service_weight,
        lost_weight=arguments.lost_weight,
        late_weight=arguments.late_weight,
        success_bonus=arguments.success_bonus,
        failure_penalty=arguments.failure_penalty,
        incompletion_penalty=arguments.incompletion_penalty,
        hours_weight=arguments.hours_weight,
        hours_excess_penalty=arguments.hours_excess_penalty,
        hours_excess_margin=arguments.hours_excess_margin,
        wait_cost=arguments.wait_cost,
    )
    policy_config = GeneralistPolicyConfig(
        hidden_dim=arguments.hidden_dim,
        encoder_layers=arguments.encoder_layers,
        action_head_layers=arguments.action_head_layers,
        nonlinear_edge_messages=arguments.nonlinear_edge_messages,
        charger_budget=arguments.charger_budget,
        fleet_assignment=arguments.fleet_assignment,
        plan_conditioned=arguments.plan_conditioned,
        charge_plan=arguments.charge_plan,
        critic_heads=arguments.critic_heads,
        actor_heads=arguments.actor_heads,
        customer_level=tuple(arguments.customer_level),
        plan_default=arguments.plan_default,
        plan_margin_init=arguments.plan_margin_init if arguments.plan_default else 4.0,
        long_wait_hours=arguments.long_wait_hours,
    )
    ppo_config = PPOConfig(
        gate_learning_rate=arguments.gate_learning_rate,
        critic_learning_rate=arguments.critic_learning_rate,
        critic_warmup_updates=arguments.critic_warmup_updates,
        deviation_penalty=arguments.deviation_penalty,
        advantage_by_problem=arguments.advantage_by_problem,
        policy_gradient_weight=arguments.policy_gradient_weight,
        group_size=arguments.group_size,
        advantage_mode=arguments.advantage_mode,
        rollout_on_cpu=arguments.rollout_on_cpu,
        step_together=arguments.step_together,
        accumulate_minibatches=arguments.accumulate_minibatches,
        total_timesteps=arguments.total_timesteps,
        num_envs=arguments.num_envs,
        rollout_steps=arguments.rollout_steps,
        epochs=arguments.epochs,
        minibatch_size=arguments.minibatch_size,
        learning_rate=arguments.learning_rate,
        entropy_coefficient=arguments.entropy_coefficient,
        gamma=arguments.gamma,
        gae_lambda=arguments.gae_lambda,
        target_kl=arguments.target_kl,
        schedule_timesteps=arguments.schedule_timesteps,
        seed=arguments.seed,
    )
    train_seeds = split_seeds("train", arguments.train_scenarios)
    validation_seeds = split_seeds("validation", arguments.validation_scenarios)
    # Every worker process is forked here, before the policy touches CUDA:
    # demonstration and DAgger replays, validation workers, then the trainer's
    # rollout workers (which also hold the DAgger sub-environments).
    retained = imitation is not None and (imitation.bc_coefficient > 0 or imitation.bc_coefficient_final > 0)
    demonstrations, sources = None, {}
    if arguments.bc_episodes > 0 and (not arguments.resume or retained):
        episodes, sources = demonstration_episodes(
            training_problems, [train_seeds] * len(training_problems), arguments.bc_episodes,
            demonstrations=arguments.demonstrations, references=references,
            max_decisions=arguments.bc_max_decisions_per_problem,
            customer_problems=customer_level_problems(training_problems, arguments.customer_level),
        )
        replay_started = time.perf_counter()
        # The teacher never waits long: its demonstrations are replayed in the view without the long wait
        # (the same store) and widened when the imitation term scores them (amendment 61).
        demonstration_spec = replace(policy_config.observation_spec, long_wait_hours=0.0)
        if arguments.demonstration_store:
            demonstrations = load_or_replay_store(
                arguments.demonstration_store, training_problems, demonstration_spec, episodes,
                workers=arguments.rollout_workers,
            )
            where = f" (store {demonstrations[0].directory})"
        else:
            demonstrations = replay_demonstrations(
                training_problems, demonstration_spec, episodes, workers=arguments.rollout_workers,
            )
            where = " (in memory)"
        print(f"behaviour cloning on {demonstrations[2]['kept']}/{demonstrations[2]['steps']} demonstrated decisions; "
              f"outside the candidate set: {demonstrations[2]['misses']}{where} "
              f"[{time.perf_counter() - replay_started:.0f}s; {memory_report()}]", flush=True)
        for name, source in sources.items():
            print(f"  {name}: {source['used']} episodes ({source['decisions']} decisions) from {source['source']}", flush=True)
        if arguments.build_demonstration_store_only:
            print(f"demonstration store ready: {demonstrations[0].directory}", flush=True)
            return
    elif arguments.build_demonstration_store_only:
        raise SystemExit("--build-demonstration-store-only needs --bc-episodes > 0 and --demonstration-store")
    dagger_replay = None
    seeded_archive, seeded_replay = [], None
    if arguments.imitation_archive_from and not arguments.resume:
        if imitation is None:
            raise SystemExit("--imitation-archive-from needs the imitation term (--bc-coefficient)")
        seeded_archive = trainable_archive(peek_imitation_state(arguments.imitation_archive_from), training_problems)
        if seeded_archive:
            seeded_replay = replay_dagger_archive(
                training_problems, policy_config.observation_spec, seeded_archive, workers=arguments.rollout_workers,
            )
        print(f"seeded {sum(len(labels) for _, labels in seeded_replay or [])} DAgger states from "
              f"{len(seeded_archive)} episodes of {arguments.imitation_archive_from}", flush=True)
    if arguments.resume and imitation is not None:
        archive = trainable_archive(peek_imitation_state(arguments.resume), training_problems)
        if archive:
            dagger_replay = replay_dagger_archive(
                training_problems, policy_config.observation_spec, archive, workers=arguments.rollout_workers,
            )
            print(f"rebuilt {sum(len(labels) for _, labels in dagger_replay)} DAgger states "
                  f"from {len(archive)} archived episodes", flush=True)
    slot_costs = json.loads(Path(arguments.slot_costs).read_text()) if arguments.slot_costs else None
    baseline = None
    if arguments.planner_baseline:
        baseline = planner_baseline(arguments.planner_baseline, training_problems, reward_references, reward)
        covered = {name: len(set(scores) & set(train_seeds)) for name, scores in baseline.items()}
        short = {name: count for name, count in covered.items() if count < len(train_seeds)}
        if short:
            raise SystemExit(f"--planner-baseline lacks train seeds (of {len(train_seeds)}): {short}")
        print(f"planner baseline: {len(train_seeds)} train seeds per problem from {arguments.planner_baseline}; "
              f"mean planner score {sum(sum(s.values()) / len(s) for s in baseline.values()) / len(baseline):.3f}", flush=True)
    validation_envs = evaluation_envs(
        scored_problems, [validation_seeds] * len(scored_problems), policy_config.observation_spec, reward,
        reward_references,
        workers=arguments.rollout_workers, costs=slot_costs,
    )
    trainer = GeneralistPPO(
        policy_config,
        ppo_config,
        training_problems,
        reward_references,
        reward,
        [train_seeds] * len(training_problems),
        device=arguments.device,
        rollout_workers=arguments.rollout_workers,
        imitation=imitation,
        pair_budget=arguments.pair_budget,
        slot_costs=slot_costs,
        baseline=baseline,
    )
    print(f"workers forked [{memory_report()}]", flush=True)
    if arguments.freeze_encoder:
        trainer.freeze(arguments.train_classes)
        print(f"frozen: everything but the heads of {list(trainer.frozen_classes)} "
              f"({sum(p.numel() for p in trainer._parameters)} trainable weights)", flush=True)
    if seeded_archive:
        trainer.imitation_data.restore(seeded_archive, seeded_replay)
    if arguments.init_from and not arguments.resume:
        source = GeneralistActorCritic.load(arguments.init_from, prefix=arguments.init_prefix)
        theirs, ours = asdict(source.config), asdict(policy_config)
        # The critic and actor layouts may widen at a warm start (a shared critic seeds the family or class
        # heads, a shared action head every class head) and a plan margin may be added (its head starts at
        # --plan-margin-init); nothing else may. ``adopt`` refuses a narrowing.
        widen = {"critic_heads", "actor_heads", "plan_default", "plan_margin_init"}
        if {key for key in ours if theirs.get(key) != ours[key]} - widen:
            raise SystemExit(f"{arguments.init_from} has a different policy configuration")
        trainer.policy.adopt(source.state_dict())
        print(f"initialised weights from {arguments.init_from} ({arguments.init_prefix})", flush=True)

    run_record = {
        "run_name": run_name,
        "arguments": vars(arguments),
        "problems": [asdict(problem) for problem in problems],
        "train_problems": trained,
        "policy_config": asdict(policy_config),
        "ppo_config": asdict(ppo_config),
        "reward": asdict(reward),
        "validation_seeds": validation_seeds,
        **({"imitation": asdict(imitation), "demonstration_sources": sources} if imitation is not None else {}),
    }
    (destination / "run_config.json").write_text(json.dumps(run_record, indent=2, default=str))

    validation_history: list[dict] = []
    pretrain_validation: list[dict] = []  # the rounds of the imitation stage before PPO (score_validation)
    best_score = float("-inf")
    rescore_update0 = False
    if arguments.resume:
        restored = trainer.load_training(arguments.resume, dagger_replay=dagger_replay,
                                         allow_reward_change=arguments.resume_with_new_reward,
                                         allow_long_wait=arguments.resume_with_long_wait)
        validation_history = restored.get("validation_history", [])
        best_score = float(restored.get("best_score", best_score))
        if trainer.reward_changed_on_resume is not None or trainer.long_wait_added_on_resume:
            # A fork with its own objective or actions: the restored scores are another policy's or reward's.
            validation_history, best_score, rescore_update0 = [], float("-inf"), True
            if trainer.reward_changed_on_resume is not None:
                run_record["forked_reward_from"] = trainer.reward_changed_on_resume
                print(f"forked with a new reward (was {trainer.reward_changed_on_resume}); update 0 is scored again",
                      flush=True)
            if trainer.long_wait_added_on_resume:
                run_record["forked_long_wait_hours"] = policy_config.long_wait_hours
                print(f"forked with a long wait of {policy_config.long_wait_hours} h; update 0 is scored again",
                      flush=True)
            (destination / "run_config.json").write_text(json.dumps(run_record, indent=2, default=str))
        print(f"resumed {trainer.total_steps} transitions", flush=True)
    frozen_digest = trainer.frozen_digest()
    if frozen_digest is not None:
        (destination / "frozen_digest.json").write_text(json.dumps(
            {"classes": list(trainer.frozen_classes), "digest": frozen_digest}, indent=2))
        print(f"frozen digest {frozen_digest[:16]}", flush=True)
    started = time.perf_counter()
    stop_requested = False
    # Rollout and update throughput only: the window restarts after each
    # callback, so validation and checkpoint time are excluded.
    window = {"steps": trainer.total_steps, "time": started}

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, request_stop)

    def checkpoint() -> None:
        if frozen_digest is not None and trainer.frozen_digest() != frozen_digest:
            raise RuntimeError("a frozen weight or input statistic changed during training")
        trainer.save_training(
            destination / "training.pt",
            {"best_score": best_score, "validation_history": validation_history},
        )
        (destination / "training_history.json").write_text(json.dumps(trainer.history, indent=2, sort_keys=True))

    def score_validation(update: int, dagger_round: int | None = None) -> None:
        """Score the greedy policy on the validation seeds. With ``dagger_round`` (a round of the imitation
        stage before PPO) the row goes to pretrain_validation.json and the weights to dagger_<round>; it
        never selects ``best``, which is chosen among the updates of the run."""
        nonlocal best_score
        began = time.perf_counter()
        rows = evaluate_policy_suite(
            trainer.policy, scored_problems, [validation_seeds] * len(scored_problems), reward_references, reward,
            device=trainer.device, envs=validation_envs, budget=trainer.budget, together=arguments.step_together,
        )
        summary = summarize_suite(rows, scored_names)
        # Held-out problems are reported but never select a checkpoint.
        summary["selection_score"] = sum(summary[name]["score"] for name in trained) / len(trained)
        summary.update(update=update, timesteps=trainer.total_steps, elapsed_seconds=time.perf_counter() - started,
                       validation_seconds=time.perf_counter() - began)
        if dagger_round is not None:
            summary["dagger_round"] = int(dagger_round)
            pretrain_validation.append(summary)
            (destination / "pretrain_validation.json").write_text(json.dumps(pretrain_validation, indent=2, sort_keys=True))
            trainer.save(destination, prefix=f"dagger_{dagger_round}")
        else:
            validation_history.append(summary)
            (destination / "validation_history.json").write_text(json.dumps(validation_history, indent=2, sort_keys=True))
            if summary["selection_score"] > best_score:
                best_score = summary["selection_score"]
                trainer.save(destination, prefix="best")
            if arguments.save_validation_checkpoints:
                trainer.save(destination, prefix=f"ckpt_{update}")
        print(
            f"[validation] {'round=' + str(dagger_round) + ' ' if dagger_round is not None else ''}update={update} steps={trainer.total_steps} "
            f"selection={summary['selection_score']:.3f} "
            + " ".join(
                f"{name}={summary[name]['score']:.2f}/{summary[name]['served_fraction']:.2f}"
                for name in scored_names
            )
            + f" [{summary['validation_seconds']:.0f}s; {memory_report()}]",
            flush=True,
        )

    def progress(record: dict) -> bool:
        # The record is the entry in trainer.history, so these reach training_history.json.
        now = time.perf_counter()
        # DAgger rounds are excluded too; they report their own seconds.
        busy = now - window["time"] - record.get("dagger/seconds", 0.0)
        record["decisions_per_second"] = (record["timesteps"] - window["steps"]) / max(busy, 1e-9)
        if trainer.device.type == "cuda":
            record["gpu_peak_gb"] = torch.cuda.max_memory_allocated(trainer.device) / 2**30
        if "dagger/round" in record:
            print_dagger(record)
        if record["update"] % 5 == 0 or record["update"] == 1 or "deviation_rate" in record:
            memory = f" gpu_peak={record['gpu_peak_gb']:.1f}GB" if "gpu_peak_gb" in record else ""
            imitation_ = (
                f" bc={record['bc_coefficient']:.3f}/{record.get('bc_loss', 0.0):.3f}" if "bc_coefficient" in record else ""
            )
            gate_ = ""
            if "deviation_rate" in record:
                gate_ = f" deviated={record['deviation_rate']:.4f}" + "".join(
                    f" {key.split('/')[1]}={record[key]:.3f}/m{record.get('margin/' + key.split('/')[1], float('nan')):.2f}"
                    for key in sorted(record) if key.startswith("deviation/")
                ) + (" [critic warm-up]" if record.get("critic_warmup") else "")
            print(
                f"upd {record['update']:4d}/{record['num_updates']} steps={record['timesteps']:9d} "
                f"train_score={record['train_score']:.3f} entropy={record['entropy']:.3f} "
                f"kl={record['approx_kl']:.4f}{imitation_}{gate_} {record['decisions_per_second']:.0f} dec/s{memory} "
                f"{record['elapsed_seconds']:.0f}s rollout={record.get('rollout_seconds', 0.0):.0f}s "
                f"optimize={record.get('optimize_seconds', 0.0):.0f}s {memory_report()}",
                flush=True,
            )
        stopping = stop_requested or (
            arguments.stop_after_timesteps is not None and trainer.total_steps >= arguments.stop_after_timesteps
        )
        if record["update"] % arguments.validate_every == 0 and not stop_requested:
            score_validation(record["update"])
        if stopping or record["update"] % arguments.checkpoint_every == 0:
            checkpoint()
        window.update(steps=trainer.total_steps, time=time.perf_counter())
        return stopping

    def print_epoch(record: dict) -> None:
        print(
            f"  bc epoch {record['epoch']}: loss={record['train_loss']:.4f} "
            f"holdout={record.get('holdout_loss', float('nan')):.4f} "
            f"acc={record.get('holdout_accuracy', float('nan')):.3f} {record.get('seconds', 0.0):.0f}s",
            flush=True,
        )

    try:
        pretrain_record: dict = {}
        if demonstrations is not None:
            observations, labels, coverage = demonstrations
            demonstrations = None
            if retained:
                trainer.set_demonstrations(observations, labels)
            if not arguments.resume:
                history = trainer.pretrain(
                    observations, labels, epochs=arguments.pretrain_epochs,
                    learning_rate=arguments.pretrain_learning_rate, progress=print_epoch,
                    observe=arguments.pretrain_epochs > 0, balance=arguments.bc_balance,
                )
                pretrain_record = {"coverage": coverage, "epochs": history}
                print(f"behaviour cloning done [{memory_report()}]", flush=True)
                if imitation is not None:
                    pretrain_record["sources"] = sources
            del observations, labels
        if not arguments.resume and trainer.envs.num_dagger and arguments.dagger_pretrain_rounds > 0:
            # Classic DAgger before PPO: collect with the current policy, then clone the aggregate.
            pretrain_record["dagger_rounds"] = []
            rounds = arguments.dagger_pretrain_rounds
            round_episodes = pretrain_episodes(arguments, problems)
            for number in range(1, rounds + 1):
                round_record = trainer.dagger_round(
                    beta=pretrain_beta(arguments, number), observe=True, episodes=round_episodes,
                )
                print_dagger(round_record)
                print(f"  dagger pretraining round {number}/{rounds} done [{memory_report()}]", flush=True)
                observations, labels = trainer.imitation_data.flat()
                round_record["epochs"] = trainer.pretrain(
                    observations, list(labels), epochs=arguments.dagger_pretrain_epochs,
                    learning_rate=arguments.dagger_pretrain_learning_rate or arguments.pretrain_learning_rate,
                    progress=print_epoch, observe=False, balance=arguments.bc_balance,
                )
                pretrain_record["dagger_rounds"].append(round_record)
                del observations, labels
                (destination / "pretrain_history.json").write_text(json.dumps(pretrain_record, indent=2, sort_keys=True))
                every = arguments.dagger_pretrain_validate_every
                if every > 0 and number % every == 0 and number < rounds:
                    score_validation(0, dagger_round=number)
        if pretrain_record:
            (destination / "pretrain_history.json").write_text(json.dumps(pretrain_record, indent=2, sort_keys=True))
            trainer.save(destination, prefix="pretrained")
            score_validation(0)
            checkpoint()
            # The complete state after pretraining, kept beside the rolling training.pt: a control run resumes
            # from a copy of it with its own flags (scripts/campaigns/generalist_graphppo.py fork).
            shutil.copy2(destination / "training.pt", destination / UPDATE0_CHECKPOINT)
        elif arguments.init_from and not arguments.resume:
            score_validation(0)  # the warm start, the baseline of the run
            checkpoint()
        elif rescore_update0:
            score_validation(0)  # the shared start, in this run's units
            checkpoint()
        window.update(steps=trainer.total_steps, time=time.perf_counter())
        trainer.learn(progress)
        checkpoint()
        validated = bool(validation_history) and validation_history[-1].get("update") == trainer.completed_updates
        if not stop_requested and not validated:
            # The last update is scored once: when it was a validation update its row is already there.
            score_validation(trainer.completed_updates)
            checkpoint()
        trainer.save(destination, prefix="final")
        _, fallbacks = trainer.envs.positions()
        run_record["reference_fallbacks"] = fallbacks
        (destination / "run_config.json").write_text(json.dumps(run_record, indent=2, sort_keys=True, default=str))
        print(f"done in {time.perf_counter() - started:.0f}s -> {destination}", flush=True)
    finally:
        trainer.close()
        validation_envs.close()


if __name__ == "__main__":
    main()
