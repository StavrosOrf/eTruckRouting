"""The generalist campaign freezes its problems, arms and shards, composes sbatch, and packs jobs."""

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from scripts.campaigns import generalist_graphppo as campaign


def _bks(tmp_path, names=campaign.PROBLEMS, plans: bool = False) -> Path:
    """A best-known-solutions directory with the files prepare requires (``plans``: the time-0 plan cache too)."""
    root = tmp_path / "bks"
    for name in names:
        (root / name).mkdir(parents=True)
        (root / name / "validation.json").write_text(json.dumps({"1000000000": {"best": {"hours": 1.0}}}))
        (root / name / "train_demonstrations.json").write_text("[]")
        (root / name / "summary.json").write_text("{}")
        for file in campaign.PLAN_FILES if plans else ():
            (root / name / file).write_text("{}")
    return root


def _problems_dir(tmp_path) -> tuple[Path, list[str]]:
    """Three tiny Seattle problems, two static (plain, hours of service) and one with same-day requests."""
    import yaml
    from generalist_harness import small_config

    directory = tmp_path / "problems"
    directory.mkdir()
    configs = {"sea_longhaul_hos": "hos", "sea_sameday": "same_day", "sea_longhaul": "static"}
    for name, component in configs.items():
        (directory / f"{name}.yaml").write_text(yaml.safe_dump(small_config(component), sort_keys=False))
    return directory, sorted(configs)


def test_prepare_freezes_problems_arms_bks_and_source(tmp_path) -> None:
    destination = tmp_path / "suite"
    bks = _bks(tmp_path)
    campaign.prepare(destination, "screen", "full", 3, bks_from=bks)
    manifest = campaign.read_manifest(destination)
    problems = json.loads((destination / "problems.json").read_text())
    assert [row["name"] for row in problems] == list(campaign.PROBLEMS)
    assert all((destination / "configs" / f"{row['name']}.yaml").exists() for row in problems)
    # The size probes are out of scope unless asked for.
    assert json.loads((destination / "probes.json").read_text()) == []
    assert not list((destination / "configs").glob("*_t5*")) and manifest["probes_enabled"] is False
    assert (destination / "source/algo/generalist_policy.py").exists()
    names = [run["name"] for run in manifest["runs"]]
    assert names[:7] == ["base_s0", "fleet_s0", "paired_s0", "full_s0", "full_bks_s0", "full_bks_retained_s0",
                         "full_dagger_s0"]
    assert len(manifest["runs"]) == 21
    # The BKS copy is frozen inside the campaign and every {bks} points at it.
    for name in campaign.PROBLEMS:
        assert (destination / "bks" / name / "validation.json").exists()
        assert (destination / "bks" / name / "summary.json").exists()
    assert manifest["bks"] == str(destination / "bks") and manifest["bks_from"] == str(bks)
    assert not any("{bks}" in flag for run in manifest["runs"] for flag in run["flags"])
    assert str(destination / "bks") in manifest["runs"][4]["flags"]
    assert "--demonstrations" not in manifest["runs"][3]["flags"]
    # Without --problems-dir and --train-seeds the suite and its seed counts are frozen as before.
    assert manifest["problems_dir"] == str(campaign.SUITE) and manifest["seeds"] == campaign.SEEDS
    assert manifest["common_flags"] == campaign.COMMON
    assert campaign.static_names(problems) == list(campaign.STATIC)
    with pytest.raises(FileExistsError):
        campaign.prepare(destination, "screen", "full", 3, bks_from=bks)


def test_prepare_takes_its_problems_from_a_directory(tmp_path, capsys) -> None:
    directory, names = _problems_dir(tmp_path)
    assert names == ["sea_longhaul", "sea_longhaul_hos", "sea_sameday"]
    destination = tmp_path / "broad"
    campaign.prepare(destination, "named", "full", 1, arms=["base"], problems_dir=directory, train_seeds=512)
    manifest = campaign.read_manifest(destination)
    problems = json.loads((destination / "problems.json").read_text())
    assert [row["name"] for row in problems] == names
    assert all(row["config"] == str(destination / "configs" / f"{row['name']}.yaml") for row in problems)
    assert all(Path(row["config"]).read_text() == (directory / f"{row['name']}.yaml").read_text() for row in problems)
    assert campaign.static_names(problems) == ["sea_longhaul", "sea_longhaul_hos"]
    assert manifest["problems_dir"] == str(directory) and manifest["bks"] is None
    # The train-seed count reaches the references (shards) and the trainer (--train-scenarios).
    assert manifest["seeds"] == {**campaign.SEEDS, "train": 512} and campaign.SEEDS["train"] == 2048
    flags = manifest["common_flags"]
    assert flags[flags.index("--train-scenarios") + 1] == "512" and "2048" not in flags
    tasks = campaign.reference_tasks(manifest)
    assert {name for name, _, _ in tasks} == set(names)
    assert sum(split == "train" for _, split, _ in tasks) == 3 * -(-512 // campaign.SHARD)
    assert "not a multiple of the 3 problems" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no \\*.yaml"):
        campaign.prepare(tmp_path / "empty", "named", "full", 1, arms=["base"], problems_dir=tmp_path / "nothing")
    with pytest.raises(SystemExit, match="--train-seeds"):
        campaign.prepare(tmp_path / "zero", "named", "full", 1, arms=["base"], problems_dir=directory, train_seeds=0)


def test_prepare_can_leave_problems_of_the_directory_out(tmp_path, capsys) -> None:
    directory, names = _problems_dir(tmp_path)
    destination = tmp_path / "narrow"
    campaign.prepare(destination, "named", "full", 1, arms=["base"], problems_dir=directory, train_seeds=8,
                     exclude=["sea_sameday"], num_envs=4)
    manifest = campaign.read_manifest(destination)
    problems = json.loads((destination / "problems.json").read_text())
    assert [row["name"] for row in problems] == ["sea_longhaul", "sea_longhaul_hos"]
    assert manifest["excluded"] == ["sea_sameday"] and not (destination / "configs" / "sea_sameday.yaml").exists()
    flags = manifest["common_flags"]
    assert flags[flags.index("--num-envs") + 1] == "4" and "not a multiple" not in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--num-envs"):
        campaign.prepare(tmp_path / "z", "named", "full", 1, arms=["base"], problems_dir=directory, num_envs=0)
    assert {name for name, _, _ in campaign.reference_tasks(manifest)} == {"sea_longhaul", "sea_longhaul_hos"}
    with pytest.raises(SystemExit, match="not in"):
        campaign.prepare(tmp_path / "x", "named", "full", 1, arms=["base"], problems_dir=directory, exclude=["nope"])
    with pytest.raises(SystemExit, match="leaves no problem"):
        campaign.prepare(tmp_path / "y", "named", "full", 1, arms=["base"], problems_dir=directory, exclude=names)


def test_the_campaign_problems_reach_the_experts_the_plan_check_and_the_arm_sets(tmp_path) -> None:
    directory, names = _problems_dir(tmp_path)
    static, dynamic = ["sea_longhaul", "sea_longhaul_hos"], ["sea_sameday"]
    bks = _bks(tmp_path, names)
    with pytest.raises(SystemExit, match="lacks best-known solutions"):
        campaign.prepare(tmp_path / "x", "named", "full", 1, arms=["full_dagger"], bks_from=_bks(tmp_path / "s", static),
                         problems_dir=directory)
    # The plan cache is required for the campaign's static problems only.
    with pytest.raises(SystemExit, match=r"lacks \['sea_longhaul/plans_train.json"):
        campaign.prepare(tmp_path / "y", "named", "full", 1, arms=["full_dagger_plan"], bks_from=bks, problems_dir=directory)
    destination = tmp_path / "broad"
    campaign.prepare(destination, "named", "full", 1, arms=["full_dagger_plan"], bks_from=_bks(tmp_path / "p", names, plans=True),
                     problems_dir=directory)
    manifest = campaign.read_manifest(destination)
    (run,) = manifest["runs"]
    experts = run["flags"][run["flags"].index("--dagger-expert") + 1:][:4]
    assert experts == [
        "sea_longhaul=algo.generalist_experts:longhaul_plan", "sea_longhaul_hos=algo.generalist_experts:longhaul_plan",
        "sea_sameday=algo.generalist_experts:rolling_request", "--dagger-every",
    ]
    assert not any(flag in campaign.EXPERTS for flag in run["flags"])
    for name in names:
        assert (destination / "bks" / name / "validation.json").exists()
    # The suite's own recipes are untouched.
    (suite,) = campaign.arms_for("named", "full", 1, bks="/b", arms=["full_dagger_plan"])
    assert [flag for flag in suite["flags"] if "=algo.generalist_experts:" in flag] == campaign.EXPERTS
    lopo = campaign.arms_for("lopo", "full", 1, problems=names, dynamic=dynamic)
    assert [run["name"] for run in lopo] == [f"full_minus_{name}_s0" for name in names]
    assert lopo[0]["flags"][-2:] == ["sea_longhaul_hos", "sea_sameday"]
    specialists = campaign.arms_for("specialists", "base", 1, problems=names, dynamic=dynamic)
    assert [run["flags"][-1] for run in specialists] == names


def test_probes_are_written_only_on_request(tmp_path) -> None:
    destination = tmp_path / "suite"
    campaign.prepare(destination, "screen", "full", 1, bks_from=_bks(tmp_path), probes=True)
    probes = json.loads((destination / "probes.json").read_text())
    assert [row["name"] for row in probes] == list(campaign.PROBES)
    assert all((destination / "configs" / f"{row['name']}.yaml").exists() for row in probes)
    assert campaign.read_manifest(destination)["probes_enabled"] is True


def test_imitation_arms_need_best_known_solutions(tmp_path) -> None:
    with pytest.raises(SystemExit, match="needs best-known solutions"):
        campaign.prepare(tmp_path / "suite", "screen", "full", 1)
    assert not (tmp_path / "suite").exists()
    incomplete = tmp_path / "partial"
    (incomplete / "ca_sameday").mkdir(parents=True)
    with pytest.raises(SystemExit, match="lacks best-known solutions"):
        campaign.prepare(tmp_path / "suite", "screen", "full", 1, bks_from=incomplete)
    # The original arms need no BKS; a named set runs the listed recipes in order.
    campaign.prepare(tmp_path / "plain", "named", "full", 2, arms=["base", "full"])
    manifest = campaign.read_manifest(tmp_path / "plain")
    assert [run["name"] for run in manifest["runs"]] == ["base_s0", "full_s0", "base_s1", "full_s1"]
    assert manifest["arms"] == ["base", "full"] and manifest["bks"] is None
    with pytest.raises(SystemExit, match="needs --arms"):
        campaign.arms_for("named", "full", 1)
    with pytest.raises(SystemExit, match="unknown recipes"):
        campaign.arms_for("named", "full", 1, arms=["nope"])


def test_imitation_arms_override_the_common_flags(tmp_path) -> None:
    from scripts.training.train_generalist_ppo import build_argument_parser

    destination = tmp_path / "suite"
    campaign.prepare(destination, "screen", "full", 1, bks_from=_bks(tmp_path))
    manifest = campaign.read_manifest(destination)
    parser = build_argument_parser()
    parsed = {}
    for run in manifest["runs"]:
        # The trainer argv as train() composes it: common flags first, the arm's flags last.
        argv = ["--problems", manifest["problems"], "--references", str(destination / "references"),
                *manifest["common_flags"], "--total-timesteps", "5120", "--seed", str(run["seed"]), *run["flags"]]
        parsed[run["arm"]] = parser.parse_args(argv)
    assert parsed["full"].bc_episodes == 64 and parsed["full"].demonstrations is None
    for arm in ("full_bks", "full_bks_retained", "full_dagger"):
        arguments = parsed[arm]
        assert arguments.bc_episodes == 256 and arguments.demonstrations == str(destination / "bks")
        assert arguments.reward_references == str(destination / "bks") and arguments.reward_reference == "scenario"
        assert arguments.fleet_assignment
    assert parsed["full_bks"].bc_coefficient == 0.0 and parsed["full_bks"].dagger_expert == []
    assert parsed["full_bks_retained"].bc_coefficient == 0.1
    assert parsed["full_bks_retained"].bc_anneal_timesteps == 2_000_000 and parsed["full_bks_retained"].dagger_expert == []
    dagger = parsed["full_dagger"]
    assert dagger.bc_coefficient == 0.1 and len(dagger.dagger_expert) == 5 and dagger.dagger_pretrain_rounds == 2
    assert dagger.dagger_every == 10 and dagger.dagger_beta == 0.5 and dagger.dagger_beta_anneal_timesteps == 2_000_000
    assert all("=algo.generalist_experts:" in spec for spec in dagger.dagger_expert)


def test_the_anchored_broad_arms_differ_only_where_registered(tmp_path) -> None:
    from scripts.training.train_generalist_ppo import build_argument_parser

    directory, names = _problems_dir(tmp_path)
    destination = tmp_path / "suite"
    arms = ["broad_clone_anchor", "broad_clone_anchor_imitation", "broad_stage1_anchor"]
    campaign.prepare(
        destination, "named", "full", 2, bks_from=_bks(tmp_path, names, plans=True), arms=arms,
        problems_dir=directory, schedule=998_400, num_envs=6,
    )
    manifest = campaign.read_manifest(destination)
    parser = build_argument_parser()
    parsed = {}
    for run in manifest["runs"]:
        argv = ["--problems", manifest["problems"], "--references", str(destination / "references"),
                *manifest["common_flags"], "--total-timesteps", "998400", "--seed", str(run["seed"]), *run["flags"]]
        parsed[run["name"]] = vars(parser.parse_args(argv))
    main, control, staged = (parsed[f"{arm}_s1"] for arm in arms)
    # The anchored recipe: the imitation weight and the expert share held, a low learning rate and entropy bonus,
    # the deployed filters, no plan dropout, long rollouts, and the larger demonstration set.
    assert (main["bc_coefficient"], main["bc_coefficient_final"]) == (0.05, 0.05)
    assert (main["dagger_beta"], main["dagger_beta_final"], main["dagger_every"], main["dagger_episodes"]) == (0.3, 0.3, 3, 1)
    assert (main["learning_rate"], main["entropy_coefficient"], main["plan_dropout"]) == (1e-4, 1e-3, 0.0)
    assert (main["bc_episodes"], main["bc_max_decisions_per_problem"], main["pretrain_epochs"]) == (64, 30_000, 12)
    assert (main["dagger_pretrain_rounds"], main["dagger_pretrain_epochs"], main["dagger_max_states"]) == (2, 2, 80_000)
    assert (main["rollout_steps"], main["minibatch_size"], main["accumulate_minibatches"]) == (512, 256, 4)
    assert (main["validate_every"], main["validation_scenarios"], main["checkpoint_every"]) == (13, 16, 3)
    assert main["safety_mask"] and main["retire_guard"] and main["public_wake"] and main["advantage_by_problem"]
    assert main["critic_heads"] == "family" and main["save_validation_checkpoints"] and main["rollout_on_cpu"]
    assert main["policy_gradient_weight"] == 1.0 and main["init_from"] is None
    assert len(main["dagger_expert"]) == len(names)
    # The control differs by the surrogate's weight alone.
    assert {key for key in main if main[key] != control[key]} == {"policy_gradient_weight"}
    assert control["policy_gradient_weight"] == 0.0
    # The two-stage arm starts from suite_v6's best checkpoint of its seed and does not clone.
    assert {key for key in main if main[key] != staged[key]} == {"init_from", "pretrain_epochs", "dagger_pretrain_rounds"}
    assert staged["init_from"].endswith("suite_v6_stage1_best/broad_dagger_plan_charge_s1")
    assert (staged["pretrain_epochs"], staged["dagger_pretrain_rounds"]) == (0, 0)
    assert parsed["broad_stage1_anchor_s0"]["init_from"].endswith("broad_dagger_plan_charge_s0")


def test_fork_starts_the_control_from_its_main_runs_state_after_pretraining(tmp_path, capsys) -> None:
    directory, names = _problems_dir(tmp_path)
    destination = tmp_path / "suite"
    arms = ["broad_clone_anchor", "broad_clone_anchor_imitation"]
    campaign.prepare(
        destination, "named", "full", 2, bks_from=_bks(tmp_path, names, plans=True), arms=arms,
        problems_dir=directory, schedule=998_400, num_envs=6,
    )
    training = destination / "training"
    ready = training / "broad_clone_anchor_s0"
    ready.mkdir(parents=True)
    for name in (*campaign.FORK_FILES, *campaign.FORK_BEST):
        (ready / name).write_text(f"{name} of seed 0")
    (ready / "training.pt").write_text("the rolling checkpoint, already past update 0")
    (training / "broad_clone_anchor_s1").mkdir()  # seed 1 has not finished pretraining
    assert campaign.fork(destination, *arms) == ["broad_clone_anchor_imitation_s0"]
    control = training / "broad_clone_anchor_imitation_s0"
    # The control resumes from the state after pretraining, not from the main run's later checkpoint.
    assert (control / "training.pt").read_text() == "training_update0.pt of seed 0"
    assert (control / "best.pt").read_text() == "ckpt_0.pt of seed 0"
    assert (control / "pretrained.pt").read_text() == "pretrained.pt of seed 0"
    assert json.loads((control / "forked_from.json").read_text())["source"] == str(ready)
    assert not (training / "broad_clone_anchor_imitation_s1").exists()
    assert "broad_clone_anchor_s1 lacks" in capsys.readouterr().out
    # A second call leaves the forked run alone and takes the seed that has become ready.
    (control / "training.pt").write_text("the control's own progress")
    for name in (*campaign.FORK_FILES, *campaign.FORK_BEST):
        (training / "broad_clone_anchor_s1" / name).write_text(f"{name} of seed 1")
    assert campaign.fork(destination, *arms) == ["broad_clone_anchor_imitation_s1"]
    assert (control / "training.pt").read_text() == "the control's own progress"
    with pytest.raises(SystemExit, match="no runs"):
        campaign.fork(destination, "broad_clone_anchor", "full")



def test_submit_leaves_a_control_out_until_it_is_forked(tmp_path, capsys) -> None:
    directory, names = _problems_dir(tmp_path)
    destination = tmp_path / "suite"
    arms = ["broad_clone_anchor", "broad_clone_anchor_imitation"]
    campaign.prepare(
        destination, "named", "full", 2, bks_from=_bks(tmp_path, names, plans=True), arms=arms,
        problems_dir=directory, schedule=998_400, num_envs=6,
    )
    (destination / "references" / "summary.json").write_text("{}")
    capsys.readouterr()
    # Runs 0 and 2 are the main arm's; the controls 1 and 3 would clone on their own, so they wait.
    campaign.submit(destination, "train", 998_400, dry_run=True)
    output = capsys.readouterr().out
    assert "awaiting fork" in output and "broad_clone_anchor_imitation_s0, broad_clone_anchor_imitation_s1" in output
    assert output.strip().endswith(" 998400 1 0 2") and "--array=0-1%" in output
    with pytest.raises(SystemExit, match="awaits its fork"):
        campaign.submit(destination, "train", 998_400, dry_run=True, arms=["broad_clone_anchor_imitation"])
    # Once forked (a training.pt in its folder), a control is submitted like any other run.
    forked = destination / "training" / "broad_clone_anchor_imitation_s1"
    forked.mkdir(parents=True)
    (forked / "training.pt").write_text("state after pretraining")
    capsys.readouterr()
    campaign.submit(destination, "train", 998_400, dry_run=True, arms=["broad_clone_anchor_imitation"])
    assert capsys.readouterr().out.strip().endswith(" 998400 1 3")


def test_leave_one_problem_out_and_specialist_arms() -> None:
    lopo = campaign.arms_for("lopo", "full", 1)
    assert len(lopo) == len(campaign.PROBLEMS)
    for run, held in zip(lopo, campaign.PROBLEMS, strict=True):
        trained = run["flags"][run["flags"].index("--train-problems") + 1 :]
        assert held not in trained and len(trained) == len(campaign.PROBLEMS) - 1
        assert "--fleet-assignment" in run["flags"]
    specialists = campaign.arms_for("specialists", "base", 2)
    assert len(specialists) == 2 * len(campaign.PROBLEMS)
    assert all(run["flags"][-2] == "--train-problems" for run in specialists)


def test_reference_shards_cover_train_and_validation_only(tmp_path) -> None:
    destination = tmp_path / "suite"
    campaign.prepare(destination, "screen", "full", 1, bks_from=_bks(tmp_path))
    tasks = campaign.reference_tasks(campaign.read_manifest(destination))
    per_problem = -(-campaign.SEEDS["train"] // campaign.SHARD) + -(-campaign.SEEDS["validation"] // campaign.SHARD)
    assert len(tasks) == per_problem * len(campaign.PROBLEMS)
    assert {split for _, split, _ in tasks} == {"train", "validation"}


def test_submit_composes_the_array_from_the_manifest(tmp_path, capsys) -> None:
    destination = tmp_path / "suite"
    campaign.prepare(destination, "screen", "full", 1, bks_from=_bks(tmp_path))
    with pytest.raises(SystemExit, match="merge the references"):
        campaign.submit(destination, "train", 2_000_000, dry_run=True)
    (destination / "references" / "summary.json").write_text("{}")
    campaign.submit(destination, "train", 2_000_000, dry_run=True)
    command = capsys.readouterr().out.strip().splitlines()[-1]
    slurm = campaign.SLURM
    for part in (f"--partition={slurm['gpu_partition']}", f"--account={slurm['account']}", "--gpus-per-task=1",
                 f"--cpus-per-task={slurm['cpus_per_gpu']}", f"--mem-per-cpu={slurm['gpu_mem_per_cpu']}", "--array=0-6%20",
                 "--time=12:00:00", "generalist_graphppo_gpu.sbatch"):
        assert part in command
    # Unpacked: one run per array element; the arguments are budget, runs per GPU, then the groups.
    assert command.endswith(f"{destination} 2000000 1 0 1 2 3 4 5 6")


def test_submit_train_selects_the_runs_of_the_given_arms(tmp_path, capsys) -> None:
    destination = tmp_path / "suite"
    campaign.prepare(destination, "screen", "full", 2, bks_from=_bks(tmp_path))
    (destination / "references" / "summary.json").write_text("{}")
    campaign.submit(destination, "train", 8_000_000, dry_run=True, arms=["fleet", "full"])
    command = capsys.readouterr().out.strip().splitlines()[-1]
    assert "--array=0-3%20" in command and "--time=36:00:00" in command and command.endswith(" 8000000 1 1 3 8 10")
    assert "--mem-per-cpu=6500M" in command
    campaign.submit(destination, "train", 8_000_000, dry_run=True, arms=["fleet"], mem_per_cpu="13000M", time_limit=12)
    command = capsys.readouterr().out.strip().splitlines()[-1]
    assert "--mem-per-cpu=13000M" in command and "--time=12:00:00" in command and "6500M" not in command
    with pytest.raises(SystemExit, match="unknown arms"):
        campaign.submit(destination, "train", 8_000_000, dry_run=True, arms=["nope"])


def test_submit_demonstrations_is_one_cpu_stage_job_and_training_shares_the_store(tmp_path, capsys) -> None:
    destination = tmp_path / "suite"
    campaign.prepare(destination, "screen", "full", 1, bks_from=_bks(tmp_path))
    campaign.submit(destination, "demonstrations", None, dry_run=True)
    command = capsys.readouterr().out.strip().splitlines()[-1]
    assert "--array=0-0" in command and "--time=04:00:00" in command and "_demos" in command
    assert command.endswith(f"generalist_graphppo_cpu.sbatch {destination} demonstrations 0")
    manifest = campaign.read_manifest(destination)
    cloning = [index for index, run in enumerate(manifest["runs"]) if "--demonstrations" in run["flags"]]
    plain = [index for index, run in enumerate(manifest["runs"]) if "--demonstrations" not in run["flags"]]
    assert cloning and plain
    commands = []

    class Child:
        def poll(self):
            return 0

        def wait(self):
            return 0

        def send_signal(self, signal):
            pass

    monkeypatch_popen = lambda command, **kwargs: commands.append(command) or Child()  # noqa: E731
    import unittest.mock as mock

    with mock.patch.object(campaign.subprocess, "Popen", monkeypatch_popen):
        campaign.train(destination, cloning[0], 10, "cpu", build_store_only=True)
        campaign.train(destination, plain[0], 10, "cpu")
    assert "--demonstration-store" in commands[0] and "--build-demonstration-store-only" in commands[0]
    assert commands[0][commands[0].index("--demonstration-store") + 1] == str(destination / "demonstrations")
    assert "--demonstration-store" not in commands[1] and "--build-demonstration-store-only" not in commands[1]
    assert (destination / "logs" / "demonstrations.log").exists()
    # Measured slot costs in the campaign directory are handed to the trainer; without the file nothing is.
    assert all("--slot-costs" not in command for command in commands)
    (destination / campaign.SLOT_COSTS).write_text("{}")
    with mock.patch.object(campaign.subprocess, "Popen", monkeypatch_popen):
        campaign.train(destination, plain[0], 10, "cpu")
    assert commands[2][commands[2].index("--slot-costs") + 1] == str(destination / campaign.SLOT_COSTS)


def test_submit_evaluate_composes_one_gpu_allocation(tmp_path, capsys) -> None:
    destination = tmp_path / "suite"
    campaign.prepare(destination, "screen", "full", 1, bks_from=_bks(tmp_path))
    with pytest.raises(SystemExit, match="--tag"):
        campaign.submit(destination, "evaluate", None, dry_run=True)
    with pytest.raises(SystemExit, match="unknown runs"):
        campaign.submit(destination, "evaluate", None, dry_run=True, tag="2M", runs=["nope_s0"])
    campaign.submit(destination, "evaluate", None, dry_run=True, split="validation", tag="2M", runs=["full_s0"])
    command = capsys.readouterr().out.strip().splitlines()[-1]
    slurm = campaign.SLURM
    for part in (f"--partition={slurm['gpu_partition']}", f"--cpus-per-task={slurm['cpus_per_gpu']}", "--gpus-per-task=1",
                 f"--mem-per-cpu={slurm['gpu_mem_per_cpu']}", "generalist_graphppo_eval.sbatch"):
        assert part in command
    assert command.endswith(f"{destination} validation 2M full_s0")
    assert "--array" not in command


def test_prepare_copies_merged_references_from_another_campaign(tmp_path) -> None:
    source = tmp_path / "references"
    source.mkdir()
    bks = _bks(tmp_path)
    with pytest.raises(SystemExit, match="lacks merged references"):
        campaign.prepare(tmp_path / "early", "screen", "full", 1, references_from=source, bks_from=bks)
    for name in ("summary", *campaign.PROBLEMS):
        (source / f"{name}.json").write_text(json.dumps({"name": name}))
    destination = tmp_path / "pilot"
    campaign.prepare(destination, "screen", "full", 1, references_from=source, bks_from=bks)
    for name in ("summary", *campaign.PROBLEMS):
        assert json.loads((destination / "references" / f"{name}.json").read_text()) == {"name": name}
    assert campaign.read_manifest(destination)["references_from"] == str(source)


def _row(problem: str, seed: int, served: int, hours: float) -> dict:
    return {
        "problem": problem, "seed": seed, "dynamic": False, "success": served == 30, "failed": False,
        "hours": hours, "completed_fraction": served / 30, "tasks": 30, "served": served,
        "late": 0, "lost": 0, "unserved": 30 - served,
    }


def test_evaluation_rows_and_reports_are_kept_per_tag(tmp_path) -> None:
    destination = tmp_path / "suite"
    campaign.prepare(destination, "screen", "full", 1, bks_from=_bks(tmp_path))
    folder = destination / "evaluation" / "validation"
    (folder / "baselines").mkdir(parents=True)
    (folder / "2M").mkdir()
    name = "tx_longhaul"
    campaign.write_json(folder / "baselines" / f"{name}__teacher.json", [_row(name, s, 30, 350.0) for s in (1, 2)])
    # Policy rows carry their score from evaluation; baseline scores are computed by the report.
    campaign.write_json(folder / "2M" / "full_s0.json", [{**_row(name, s, 30, 340.0), "score": 3.03} for s in (1, 2)])
    campaign.report(destination, "validation", "2M")
    text = (folder / "2M" / "report.md").read_text()
    assert "| full | 2 |" in text and "| baseline:teacher | 2 |" in text
    campaign.report(destination, "validation", "8M")
    text = (folder / "8M" / "report.md").read_text()
    assert "| full |" not in text and "| baseline:teacher | 2 |" in text
    assert not (folder / "report.md").exists()


def test_report_promotes_the_eligible_arms(tmp_path) -> None:
    destination = tmp_path / "suite"
    campaign.prepare(destination, "screen", "full", 2, bks_from=_bks(tmp_path))
    folder = destination / "evaluation" / "validation"
    (folder / "baselines").mkdir(parents=True)
    (folder / "2M").mkdir()
    for name in campaign.PROBLEMS:
        campaign.write_json(folder / "baselines" / f"{name}__teacher.json", [_row(name, s, 30, 350.0) for s in (1, 2)])

    def rows(served_by_problem: dict, score: float) -> list[dict]:
        return [{**_row(name, s, served_by_problem.get(name, 30), 340.0), "score": score}
                for name in campaign.PROBLEMS for s in (1, 2)]

    for seed in (0, 1):
        campaign.write_json(folder / "2M" / f"full_s{seed}.json", rows({}, 3.0))
        campaign.write_json(folder / "2M" / f"fleet_s{seed}.json", rows({}, 2.0 + seed))
        campaign.write_json(folder / "2M" / f"base_s{seed}.json", rows({"tx_longhaul": 28}, 4.0))
        campaign.write_json(folder / "2M" / f"paired_s{seed}.json",
                            [row for row in rows({}, 5.0) if row["problem"] != "pnw_longhaul_hos"])
    campaign.report(destination, "validation", "2M", promote_count=2)
    result = json.loads((folder / "2M" / "promotion.json").read_text())
    assert result["promoted"] == ["full", "fleet"]
    assert result["arms"]["base"]["eligible"] is False and "tx_longhaul: served" in result["arms"]["base"]["reasons"][0]
    assert result["arms"]["paired"]["eligible"] is False and "rows missing" in result["arms"]["paired"]["reasons"][0]
    assert result["arms"]["fleet"]["mean_score"] == pytest.approx(2.5) and result["arms"]["fleet"]["seeds"] == 2
    assert "full_bks" not in result["arms"] and result["teacher"]["tx_longhaul"]["served_fraction"] == 1.0
    text = (folder / "2M" / "report.md").read_text()
    assert "## Promotion" in text and "| full | 2 | 3.000 | yes |" in text


# ---------------------------------------------------------------------------
# Job packing
# ---------------------------------------------------------------------------


def _prepared(tmp_path, seeds: int = 3):
    destination = tmp_path / "suite"
    campaign.prepare(destination, "screen", "full", seeds, bks_from=_bks(tmp_path))
    (destination / "references" / "summary.json").write_text("{}")
    return destination


def _commands(capsys) -> list[str]:
    return [line for line in capsys.readouterr().out.strip().splitlines() if line.startswith("sbatch ")]


def test_packed_training_asks_for_one_node_with_k_gpus_and_k_cpu_shares(tmp_path, capsys) -> None:
    destination = _prepared(tmp_path)
    slurm = campaign.SLURM
    campaign.submit(destination, "train", 2_000_000, dry_run=True, pack=3)
    (command,) = _commands(capsys)
    for part in ("--nodes=1", "--ntasks=1", "--gpus-per-task=3", f"--cpus-per-task={3 * slurm['cpus_per_gpu']}",
                 f"--mem-per-cpu={slurm['gpu_mem_per_cpu']}", "--array=0-6%20", "--signal=B:USR1@300"):
        assert part in command.split()
    assert command.endswith(f"{destination} 2000000 1 0,1,2 3,4,5 6,7,8 9,10,11 12,13,14 15,16,17 18,19,20")
    # Two runs per GPU halve the GPUs, not the CPUs.
    campaign.submit(destination, "train", 2_000_000, dry_run=True, pack=7, runs_per_gpu=2)
    (command,) = _commands(capsys)
    assert "--gpus-per-task=4" in command and f"--cpus-per-task={7 * slurm['cpus_per_gpu']}" in command
    assert "--array=0-2%20" in command
    assert command.endswith(" 2000000 2 0,1,2,3,4,5,6 7,8,9,10,11,12,13 14,15,16,17,18,19,20")


def test_a_short_last_group_gets_its_own_smaller_array(tmp_path, capsys) -> None:
    destination = _prepared(tmp_path)
    campaign.submit(destination, "train", 2_000_000, dry_run=True, pack=5)
    full, short = _commands(capsys)
    assert "--gpus-per-task=5" in full and "--array=0-3%20" in full
    assert full.endswith(" 0,1,2,3,4 5,6,7,8,9 10,11,12,13,14 15,16,17,18,19")
    assert "--gpus-per-task=1" in short and "--array=0-0%20" in short and short.endswith(" 20")
    assert "--cpus-per-task=18" in short


def test_packing_groups_only_unfinished_runs(tmp_path, capsys, monkeypatch) -> None:
    destination = _prepared(tmp_path)
    finished = {"base_s0", "paired_s0", "full_s1"}
    monkeypatch.setattr(campaign, "completed_run", lambda directory, run, budget: run["name"] in finished)
    campaign.submit(destination, "train", 2_000_000, dry_run=True, pack=3, arms=["base", "paired", "full"])
    (command,) = _commands(capsys)
    runs = campaign.read_manifest(destination)["runs"]
    pending = [index for index, run in enumerate(runs) if run["arm"] in {"base", "paired", "full"}
               and run["name"] not in finished]
    assert command.endswith(" 2000000 1 " + " ".join(
        ",".join(map(str, pending[start:start + 3])) for start in range(0, len(pending), 3)))


def test_pack_and_stride_groups() -> None:
    assert campaign.pack_groups([3, 4, 5, 6, 7], 2) == [[3, 4], [5, 6], [7]]
    groups = campaign.strided_groups(list(range(45)), 4)
    assert len(groups) == 4 and sorted(sum(groups, [])) == list(range(45))
    assert groups[0][:3] == [0, 4, 8]
    assert campaign.strided_groups([1, 2], 5) == [[1], [2]]
    with pytest.raises(SystemExit):
        campaign.pack_groups([1], 0)


def test_cpu_slices_are_disjoint_contiguous_and_cover_the_allocation() -> None:
    cpus = [*range(16, 32), *range(48, 64)]
    slices = campaign.cpu_slices(set(cpus), 2)
    assert slices == [list(range(16, 32)), list(range(48, 64))]
    uneven = campaign.cpu_slices(range(10), 3)
    assert [len(part) for part in uneven] == [4, 3, 3] and sum(uneven, []) == list(range(10))
    with pytest.raises(SystemExit, match="cannot give"):
        campaign.cpu_slices(range(8), 3)
    assert campaign.compact([0, 1, 2, 3, 7, 9, 10]) == "0-3,7,9-10"


def test_gpu_assignment_pins_each_run_or_shares_a_gpu() -> None:
    assert campaign.gpu_assignment(["2", "3"], 2, 1) == ["2", "3"]
    assert campaign.gpu_assignment(["0", "1"], 4, 2) == ["0", "0", "1", "1"]
    assert campaign.gpu_assignment(["0", "1"], 3, 2) == ["0", "0", "1"]
    assert campaign.gpu_assignment([], 2, 1) == [None, None]
    with pytest.raises(SystemExit, match="need 2 GPUs"):
        campaign.gpu_assignment(["0"], 2, 1)


def test_plan_pack_gives_each_unfinished_run_its_own_slice_and_gpu(tmp_path, monkeypatch) -> None:
    destination = _prepared(tmp_path, seeds=1)
    monkeypatch.setattr(campaign, "completed_run", lambda directory, run, budget: run["name"] == "fleet_s0")
    plan = campaign.plan_pack(destination, [0, 1, 2], 2_000_000, 1, range(48), ["0", "1", "2"])
    assert [item["name"] for item in plan] == ["base_s0", "paired_s0"]
    assert [item["gpu"] for item in plan] == ["0", "1"]
    assert plan[0]["cpus"] == list(range(24)) and plan[1]["cpus"] == list(range(24, 48))
    command = plan[1]["command"]
    assert command[2:] == ["train", "--directory", str(destination), "--run", "2", "--budget", "2000000"]
    assert campaign.plan_pack(destination, [1], 2_000_000, 1, range(48), ["0"]) == []


_CHILD = r"""
import json, os, signal, sys, time
target = sys.argv[1]
def stop(signum, frame):
    json.dump({"cpus": sorted(os.sched_getaffinity(0)), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "signal": signum}, open(target, "w"))
    sys.exit(0)
signal.signal(signal.SIGUSR1, stop)
open(target + ".ready", "w").close()
for _ in range(600):
    time.sleep(0.1)
sys.exit(3)
"""


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="needs CPU affinity")
def test_supervise_pins_children_and_forwards_the_checkpoint_signal_to_all(tmp_path, monkeypatch) -> None:
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 2:
        pytest.skip("needs two CPUs")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    targets = [tmp_path / "a.json", tmp_path / "b.json"]
    plan = [
        {"name": name, "cpus": [cpu], "gpu": gpu, "command": [sys.executable, "-c", _CHILD, str(target)]}
        for name, cpu, gpu, target in zip(("a", "b"), cpus[:2], ("0", "1"), targets, strict=True)
    ]

    def interrupt() -> None:
        deadline = time.time() + 30
        while time.time() < deadline and not all(Path(f"{target}.ready").exists() for target in targets):
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGTERM)  # as at the time limit; children get USR1

    before = signal.getsignal(signal.SIGTERM)
    thread = threading.Thread(target=interrupt)
    thread.start()
    codes = campaign.supervise(plan)
    thread.join()
    assert codes == [0, 0]
    for target, cpu, gpu in zip(targets, cpus[:2], ("0", "1"), strict=True):
        record = json.loads(target.read_text())
        assert record == {"cpus": [cpu], "gpu": gpu, "signal": int(signal.SIGUSR1)}
    assert signal.getsignal(signal.SIGTERM) is before


def test_packed_references_split_pending_shards_over_gpu_shares(tmp_path, capsys) -> None:
    destination = tmp_path / "suite"
    campaign.prepare(destination, "screen", "full", 1, bks_from=_bks(tmp_path))
    manifest = campaign.read_manifest(destination)
    tasks = campaign.reference_tasks(manifest)
    campaign.submit(destination, "references", None, dry_run=True, pack=3)
    (command,) = _commands(capsys)
    slurm = campaign.SLURM
    # A CPU stage on a GPU partition still holds one GPU.
    for part in (f"--partition={slurm['cpu_partition']}", f"--cpus-per-task={slurm['cpu_node_cores']}",
                 f"--mem-per-cpu={slurm['cpu_mem_per_cpu']}", "--nodes=1", "--array=0-2%20",
                 f"--gpus-per-task={slurm['cpu_gpus']}"):
        assert part in command.split()
    assert "generalist_graphppo_cpu.sbatch" in command
    groups = [list(map(int, group.split(","))) for group in command.split(" references ")[1].split()]
    assert len(groups) == 3 and sorted(sum(groups, [])) == list(range(len(tasks)))
    # Finished shards are not resubmitted.
    shards = destination / "references" / "shards"
    shards.mkdir(parents=True)
    for name, split, shard in tasks[:40]:
        (shards / f"{name}_{split}_{shard:03d}.json").write_text("[]")
    campaign.submit(destination, "references", None, dry_run=True, pack=3, cpus=40)
    (command,) = _commands(capsys)
    assert "--cpus-per-task=40" in command and command.endswith(" references 40,43 41,44 42")
    for name, split, shard in tasks[40:]:
        (shards / f"{name}_{split}_{shard:03d}.json").write_text("[]")
    with pytest.raises(SystemExit, match="every reference shard exists"):
        campaign.submit(destination, "references", None, dry_run=True, pack=3)


def _fake_campaign(tmp_path) -> tuple:
    """A manifest whose interpreter records its arguments instead of running them."""
    source = tmp_path / "source"
    source.mkdir()
    record = tmp_path / "arguments.txt"
    fake = tmp_path / "python"
    fake.write_text(f"#!/bin/bash\necho \"$@\" > {record}\n")
    fake.chmod(0o755)
    directory = tmp_path / "campaign"
    (directory / "logs").mkdir(parents=True)
    (directory / "manifest.json").write_text(json.dumps({"python": str(fake), "source": str(source)}))
    return directory, record


@pytest.mark.parametrize("index, group", [("0", "0,1"), ("2", "4,5")])
def test_the_gpu_wrapper_trains_the_group_of_its_array_index(tmp_path, index, group) -> None:
    directory, record = _fake_campaign(tmp_path)
    environment = {**os.environ, "SLURM_ARRAY_TASK_ID": index, "SLURM_JOB_ID": "7", "PATH": "/usr/bin:/bin"}
    subprocess.run(
        ["bash", str(campaign.ROOT / "scripts/campaigns/generalist_graphppo_gpu.sbatch"),
         str(directory), "2000000", "2", "0,1", "2,3", "4,5"],
        env=environment, check=True, capture_output=True,
    )
    assert record.read_text().split() == [
        "scripts/campaigns/generalist_graphppo.py", "train-pack", "--directory", str(directory),
        "--runs", group, "--budget", "2000000", "--runs-per-gpu", "2",
    ]


def _twin_queue(tmp_path, listing: str, answers: bool = True) -> tuple:
    """Fake squeue and scancel: the queue is a file that scancel empties; ``answers`` False makes squeue fail."""
    tools = tmp_path / "bin"
    tools.mkdir()
    queue, cancelled = tmp_path / "queue.txt", tmp_path / "cancelled.txt"
    queue.write_text(listing)
    (tools / "squeue").write_text(f"#!/bin/bash\ncat {queue}\n" if answers else "#!/bin/bash\nexit 1\n")
    (tools / "scancel").write_text(f"#!/bin/bash\necho \"$@\" >> {cancelled}\n: > {queue}\n")
    for tool in tools.iterdir():
        tool.chmod(0o755)
    return tools, cancelled


@pytest.mark.parametrize("listing, answers, status, trains, cancels", [
    ("55_1 RUNNING\n55_2 PENDING\n", True, 0, False, False),   # the twin element trains: this one stops
    ("55_0 RUNNING\n55_1 PENDING\n", True, 0, True, True),     # the twin is taken out of the queue first
    ("55_0 RUNNING\n", True, 0, True, False),                  # no twin element queued
    ("", False, 1, False, False),                               # no answer from the scheduler: nothing starts
])
def test_only_one_element_of_a_twin_pair_trains(tmp_path, listing, answers, status, trains, cancels) -> None:
    directory, record = _fake_campaign(tmp_path)
    tools, cancelled = _twin_queue(tmp_path, listing, answers)
    environment = {
        **os.environ, "SLURM_ARRAY_TASK_ID": "1", "SLURM_JOB_ID": "7", "PATH": f"{tools}:/usr/bin:/bin",
        "EVRP_TWIN_ARRAY": "55", "EVRP_TWIN_POLL": "0", "USER": "tester",
    }
    result = subprocess.run(
        ["bash", str(campaign.ROOT / "scripts/campaigns/generalist_graphppo_gpu.sbatch"),
         str(directory), "2000000", "1", "0", "3"],
        env=environment, capture_output=True, text=True,
    )
    assert result.returncode == status, result.stderr
    assert record.exists() == trains and cancelled.exists() == cancels
    if cancels:
        assert cancelled.read_text().split() == ["55_1"]
    if trains:
        assert "--runs 3 " in record.read_text()


def _store_campaign(tmp_path, local) -> tuple:
    """A fake campaign whose demonstrations link into ``local`` and whose built store lies at demonstrations_shared."""
    directory, record = _fake_campaign(tmp_path)
    built = tmp_path / "built" / "fingerprint"
    built.mkdir(parents=True)
    (built / "meta.json").write_text("{}")
    (built / "shard_0000.bin").write_bytes(b"x" * 3000)
    (directory / "demonstrations_shared").symlink_to(tmp_path / "built")
    (directory / "demonstrations").symlink_to(local)
    return directory, record


@pytest.mark.skipif(not os.access("/dev/shm", os.W_OK), reason="needs a writable /dev/shm")
def test_the_gpu_wrapper_copies_the_store_into_job_memory_before_it_trains(tmp_path) -> None:
    local = Path("/dev/shm") / f"evrp_test_{os.getpid()}_{tmp_path.name}"
    directory, record = _store_campaign(tmp_path, local)
    wrapper = ["bash", str(campaign.ROOT / "scripts/campaigns/generalist_graphppo_gpu.sbatch"), str(directory), "2000000", "1", "0"]
    environment = {**os.environ, "SLURM_ARRAY_TASK_ID": "0", "SLURM_JOB_ID": "7", "PATH": "/usr/bin:/bin"}
    for name in ("SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_CPUS_ON_NODE"):
        environment.pop(name, None)
    try:
        # A job too small for the store beside the trainer does not start, and copies nothing.
        small = subprocess.run(wrapper, env={**environment, "SLURM_MEM_PER_CPU": "100", "SLURM_CPUS_ON_NODE": "16"},
                               capture_output=True, text=True)
        assert small.returncode == 1 and "need 90000 MB" in small.stderr
        assert not record.exists() and not local.exists()
        result = subprocess.run(wrapper, env={**environment, "SLURM_MEM_PER_NODE": "176000"}, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert "2 files, 3002 bytes" in result.stdout and record.exists()
        assert (local / "fingerprint" / "shard_0000.bin").read_bytes() == b"x" * 3000
        assert (local / "fingerprint" / "meta.json").read_text() == "{}"
    finally:
        shutil.rmtree(local, ignore_errors=True)


def test_the_gpu_wrapper_leaves_a_store_on_disk_alone(tmp_path) -> None:
    directory, record = _fake_campaign(tmp_path)
    (directory / "demonstrations").mkdir()
    (directory / "demonstrations_shared").mkdir()
    result = subprocess.run(
        ["bash", str(campaign.ROOT / "scripts/campaigns/generalist_graphppo_gpu.sbatch"), str(directory), "2000000", "1", "0"],
        env={**os.environ, "SLURM_ARRAY_TASK_ID": "0", "SLURM_JOB_ID": "7", "PATH": "/usr/bin:/bin"},
        capture_output=True, text=True,
    )
    assert result.returncode == 0 and record.exists() and "demonstration store" not in result.stdout


def test_submit_can_name_the_runs_to_train(tmp_path, capsys) -> None:
    destination = _prepared(tmp_path, seeds=2)
    names = [run["name"] for run in campaign.read_manifest(destination)["runs"]]
    campaign.submit(destination, "train", 2_000_000, dry_run=True, runs=[names[1]])
    (command,) = _commands(capsys)
    assert command.endswith(" 2000000 1 1") and "--array=0-0%" in command
    with pytest.raises(SystemExit, match="unknown runs"):
        campaign.submit(destination, "train", 2_000_000, dry_run=True, runs=["nobody_s9"])


def test_a_tag_can_freeze_fewer_seeds_per_problem() -> None:
    assert campaign.decision_from(False, None, count=64) == {"count": 64}
    assert campaign.decision_from(False, None, count=500, first=500) == {"count": 500, "first": 500}
    assert campaign.decision_from(False, None, count=64, first=0) == {"count": 64}
    settings = campaign.decision_from(True, 0.0, retire_guard=True, checkpoint="final", public_wake=True, count=64)
    assert settings == {
        "safety_mask": True, "safety_margin": 0.0, "retire_guard": True, "checkpoint": "final",
        "public_wake": True, "count": 64,
    }


def test_a_file_lock_is_held_by_one_process_at_a_time(tmp_path) -> None:
    lock = tmp_path / "file.lock"
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import sys, time; from pathlib import Path\n"
         "from scripts.campaigns import generalist_graphppo as campaign\n"
         "with campaign.file_lock(Path(sys.argv[1])) as held:\n"
         "    print('held' if held else 'refused', flush=True); time.sleep(60)\n", str(lock)],
        cwd=campaign.ROOT, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        with campaign.file_lock(lock, wait=False) as held:
            assert held is False
    finally:
        holder.kill()
        holder.wait()
    with campaign.file_lock(lock, wait=False) as held:  # released with the process
        assert held is True


def test_processes_asked_for_the_same_files_compute_each_once(tmp_path) -> None:
    script = (
        "import os, sys, time; from pathlib import Path\n"
        "from scripts.campaigns import generalist_graphppo as campaign\n"
        "folder = Path(sys.argv[1])\n"
        "targets = [folder / f'file_{index}.json' for index in range(6)]\n"
        "def compute(target):\n"
        "    with (folder / 'computed.txt').open('a') as log:\n"
        "        log.write(f'{target.name} {os.getpid()}\\n')\n"
        "    time.sleep(0.3)\n"
        "    target.write_text('done')\n"
        "campaign.shared_files(targets, lambda target: target.exists(), compute, poll=0.05)\n"
        "assert all(target.exists() for target in targets)\n"
    )
    workers = [subprocess.Popen([sys.executable, "-c", script, str(tmp_path)], cwd=campaign.ROOT) for _ in range(3)]
    assert [worker.wait(timeout=120) for worker in workers] == [0, 0, 0]
    computed = [line.split() for line in (tmp_path / "computed.txt").read_text().splitlines()]
    assert sorted(name for name, _ in computed) == [f"file_{index}.json" for index in range(6)]  # each once
    assert len({pid for _, pid in computed}) > 1  # the work was shared


def test_a_twin_array_must_queue_the_same_runs(tmp_path, capsys) -> None:
    destination = _prepared(tmp_path, seeds=1)
    with pytest.raises(SystemExit, match="no training submission"):
        campaign.submit(destination, "train", 2_000_000, dry_run=True, partition="gpu_h100", twin_of="55")
    capsys.readouterr()
    campaign.submit(destination, "train", 2_000_000, dry_run=True)
    groups = [[int(index)] for index in _commands(capsys)[0].split(" 2000000 1 ")[1].split()]
    row = {"stage": "train", "budget": 2_000_000, "tag": None, "job": "55", "groups": groups, "runs_per_gpu": 1, "command": []}
    (destination / "logs" / "submissions.jsonl").write_text(json.dumps(row) + "\n")
    campaign.submit(destination, "train", 2_000_000, dry_run=True, partition="gpu_h100", twin_of="55")
    (command,) = _commands(capsys)
    assert "--export=ALL,EVRP_TWIN_ARRAY=55" in command and "--partition=gpu_h100" in command
    # Another budget, or other runs, is not the same work.
    with pytest.raises(SystemExit, match="not the runs composed here"):
        campaign.submit(destination, "train", 4_000_000, dry_run=True, partition="gpu_h100", twin_of="55")
    with pytest.raises(SystemExit, match="train stage"):
        campaign.submit(destination, "evaluate", None, dry_run=True, tag="2M", twin_of="55")


def test_the_cpu_wrapper_runs_the_shards_of_its_array_index_on_all_cores(tmp_path) -> None:
    directory, record = _fake_campaign(tmp_path)
    environment = {**os.environ, "SLURM_ARRAY_TASK_ID": "1", "SLURM_CPUS_PER_TASK": "48", "PATH": "/usr/bin:/bin"}
    subprocess.run(
        ["bash", str(campaign.ROOT / "scripts/campaigns/generalist_graphppo_cpu.sbatch"),
         str(directory), "references", "0,3", "1,4", "2"],
        env=environment, check=True, capture_output=True,
    )
    assert record.read_text().split() == [
        "scripts/campaigns/generalist_graphppo.py", "references", "--directory", str(directory),
        "--tasks", "1,4", "--workers", "48",
    ]


def test_every_composed_command_fits_snellius(tmp_path, capsys) -> None:
    destination = _prepared(tmp_path)
    campaign.submit(destination, "references", None, dry_run=True, pack=2)
    campaign.submit(destination, "train", 2_000_000, dry_run=True, pack=3)
    campaign.submit(destination, "evaluate", None, dry_run=True, tag="2M")
    commands = _commands(capsys)
    assert len(commands) == 3
    for command in commands:
        options = {part.split("=")[0]: part.partition("=")[2] for part in command.split() if part.startswith("--")}
        assert options["--account"] == "tdsei17344" and options["--partition"] == "gpu_a100"
        # Every job on a GPU partition holds a GPU, the CPU stage included; the
        # site takes --mem-per-cpu and --gpus-per-task.
        assert int(options["--gpus-per-task"]) >= 1 and "--mem-per-cpu" in options
        assert "--mem" not in options and "--gpus" not in options and "--gres" not in options
        if "--array" in options:
            assert options["--array"].endswith("%20")


def test_an_overflow_partition_changes_the_cores_per_gpu(tmp_path, capsys) -> None:
    destination = _prepared(tmp_path, seeds=1)
    campaign.submit(destination, "train", 2_000_000, dry_run=True, pack=2, partition="gpu_h100")
    full, short = _commands(capsys)
    assert "--partition=gpu_h100" in full and "--cpus-per-task=32" in full and "--gpus-per-task=2" in full
    assert "--cpus-per-task=16" in short and "--gpus-per-task=1" in short
    campaign.submit(destination, "evaluate", None, dry_run=True, tag="2M", partition="gpu_mig")
    (command,) = _commands(capsys)
    assert "--partition=gpu_mig" in command and "--cpus-per-task=9" in command
    campaign.submit(destination, "evaluate", None, dry_run=True, tag="2M", partition="gpu_a100", cpus_per_gpu=12)
    (command,) = _commands(capsys)
    assert "--partition=gpu_a100" in command and "--cpus-per-task=12" in command
    with pytest.raises(SystemExit, match="neither"):
        campaign.submit(destination, "train", 2_000_000, dry_run=True, partition="rome")


def test_test_only_checks_each_command_without_submitting(tmp_path, monkeypatch, capsys) -> None:
    destination = _prepared(tmp_path, seeds=1)
    calls = []

    class Result:
        returncode, stdout, stderr = 0, "", "sbatch: Job 1 to start at 2026-10-22T18:00:00 using 18 processors\n"

    monkeypatch.setattr(campaign.subprocess, "run", lambda command, **kwargs: calls.append(command) or Result())
    monkeypatch.setattr(campaign.subprocess, "check_output", lambda *a, **k: pytest.fail("must not submit"))
    campaign.submit(destination, "train", 2_000_000, dry_run=False, test_only=True)
    assert len(calls) == 1 and calls[0][:3] == ["sbatch", "--parsable", "--test-only"]
    assert not (destination / "logs" / "submissions.jsonl").exists()
    assert "Job 1 to start" in capsys.readouterr().out


def test_reference_jobs_claim_shards_and_take_over_what_is_left(tmp_path, monkeypatch) -> None:
    destination = tmp_path / "suite"
    campaign.prepare(destination, "screen", "full", 1, bks_from=_bks(tmp_path))
    tasks = campaign.reference_tasks(campaign.read_manifest(destination))
    shards = destination / "references" / "shards"
    shards.mkdir(parents=True)

    def stem(task):
        name, split, shard = tasks[task]
        return shards / f"{name}_{split}_{shard:03d}"

    done = []

    def fake_run(directory, task, workers):
        assert stem(task).with_suffix(".claim").exists()
        stem(task).with_suffix(".json").write_text("[]")
        done.append(task)

    monkeypatch.setattr(campaign, "run_references", fake_run)
    for task in range(3, len(tasks)):
        if task not in (5, 7):
            stem(task).with_suffix(".json").write_text("[]")
    stem(7).with_suffix(".claim").write_text("other job")  # another job is on it
    campaign.reference_pack(destination, [2, 0], workers=4)
    # Own share first, then the unclaimed rest; the claimed shard is left alone.
    assert done == [2, 0, 1, 5]
    assert [path.name for path in shards.glob("*.claim")] == [stem(7).with_suffix(".claim").name]
    assert not stem(7).with_suffix(".json").exists()
    # A stale claim (its job died) is taken over.
    old = time.time() - 4000
    os.utime(stem(7).with_suffix(".claim"), (old, old))
    campaign.reference_pack(destination, [], workers=4)
    assert done[-1] == 7 and not any(shards.glob("*.claim"))
    # Without stealing, only the job's own share runs.
    stem(2).with_suffix(".json").unlink()
    stem(3).with_suffix(".json").unlink()
    campaign.reference_pack(destination, [3], workers=4, steal=False)
    assert done[-1] == 3 and not stem(2).with_suffix(".json").exists()


def test_a_failed_shard_stays_pending_and_the_pack_goes_on(tmp_path, monkeypatch) -> None:
    """suite_v6_refs: one uncertifiable seed killed whole 2-hour packs; now the shard is reported and skipped."""
    destination = tmp_path / "suite"
    campaign.prepare(destination, "screen", "full", 1, bks_from=_bks(tmp_path))
    tasks = campaign.reference_tasks(campaign.read_manifest(destination))
    shards = destination / "references" / "shards"
    shards.mkdir(parents=True)
    done = []

    def fake_run(directory, task, workers):
        if task == 1:
            raise ValueError("could not certify a solvable instance after 64 attempts")
        name, split, shard = tasks[task]
        (shards / f"{name}_{split}_{shard:03d}.json").write_text("[]")
        done.append(task)

    monkeypatch.setattr(campaign, "run_references", fake_run)
    with pytest.raises(SystemExit, match=r"shards failed.*task 1"):
        campaign.reference_pack(destination, [0, 1, 2], workers=4, steal=False)
    assert done == [0, 2]
    assert not any(shards.glob("*.claim"))
    assert campaign.pending_reference_tasks(destination, campaign.read_manifest(destination))[0] == 1


def test_submit_hands_a_dependency_to_sbatch(tmp_path, capsys) -> None:
    destination = tmp_path / "suite"
    campaign.prepare(destination, "screen", "full", 1, bks_from=_bks(tmp_path))
    campaign.submit(destination, "references", None, dry_run=True, pack=2, dependency="afterany:123")
    command = capsys.readouterr().out.strip().splitlines()[-1]
    assert "--dependency=afterany:123" in command
    campaign.submit(destination, "references", None, dry_run=True, pack=2)
    assert "--dependency" not in capsys.readouterr().out


def test_a_shard_claim_is_exclusive(tmp_path) -> None:
    claim = tmp_path / "x.claim"
    assert campaign.claim_shard(claim) and not campaign.claim_shard(claim)
    assert campaign.claim_shard(claim, stale_seconds=0)


def test_the_planner_free_arms_never_read_the_plan_and_differ_in_size_only(tmp_path) -> None:
    from scripts.training.train_generalist_ppo import build_argument_parser, pretrain_beta, pretrain_episodes

    directory, names = _problems_dir(tmp_path)
    destination = tmp_path / "suite"
    arms = ["broad_free", "broad_free_wide"]
    campaign.prepare(
        destination, "named", "full", 1, bks_from=_bks(tmp_path, names), arms=arms,
        problems_dir=directory, schedule=998_400, num_envs=6,
    )
    manifest = campaign.read_manifest(destination)
    parser = build_argument_parser()
    parsed = {}
    for run in manifest["runs"]:
        argv = ["--problems", manifest["problems"], "--references", str(destination / "references"),
                *manifest["common_flags"], "--total-timesteps", "998400", "--seed", str(run["seed"]), *run["flags"]]
        parsed[run["arm"]] = parser.parse_args(argv)
    base, wide = (vars(parsed[arm]) for arm in arms)
    # Nothing of the planner at decision time: no plan columns, no plan cache, no marked action, no guard that reads the plan.
    for name in ("plan_conditioned", "charge_plan", "plan_default", "retire_guard"):
        assert base[name] is False
    assert base["plan_cache"] is None and base["plan_dropout"] == 0.0
    assert base["safety_mask"] and base["safety_margin"] == 0.0 and base["public_wake"]
    # The planner teaches: demonstrations, then rounds of corrections on the learner's own states before PPO.
    assert base["demonstrations"] == str(destination / "bks") and base["bc_episodes"] == 32
    assert base["bc_max_decisions_per_problem"] == 15_000 and base["pretrain_epochs"] == 12
    assert len(base["dagger_expert"]) == len(names) and all("=algo.generalist_experts:" in spec for spec in base["dagger_expert"])
    # The teacher on the static problems starts from the cached full-budget plan; the policy never reads that cache.
    assert sorted(spec.split(":")[1] for spec in base["dagger_expert"]) == ["longhaul_cached", "longhaul_cached", "rolling_request"]
    assert base["expert_plan_cache"] == str(destination / "bks")
    assert (base["dagger_pretrain_rounds"], base["dagger_pretrain_epochs"], base["dagger_pretrain_validate_every"]) == (20, 1, 5)
    assert (base["dagger_pretrain_beta"], base["dagger_pretrain_beta_final"]) == (0.5, 0.1)
    assert pretrain_beta(parsed["broad_free"], 1) == 0.5 and pretrain_beta(parsed["broad_free"], 20) == pytest.approx(0.1)
    problems = [type("Problem", (), {"name": name})() for name in ("tx_longhaul_t8", "ca_sameday_t16", "tx_drayage_combined_t10")]
    assert pretrain_episodes(parsed["broad_free"], problems) == [4, 1, 2]
    assert base["dagger_max_states"] == 100_000 and base["dagger_envs_per_problem"] == 2
    # Then PPO with the imitation term held, corrections every three updates, the critic fitted first, and
    # the planner's score on the same seed as the baseline.
    assert (base["bc_coefficient"], base["bc_coefficient_final"]) == (0.1, 0.1)
    assert (base["dagger_every"], base["dagger_episodes"], base["dagger_beta"], base["dagger_beta_final"]) == (3, 1, 0.1, 0.1)
    assert (base["learning_rate"], base["entropy_coefficient"]) == (0.00005, 0.001)
    assert (base["critic_learning_rate"], base["critic_warmup_updates"]) == (0.001, 3)
    assert base["planner_baseline"] == str(destination / "bks") and base["advantage_by_problem"] and base["critic_heads"] == "family"
    assert (base["rollout_steps"], base["accumulate_minibatches"], base["validate_every"], base["checkpoint_every"]) == (512, 4, 13, 3)
    assert (base["hidden_dim"], base["encoder_layers"]) == (128, 3) and (wide["hidden_dim"], wide["encoder_layers"]) == (192, 4)
    assert {key for key in base if base[key] != wide[key]} == {"hidden_dim", "encoder_layers"}


def test_the_repaired_planner_free_arm_corrects_the_states_the_deployed_policy_reaches(tmp_path) -> None:
    from scripts.training.train_generalist_ppo import build_argument_parser, pretrain_beta, pretrain_episodes

    directory, names = _problems_dir(tmp_path)
    destination = tmp_path / "suite"
    arms = ["broad_free", "broad_free_own"]
    campaign.prepare(
        destination, "named", "full", 1, bks_from=_bks(tmp_path, names), arms=arms,
        problems_dir=directory, schedule=998_400, num_envs=6,
    )
    manifest = campaign.read_manifest(destination)
    parser = build_argument_parser()
    parsed = {}
    for run in manifest["runs"]:
        argv = ["--problems", manifest["problems"], "--references", str(destination / "references"),
                *manifest["common_flags"], "--total-timesteps", "998400", "--seed", str(run["seed"]), *run["flags"]]
        parsed[run["arm"]] = parser.parse_args(argv)
    base, own = (vars(parsed[arm]) for arm in arms)
    # In every correction round the learner takes its most likely action and the teacher only labels.
    assert own["dagger_deterministic"] and not base["dagger_deterministic"]
    assert pretrain_beta(parsed["broad_free_own"], 1) == 0.0 and pretrain_beta(parsed["broad_free_own"], 20) == 0.0
    assert (own["dagger_beta"], own["dagger_beta_final"]) == (0.0, 0.0)
    # Every problem plays the same four episodes a round, one in each of its four correction environments.
    problems = [type("Problem", (), {"name": name})() for name in ("tx_longhaul_t8", "ca_sameday_t16", "tx_drayage_combined_t10")]
    assert pretrain_episodes(parsed["broad_free_own"], problems) == [4, 4, 4]
    assert (own["dagger_envs_per_problem"], own["dagger_max_states"]) == (4, 150_000)
    # Nothing else differs from the pilot's recipe.
    assert {key for key in base if base[key] != own[key]} == {
        "dagger_deterministic", "dagger_pretrain_beta", "dagger_pretrain_beta_final", "dagger_beta", "dagger_beta_final",
        "dagger_pretrain_episodes_by", "dagger_envs_per_problem", "dagger_max_states",
    }


def test_flag_values_are_replaced_removed_or_added() -> None:
    flags = ["--a", "1", "--b", "x", "y", "--c"]
    assert campaign.with_values(flags, {"--b": None, "--a": ["2"], "--d": []}) == ["--a", "2", "--c", "--d"]
    assert campaign.with_values(flags, {}) == flags



def test_the_hours_aware_arms_are_broad_free_own_with_the_hours_flags_and_are_forked(tmp_path) -> None:
    from scripts.training.train_generalist_ppo import build_argument_parser

    directory, names = _problems_dir(tmp_path)
    destination = tmp_path / "suite"
    arms = ["broad_free_own", "broad_free_own_hinge", "broad_free_own_hweight"]
    campaign.prepare(
        destination, "named", "full", 1, bks_from=_bks(tmp_path, names), arms=arms,
        problems_dir=directory, schedule=998_400, num_envs=6,
    )
    manifest = campaign.read_manifest(destination)
    parser = build_argument_parser()
    parsed = {}
    for run in manifest["runs"]:
        argv = ["--problems", manifest["problems"], "--references", str(destination / "references"),
                *manifest["common_flags"], "--total-timesteps", "998400", "--seed", str(run["seed"]), *run["flags"]]
        parsed[run["arm"]] = vars(parser.parse_args(argv))
    own, hinge, weight = (parsed[arm] for arm in arms)
    assert {key for key in own if own[key] != hinge[key]} == {
        "hours_excess_penalty", "hours_excess_margin", "hours_excess_reference", "resume_with_new_reward",
    }
    assert (hinge["hours_excess_penalty"], hinge["hours_excess_margin"]) == (8.0, 0.03)
    assert hinge["hours_excess_reference"] == str(destination / "bks")
    assert {key for key in own if own[key] != weight[key]} == {"hours_weight", "resume_with_new_reward"}
    assert weight["hours_weight"] == 8.0
    # Neither arm clones on its own: each starts from broad_free_own's state after the imitation stage.
    assert campaign.FORKED_ARMS["broad_free_own_hinge"] == campaign.FORKED_ARMS["broad_free_own_hweight"] == "broad_free_own"
    run = next(run for run in manifest["runs"] if run["arm"] == "broad_free_own_hinge")
    assert campaign.awaiting_fork(destination, run)



def test_the_long_wait_arms_are_the_hinge_plus_the_long_wait_and_are_forked(tmp_path) -> None:
    """Amendment 61: the hinge at margins 0.03 and 0.045, plus the long wait and the wait cost, forked from broad_free_own."""
    from scripts.training.train_generalist_ppo import build_argument_parser

    directory, names = _problems_dir(tmp_path)
    destination = tmp_path / "suite"
    arms = ["broad_free_own", "broad_free_own_hinge_wait", "broad_free_own_hinge45_wait"]
    campaign.prepare(
        destination, "named", "full", 1, bks_from=_bks(tmp_path, names), arms=arms,
        problems_dir=directory, schedule=998_400, num_envs=6,
    )
    manifest = campaign.read_manifest(destination)
    parser = build_argument_parser()
    parsed = {}
    for run in manifest["runs"]:
        argv = ["--problems", manifest["problems"], "--references", str(destination / "references"),
                *manifest["common_flags"], "--total-timesteps", "998400", "--seed", str(run["seed"]), *run["flags"]]
        parsed[run["arm"]] = vars(parser.parse_args(argv))
    own, wait, wider = (parsed[arm] for arm in arms)
    changed = {"hours_excess_penalty", "hours_excess_margin", "hours_excess_reference", "resume_with_new_reward",
               "long_wait_hours", "wait_cost", "resume_with_long_wait"}
    assert {key for key in own if own[key] != wait[key]} == changed
    assert {key for key in own if own[key] != wider[key]} == changed
    assert {key for key in wait if wait[key] != wider[key]} == {"hours_excess_margin"}
    assert (wait["hours_excess_penalty"], wait["hours_excess_margin"], wider["hours_excess_margin"]) == (8.0, 0.03, 0.045)
    assert (wait["long_wait_hours"], wait["wait_cost"], wait["resume_with_long_wait"]) == (2.0, 0.01, True)
    assert campaign.FORKED_ARMS["broad_free_own_hinge_wait"] == campaign.FORKED_ARMS["broad_free_own_hinge45_wait"] == "broad_free_own"


def test_the_cost_only_control_is_the_wider_hinge_with_the_wait_cost_and_no_long_wait(tmp_path) -> None:
    """Amendment 63: broad_free_own_hinge45_cost differs from broad_free_own_hinge45_wait only by the long wait."""
    from scripts.training.train_generalist_ppo import build_argument_parser

    directory, names = _problems_dir(tmp_path)
    destination = tmp_path / "suite"
    arms = ["broad_free_own", "broad_free_own_hinge45_wait", "broad_free_own_hinge45_cost"]
    campaign.prepare(
        destination, "named", "full", 1, bks_from=_bks(tmp_path, names), arms=arms,
        problems_dir=directory, schedule=998_400, num_envs=6,
    )
    manifest = campaign.read_manifest(destination)
    parser = build_argument_parser()
    parsed = {}
    for run in manifest["runs"]:
        argv = ["--problems", manifest["problems"], "--references", str(destination / "references"),
                *manifest["common_flags"], "--total-timesteps", "998400", "--seed", str(run["seed"]), *run["flags"]]
        parsed[run["arm"]] = vars(parser.parse_args(argv))
    own, wait, cost = (parsed[arm] for arm in arms)
    assert {key for key in wait if wait[key] != cost[key]} == {"long_wait_hours", "resume_with_long_wait"}
    assert (cost["long_wait_hours"], cost["wait_cost"], cost["resume_with_long_wait"]) == (0.0, 0.01, False)
    assert {key for key in own if own[key] != cost[key]} == {
        "hours_excess_penalty", "hours_excess_margin", "hours_excess_reference", "resume_with_new_reward", "wait_cost"}
    assert cost["hours_excess_margin"] == 0.045
    assert campaign.FORKED_ARMS["broad_free_own_hinge45_cost"] == "broad_free_own"

def test_the_planner_baseline_freezes_train_and_validation_episodes(tmp_path) -> None:
    from scripts.evaluation.canonical_harness import split_seeds

    directory, names = _problems_dir(tmp_path)
    destination = tmp_path / "suite"
    campaign.prepare(destination, "named", "full", 1, bks_from=_bks(tmp_path, names), arms=["broad_free_own"],
                     problems_dir=directory, num_envs=6)
    manifest = campaign.read_manifest(destination)
    runs = tmp_path / "bank"
    for name in names:
        planner = "lh_plan" if campaign.is_static(str(directory / f"{name}.yaml")) else "rolling_request"
        (runs / name / "runs").mkdir(parents=True)
        for split in ("train", "validation"):
            seeds = split_seeds(split, int(manifest["seeds"][split]))
            rows = [{"seed": seed, "method": planner, "hours": 10.0 + i, "served": 1, "extra": 0} for i, seed in enumerate(seeds)]
            (runs / name / "runs" / f"{planner}__{split}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    campaign.write_planner_baseline(destination, runs)
    for name in names:
        validation = json.loads((destination / "bks" / name / campaign.PLANNER_VALIDATION).read_text())
        assert [row["seed"] for row in validation] == split_seeds("validation", int(manifest["seeds"]["validation"]))
        assert "extra" not in validation[0]
        assert (destination / "bks" / name / campaign.PLANNER_EPISODES).exists()
    with pytest.raises(FileExistsError):
        campaign.write_planner_baseline(destination, runs)
    # A validation seed missing from the bank is refused.
    other = tmp_path / "other"
    campaign.prepare(other, "named", "full", 1, bks_from=_bks(tmp_path / "x", names), arms=["broad_free_own"],
                     problems_dir=directory, num_envs=6)
    first = names[0]
    planner = "lh_plan" if campaign.is_static(str(directory / f"{first}.yaml")) else "rolling_request"
    path = runs / first / "runs" / f"{planner}__validation.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[1:]) + "\n")
    with pytest.raises(SystemExit, match="validation seeds"):
        campaign.write_planner_baseline(other, runs)
