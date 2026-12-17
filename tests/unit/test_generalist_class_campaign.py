"""The classes arm set of suite_v13: Stage I imitation, frozen per-class runs, holds, and the assembled weights."""

import json

import pytest
import torch
from test_generalist_campaign import _bks, _problems_dir

import scripts.campaigns.generalist_graphppo as campaign
from algo.generalist_policy import GeneralistActorCritic, GeneralistPolicyConfig


def _last(flags, name):
    """The value the trainer reads: argparse keeps a flag's last occurrence."""
    positions = [index for index, flag in enumerate(flags) if flag == name]
    assert positions, name
    return flags[positions[-1] + 1]


def _prepared(tmp_path, customer=True):
    directory, names = _problems_dir(tmp_path)  # sea_longhaul (plain), sea_longhaul_hos, sea_sameday
    bks = _bks(tmp_path, names, plans=True)
    if customer:
        (bks / "sea_longhaul" / "customer_demonstrations.json").write_text("[]")
    destination = tmp_path / "suite"
    campaign.prepare(destination, "classes", "full", 1, bks_from=bks, problems_dir=directory, schedule=998_400,
                     num_envs=3, train_seeds=512, customer_level=["lh_plain:R3"] if customer else None)
    return destination, {run["arm"]: run for run in campaign.read_manifest(destination)["runs"]}


def test_the_classes_arm_set_trains_one_imitation_stage_and_one_frozen_run_per_class(tmp_path) -> None:
    destination, runs = _prepared(tmp_path)
    assert list(runs) == ["cls_imitation", "cls_lh_plain", "cls_lh_hos", "cls_sameday", "cls_assembled"]
    imitation = runs["cls_imitation"]["flags"]
    assert _last(imitation, "--actor-heads") == "class" and _last(imitation, "--critic-heads") == "class"
    assert _last(imitation, "--bc-balance") == "class" and _last(imitation, "--long-wait-hours") == "2"
    assert _last(imitation, "--train-scenarios") == "256" and _last(imitation, "--dagger-pretrain-rounds") == "20"
    assert imitation[imitation.index("--customer-level") + 1] == "lh_plain:R3"
    experts = {flag.split("=", 1)[0]: flag.split(":")[-1] for flag in imitation if "=algo.generalist_experts:" in flag}
    assert experts == {"sea_longhaul": "longhaul_customer", "sea_longhaul_hos": "longhaul_cached",
                       "sea_sameday": "rolling_request"}
    for klass, problems in (("lh_plain", ["sea_longhaul"]), ("lh_hos", ["sea_longhaul_hos"]), ("sameday", ["sea_sameday"])):
        flags = runs[f"cls_{klass}"]["flags"]
        start = flags.index("--train-problems") + 1
        assert flags[start:start + len(problems)] == problems
        envs = int(_last(flags, "--num-envs"))
        assert envs % len(problems) == 0 and envs == 45
        assert int(_last(flags, "--schedule-timesteps")) == campaign.CLASS_UPDATES * envs * campaign.CLASS_ROLLOUT_STEPS
        assert _last(flags, "--train-classes") == klass and "--freeze-encoder" in flags
        assert _last(flags, "--pretrain-epochs") == "0" and _last(flags, "--dagger-pretrain-rounds") == "0"
        assert _last(flags, "--train-scenarios") == "512" and _last(flags, "--validation-problems") == "trained"
        assert _last(flags, "--init-from") == str(destination / "training" / "cls_imitation_s0")
        assert _last(flags, "--imitation-archive-from").endswith("cls_imitation_s0/training_update0.pt")
        named = {flag.split("=", 1)[0] for flag in flags if "=algo.generalist_experts:" in flag}
        assert named == set(problems)  # only its own problems' teachers
    sameday = runs["cls_sameday"]["flags"]
    assert _last(sameday, "--hours-excess-margin") == "0.03" and "--resume-with-new-reward" not in sameday
    assert "--hours-excess-penalty" not in runs["cls_lh_hos"]["flags"]
    assert runs["cls_assembled"].get("assembled") is True


def test_customer_level_problems_need_their_demonstrations(tmp_path) -> None:
    directory, names = _problems_dir(tmp_path)
    with pytest.raises(SystemExit, match="customer_demonstrations"):
        campaign.prepare(tmp_path / "suite", "classes", "full", 1, bks_from=_bks(tmp_path, names, plans=True),
                         problems_dir=directory, num_envs=3, customer_level=["lh_plain"])
    with pytest.raises(SystemExit, match="classes arm set"):
        campaign.arms_for("named", "full", 1, arms=["full"], problems=names, customer_level=("lh_plain",))


def test_class_runs_wait_for_the_imitation_stage_and_the_assembly_is_never_trained(tmp_path, capsys) -> None:
    destination, runs = _prepared(tmp_path)
    (destination / "references" / "summary.json").write_text("{}")
    capsys.readouterr()
    campaign.submit(destination, "train", 23_040, dry_run=True, arms=["cls_imitation"])
    assert "--array=0-0" in capsys.readouterr().out  # the imitation stage alone
    for run in runs.values():
        if run["arm"] == "cls_imitation":
            assert not campaign.awaiting_fork(destination, run)
        else:
            assert campaign.awaiting_fork(destination, run)
    source = destination / "training" / "cls_imitation_s0"
    source.mkdir(parents=True)
    (source / campaign.FORK_STATE).write_text("state after imitation")
    assert not campaign.awaiting_fork(destination, runs["cls_sameday"])
    assert campaign.awaiting_fork(destination, runs["cls_assembled"])
    index = list(runs).index("cls_assembled")
    with pytest.raises(SystemExit, match="assemble"):
        campaign.train(destination, index, 1, "cpu")


def test_assemble_takes_each_chosen_head_and_refuses_a_changed_encoder(tmp_path) -> None:
    destination, runs = _prepared(tmp_path)
    training = destination / "training"
    torch.manual_seed(0)
    config = GeneralistPolicyConfig(hidden_dim=16, encoder_layers=1, charger_budget=4, actor_heads="class",
                                    critic_heads="class")
    base = GeneralistActorCritic(config)
    base.save(training / "cls_imitation_s0", prefix="pretrained")
    for klass in ("lh_plain", "lh_hos", "sameday"):
        trained = GeneralistActorCritic(config)
        trained.load_state_dict(base.state_dict())
        with torch.no_grad():
            for parameter in [*trained.action_heads[klass].parameters(), *trained.value_heads[klass].parameters()]:
                parameter.add_(0.25)
            if klass == "sameday":
                trained.encoder.readout[0].bias.add_(1e-4)  # a run that broke its freeze
        trained.save(training / f"cls_{klass}_s0", prefix="final")
    with pytest.raises(SystemExit, match="keep frozen"):
        campaign.assemble(destination, 0, {"lh_plain": "rl", "lh_hos": "rl", "sameday": "rl"})
    with pytest.raises(SystemExit, match="every class"):
        campaign.assemble(destination, 0, {"lh_plain": "rl"})
    out = campaign.assemble(destination, 0, {"lh_plain": "rl", "lh_hos": "imitation", "sameday": "imitation"})
    assembled = GeneralistActorCritic.load(out, prefix="best").state_dict()
    plain = GeneralistActorCritic.load(training / "cls_lh_plain_s0", prefix="final").state_dict()
    for key, value in assembled.items():
        expected = plain[key] if key.startswith(("action_heads.lh_plain.", "value_heads.lh_plain.")) else base.state_dict()[key]
        assert torch.equal(value, expected), key
    record = json.loads((out / "assembly.json").read_text())
    assert record["heads"]["lh_hos"] == {"source": "imitation"} and record["heads"]["lh_plain"]["sha256"]


def test_an_imitation_only_class_gets_no_class_run(tmp_path) -> None:
    directory, names = _problems_dir(tmp_path)
    bks = _bks(tmp_path, names, plans=True)
    destination = tmp_path / "suite"
    campaign.prepare(destination, "classes", "full", 1, bks_from=bks, problems_dir=directory, num_envs=3,
                     imitation_only=["lh_hos"])
    manifest = campaign.read_manifest(destination)
    assert [run["arm"] for run in manifest["runs"]] == ["cls_imitation", "cls_lh_plain", "cls_sameday", "cls_assembled"]
    assert manifest["imitation_only_classes"] == ["lh_hos"]
    with pytest.raises(SystemExit, match="unknown classes"):
        campaign.class_arms(names, imitation_only=("lh_nothing",))


def test_add_arm_appends_a_variant_and_leaves_every_registered_run_alone(tmp_path) -> None:
    destination, runs = _prepared(tmp_path)
    before = campaign.read_manifest(destination)["runs"]
    added = campaign.add_arm(destination, "cls_sameday", "cls_sameday_wc5", [0], {"--wait-cost": ["0.05"]})
    after = campaign.read_manifest(destination)["runs"]
    assert added == ["cls_sameday_wc5_s0"] and after[: len(before)] == before  # indices and flags unchanged
    variant = after[-1]
    assert variant["arm"] == "cls_sameday_wc5" and variant["derived_from"] == "cls_sameday_s0"
    assert _last(variant["flags"], "--wait-cost") == "0.05"
    assert campaign.with_values(variant["flags"], {"--wait-cost": None}) == runs["cls_sameday"]["flags"]
    assert campaign.awaiting_fork(destination, variant)  # a class run: held until the imitation stage exists
    campaign.add_arm(destination, "cls_assembled", "cls_assembled2", [0], {})
    second = campaign.read_manifest(destination)["runs"][-1]
    assert second["assembled"] is True and campaign.awaiting_fork(destination, second)
    with pytest.raises(SystemExit, match="already has"):
        campaign.add_arm(destination, "cls_sameday", "cls_sameday_wc5", [0], {})
    with pytest.raises(SystemExit, match="must extend"):
        campaign.add_arm(destination, "cls_sameday", "cls_other", [0], {})
    with pytest.raises(SystemExit, match="no run for seeds"):
        campaign.add_arm(destination, "cls_sameday", "cls_sameday_x", [3], {})


def test_assemble_takes_a_named_variant_run_into_a_second_assembled_arm(tmp_path) -> None:
    destination, _ = _prepared(tmp_path)
    training = destination / "training"
    torch.manual_seed(0)
    config = GeneralistPolicyConfig(hidden_dim=16, encoder_layers=1, charger_budget=4, actor_heads="class",
                                    critic_heads="class")
    base = GeneralistActorCritic(config)
    base.save(training / "cls_imitation_s0", prefix="pretrained")
    heads = {}
    for name, shift in (("cls_lh_plain_s0", 0.25), ("cls_lh_plain_wc5_s0", -0.5), ("cls_sameday_s0", 0.125)):
        klass = "sameday" if "sameday" in name else "lh_plain"
        trained = GeneralistActorCritic(config)
        trained.load_state_dict(base.state_dict())
        with torch.no_grad():
            for parameter in [*trained.action_heads[klass].parameters(), *trained.value_heads[klass].parameters()]:
                parameter.add_(shift)
        trained.save(training / name, prefix="final")
        heads[name] = trained.state_dict()
    campaign.add_arm(destination, "cls_lh_plain", "cls_lh_plain_wc5", [0], {"--wait-cost": ["0.05"]})
    campaign.add_arm(destination, "cls_assembled", "cls_assembled2", [0], {})
    with pytest.raises(SystemExit, match="no run of class"):
        campaign.assemble(destination, 0, {"lh_plain": "cls_sameday", "lh_hos": "imitation", "sameday": "rl"}, "cls_assembled2")
    with pytest.raises(SystemExit, match="no assembled arm"):
        campaign.assemble(destination, 0, {"lh_plain": "rl", "lh_hos": "imitation", "sameday": "rl"}, "cls_lh_plain_wc5")
    first = campaign.assemble(destination, 0, {"lh_plain": "rl", "lh_hos": "imitation", "sameday": "imitation"})
    second = campaign.assemble(destination, 0, {"lh_plain": "cls_lh_plain_wc5", "lh_hos": "imitation", "sameday": "rl"},
                               "cls_assembled2")
    assert first.name == "cls_assembled_s0" and second.name == "cls_assembled2_s0"
    one = GeneralistActorCritic.load(first, prefix="best").state_dict()
    two = GeneralistActorCritic.load(second, prefix="best").state_dict()
    for key in two:
        if key.startswith(("action_heads.lh_plain.", "value_heads.lh_plain.")):
            assert torch.equal(two[key], heads["cls_lh_plain_wc5_s0"][key]) and torch.equal(one[key], heads["cls_lh_plain_s0"][key])
        elif key.startswith(("action_heads.sameday.", "value_heads.sameday.")):
            assert torch.equal(two[key], heads["cls_sameday_s0"][key]) and torch.equal(one[key], base.state_dict()[key])
        else:
            assert torch.equal(two[key], base.state_dict()[key]) and torch.equal(one[key], base.state_dict()[key]), key
    record = json.loads((second / "assembly.json").read_text())
    assert record["heads"]["lh_plain"]["arm"] == "cls_lh_plain_wc5" and record["heads"]["sameday"]["arm"] == "cls_sameday"
