"""``explain-family``: one joint plan and one run for a family of prompts (#7819)."""

import itertools
import json
import re
from types import SimpleNamespace as N

import pytest
from click.testing import CliRunner

from openinterpretability import explain as ex
from openinterpretability.explain.explain_family import (
    FamilyMeter,
    groups_of,
    joint_order,
    read_prompts,
)
from openinterpretability.planning.explanation_targets import Target
from tests.test_explain import PROMPT, TEXTS

OTHER = "h g f e"  # a second prompt for the toy model


def _scorer(helps: str, per: float = 0.5):
    """A prompt whose coverage is ``per`` for each kept unit that is in ``helps``."""
    return N(raw=lambda sets: [per * sum(u in helps for u in s) for s in sets])


def test_the_joint_order_puts_a_unit_that_helps_every_prompt_first():
    shared = N(target="s", units=["s"], gain=0.1)
    a, b = N(target="a", units=["a"], gain=0.4), N(target="b", units=["b"], gain=0.4)
    never = N(target="n", units=["n"], gain=0.2)
    plans = [N(experiments=[a, shared, never]), N(experiments=[b, shared])]
    order, plan = joint_order([_scorer("as"), _scorer("bs")], plans, 1.0)
    assert [e.target for e in order] == ["s", "a", "b", "n"]  # picks first, then the rest
    assert plan.reached == 2
    assert shared.gain == pytest.approx(1.0)  # its marginal gain, summed over the 2 prompts
    assert a.gain == pytest.approx(0.5) and never.gain == 0.2  # an unpicked one keeps its own


def test_the_joint_order_keeps_one_experiment_for_each_target():
    first, again = N(target="s", units=["s"], gain=0.1), N(target="s", units=["s"], gain=0.3)
    order, _ = joint_order([_scorer("s")], [N(experiments=[first]), N(experiments=[again])], 0.5)
    assert order == [first]


def test_groups_come_once_each_by_gain():
    low, high = N(target="L1/S1", gain=0.1), N(target="L2/S2", gain=0.3)
    plans = [N(groups=[low, high]), N(groups=[N(target="L2/S2", gain=0.9)])]
    assert [g.target for g in groups_of(plans)] == ["L2/S2", "L1/S1"]
    assert groups_of(plans)[0] is high  # the first prompt's, in first-seen order


def test_the_family_meter_gives_the_lowest_prompt_and_says_each():
    meter = FamilyMeter([lambda: 0.95, lambda: 0.6, lambda: 0.8])
    assert meter() == 0.6
    assert meter.shares == [0.95, 0.6, 0.8]
    assert meter.note == ", the lowest of 3 prompts: 95.0%, 60.0%, 80.0%"


def test_read_prompts_keeps_the_order_and_refuses_an_empty_file(tmp_path):
    f = tmp_path / "family.txt"
    f.write_text(" b \na\n\n b \n", encoding="utf-8")
    assert read_prompts(f) == [" b ", "a"]  # a prompt's spaces are part of it
    f.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="holds no prompt"):
        read_prompts(f)


def test_prepare_family_takes_the_joint_targets_the_union_of_standby_and_the_lowest_start(
    tmp_path, monkeypatch
):
    from openinterpretability.explain import explain_family

    unit_a, unit_b = (1, 2, "positive"), (1, 3, "positive")
    exp_a = N(entity="pole", units=[unit_a], target="L1/N2+", commands=[], gain=0.3)
    exp_b = N(entity="pole", units=[unit_b], target="L1/N3+", commands=[], gain=0.2)

    def found(coverage, exp, verified):
        order = [(unit_a, 1.0, "", False), (unit_b, 1.0, "", False), (verified, 1.0, "", True)]
        result = N(order=order, token_id=7, groups=[])
        return N(result=result, planned=N(experiments=[exp], groups=[]), groups=[],
                 coverage={"coverage": coverage})  # fmt: skip

    founds = [found(0.4, exp_a, (2, 1, "positive")), found(0.2, exp_b, (2, 5, "positive"))]
    asks = [N(model="m/x", prompt=p, position=-2) for p in ("p1", "p2")]
    kept = []

    def scorer(runner, means, prompt, token, position, explained):
        kept.append((prompt, position, explained))
        return _scorer("".join(str(u) for u in [unit_a, unit_b]))

    standby = {
        "p": [Target("m/x/L2/N1-positive", "m/x", 2, "", "L2/N1+")],
        "q": [Target("m/x/L2/N5-positive", "m/x", 2, "", "L2/N5+"),
              Target("m/x/L2/N1-positive", "m/x", 2, "", "L2/N1+")],
    }  # fmt: skip
    calls = iter(["p", "q"])

    def standby_targets(order, chosen, model, wiki_dir, labels):
        assert labels == ("labels", tmp_path, "m/x")  # read once, for the family's model
        assert wiki_dir == tmp_path and model == "m/x" and order is not None
        return standby[next(calls)]

    monkeypatch.setattr("openinterpretability.explain.explain_coverage.scorer", scorer)
    monkeypatch.setattr("openinterpretability.explain.registry_labels",
                        lambda wiki, model: ("labels", wiki, model))  # fmt: skip
    monkeypatch.setattr("openinterpretability.planning.explanation_targets.standby_targets",
                        standby_targets)  # fmt: skip
    monkeypatch.setattr("openinterpretability.explain.running.explain_run._meter",
                        lambda f, a, m, w: (a.prompt, w))  # fmt: skip
    joint = ([exp_b, exp_a], N(chosen=[exp_b], reached=1))
    monkeypatch.setattr(explain_family, "joint_order", lambda scorers, plans, target: joint)
    plan = explain_family.prepare_family(founds, asks, ("runner", "means"), tmp_path, 0.9)
    assert [t.label for t in plan.chosen] == ["L1/N3+", "L1/N2+"]  # the joint order
    assert [t.label for t in plan.standby] == ["L2/N1+", "L2/N5+"]  # each unit once
    assert plan.meter.meters == [("p1", tmp_path), ("p2", tmp_path)]
    assert plan.before == 0.2 and plan.target == 0.9
    assert kept == [("p1", -2, [(2, 1, "positive")]), ("p2", -2, [(2, 5, "positive")])]
    assert [t.reserve_gain for t in plan.chosen] == [None, None]  # no reserves asked for
    measured = []

    def rest_gains(scorers, plan, rest):
        measured.append((len(scorers), plan, [e.target for e in rest]))
        return [-0.25]

    monkeypatch.setattr("openinterpretability.explain.explain_joint.rest_gains", rest_gains)
    calls = itertools.cycle(["p", "q"])
    plan = explain_family.prepare_family(founds, asks, ("runner", "means"), tmp_path, 0.9,
                                         reserves=True)  # fmt: skip
    assert [(t.label, t.gain, t.reserve_gain) for t in plan.chosen] == [
        ("L1/N3+", 0.2, None),
        ("L1/N2+", 0.3, -0.25),
    ]  # only the unpicked one (#12924)
    assert measured == [(2, joint[1], ["L1/N2+"])]
    with pytest.raises(ValueError, match="zip"):  # one ask for each prompt's analysis
        explain_family.prepare_family(founds, asks[:1], ("runner", "means"), tmp_path, 0.9,
                                      scorers=["s1", "s2"])  # fmt: skip


def _plan_and_run(tmp_path, monkeypatch, run, chosen, code=0, issue=None):
    """Call ``_plan_and_run`` with each step mocked; return what each step got."""
    from openinterpretability.cli.runs import cli_explain_family

    seen: dict = {"steps": []}

    class Stages:
        def __init__(self, count):
            seen["stages"] = count

        def next(self, message):
            seen["steps"].append(message)

    def record(name, out):
        def call(*args, **kwargs):
            seen[name] = (args, kwargs)
            return out

        return call

    founds = [N(coverage={"coverage": 0.25}), N(coverage={"coverage": None})]
    patches = {
        "labinacan.progress.Stages": Stages,
        "openinterpretability.cli.runs.cli_explain_family._load_runner": record("runner", "R"),
        "openinterpretability.cli.runs.cli_explain_family._write_priorities": record("write", None),
        "openinterpretability.cli.runs.cli_explain._default_corpus": lambda: "default.jsonl",
        "openinterpretability.scans.evidence.read_corpus": record("corpus", (["t"], "other")),
        "openinterpretability.explain.unit_means": record("means", "M"),
        "openinterpretability.explain.explain_family.analyse_family": record(
            "analyse", (founds, "S")
        ),
        "openinterpretability.explain.explain_family.prepare_family": record(
            "prepare", N(chosen=chosen)
        ),
        "openinterpretability.explain.running.explain_confirm.estimate": record("estimate", "E"),
        "openinterpretability.explain.running.explain_confirm.warning": record("warning", "W"),
        "openinterpretability.explain.running.explain_confirm.confirm": record("confirm", None),
        "openinterpretability.explain.running.explain_run.run_plan": record(
            "run", (N(stopped="x"), code, N())
        ),
    }
    for name, value in patches.items():
        monkeypatch.setattr(name, value)
    seen["founds"] = founds
    cli_explain_family._plan_and_run(
        ["p1", "p2"], "m/x", -1, 0.9, run, ("p", "r", None), "j", None, 3, 4, "first", None,
        64, True, tmp_path, "cpu", "float32", issue, 5,
    )  # fmt: skip
    return seen


def test_plan_and_run_passes_each_option_to_its_step(tmp_path, monkeypatch, capsys):
    from openinterpretability.cli.runs.cli_explain import Ask

    seen = _plan_and_run(tmp_path, monkeypatch, 2, ["a", "b", "c"])
    assert seen["stages"] == 2 + 2 + 1 + 1
    assert "25.0%  p1\n0.0%  p2\n" in capsys.readouterr().out  # no coverage reads as 0
    assert seen["steps"] == [
        "Reading the corpus",
        "Measuring each unit's mean on the corpus, the attribution's baseline",
        "Planning the family's experiments jointly",
        "Running the joint plan's experiments",
    ]  # analyse_family, mocked, reports each prompt's step
    assert seen["runner"][0] == ("m/x", "cpu", "float32")
    assert seen["corpus"][0] == ("default.jsonl",)
    assert seen["means"][0] == ("R", "m/x", ["t"], 64)
    asks = [Ask("m/x", p, None, -1, 20, 8, 0.9, 10) for p in ("p1", "p2")]
    analysed = seen["analyse"][0]
    assert analysed[:4] == ("R", "M", asks, tmp_path) and analysed[5] == (["t"], 64)
    assert seen["prepare"][0][1:] == (asks, ("R", "M"), tmp_path, 0.9)
    assert seen["prepare"][1] == {"scorers": "S", "reserves": True}
    assert seen["warning"][0] == (2, 3, False, "E")  # the cap of 2, not the 3 targets
    assert seen["estimate"][0] == (tmp_path, "m/x") and seen["confirm"][0] == ("W", True)
    assert seen["run"][0] == (seen["founds"][0], asks[0], ("p", "r", None), 3, 2, tmp_path)
    assert "write" not in seen


def test_plan_and_run_with_no_cap_runs_every_target_and_exits_with_the_loops_code(
    tmp_path, monkeypatch
):
    with pytest.raises(SystemExit) as stop:
        _plan_and_run(tmp_path, monkeypatch, 0, ["a", "b", "c"], code=3)
    assert stop.value.code == 3


def test_plan_and_run_with_no_cap_warns_of_every_target(tmp_path, monkeypatch):
    seen = _plan_and_run(tmp_path, monkeypatch, 0, ["a", "b", "c"])
    assert seen["warning"][0][0] == 3 and seen["run"][0][4] == 0


def test_plan_and_run_without_run_prints_the_first_20_targets_and_writes_them(
    tmp_path, monkeypatch, capsys
):
    chosen = [N(label=f"L1/N{i}+", gain=0.1 if i else None) for i in range(21)]
    seen = _plan_and_run(tmp_path, monkeypatch, None, chosen, issue=7005)
    out = capsys.readouterr().out
    assert "  L1/N0+  (+0.000)\n  L1/N1+  (+0.100)\n" in out and "L1/N19+" in out
    assert "L1/N20+" not in out and "run" not in seen and "warning" not in seen
    assert seen["steps"][-1] == "Planning the family's experiments jointly"
    assert seen["stages"] == 2 + 2 + 1  # no stage for a run
    assert seen["write"][0] == (chosen, "m/x", 7005, 2, tmp_path, 5)
    seen = _plan_and_run(tmp_path, monkeypatch, None, chosen)
    assert "write" not in seen  # no --write-priorities


# The command, on the toy model.


def _args(toy_runner, tmp_path, monkeypatch, *extra):
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    monkeypatch.setattr("openinterpretability.cli.runs.cli_explain_family._load_runner",
                        lambda *a, **k: toy_runner)  # fmt: skip
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS))
    family = tmp_path / "family.txt"
    family.write_text(f"{PROMPT}\n{OTHER}\n")
    return ["explain-family", "--prompts", str(family), "--model", "toy", "--corpus",
            str(corpus), "--mean-tokens", "200", "--wiki-dir", str(tmp_path / "wiki"),
            "--target", "0.9", *extra]  # fmt: skip


def test_the_command_without_run_reports_each_prompt_and_the_joint_plan(
    toy_runner, tmp_path, monkeypatch
):
    from openinterpretability.cli import cli

    out = CliRunner().invoke(cli, _args(toy_runner, tmp_path, monkeypatch))
    assert out.exit_code == 0, out.output
    assert f"  {PROMPT}" in out.output and f"  {OTHER}" in out.output
    assert "The joint plan: " in out.output and "of 2 prompts to 90%." in out.output


def test_the_command_writes_the_joint_plan_to_the_priority_list(toy_runner, tmp_path, monkeypatch):
    from openinterpretability.cli import cli
    from openinterpretability.planning import priorities

    args = _args(toy_runner, tmp_path, monkeypatch, "--write-priorities", "7005")
    out = CliRunner().invoke(cli, args)
    assert out.exit_code == 0, out.output
    units = priorities.load(tmp_path / "priorities")
    assert units and {u.issue for u in units} == {7005}  # the toy plan has poles to write
    planned = int(re.search(r"The joint plan: (\d+) experiments", out.output)[1])
    assert len(units) <= planned and None not in {u.gain for u in units}  # no reserves
    assert [u.rank for u in units] == [10 * (i + 1) for i in range(len(units))]
    assert f"Wrote {len(units)} units to {tmp_path / 'priorities'}/, ranks 10 and up." in out.output


def test_the_command_writes_only_reserves_with_a_gain_that_is_not_negative(
    toy_runner, tmp_path, monkeypatch
):
    from openinterpretability.cli import cli
    from openinterpretability.explain import explain_joint
    from openinterpretability.planning import priorities

    seen = []
    real = explain_joint.rest_gains

    def rest_gains(scorers, plan, rest):
        gains = real(scorers, plan, rest)
        seen.extend(gains)
        return gains

    monkeypatch.setattr(explain_joint, "rest_gains", rest_gains)
    args = _args(toy_runner, tmp_path, monkeypatch, "--write-priorities", "7005", "--reserve", "99")
    out = CliRunner().invoke(cli, args)
    assert out.exit_code == 0, out.output
    reserves = [u for u in priorities.load(tmp_path / "priorities") if u.note.endswith("reserve")]
    assert seen  # the toy plan leaves units out, and each one is measured (#12924)
    assert [u.gain for u in reserves] == sorted((g for g in seen if g > -explain_joint.EPSILON),
                                                reverse=True)  # fmt: skip


@pytest.mark.parametrize("code", [0, 3])
def test_the_command_runs_the_joint_plan_until_every_prompt_is_there(
    toy_runner, tmp_path, monkeypatch, code
):
    from openinterpretability.cli import cli
    from openinterpretability.loops.experiment_loop import Finished

    seen = {}

    def run_loop(proposer, reviewer, plan_next, out=None, local=False, sessions=None,
                 worktree=None):  # fmt: skip
        seen["draws"] = plan_next
        with pytest.raises(Finished, match="reached the target"):
            plan_next(tmp_path / "wiki")
        return code  # 3: the loop's failures or a rate limit

    monkeypatch.setattr("openinterpretability.explain.running.explain_run._agents",
                        lambda agents, local: ("p", "r", None))  # fmt: skip
    monkeypatch.setattr("openinterpretability.cli.runs.cli_loop.run_loop", run_loop)
    monkeypatch.setattr("openinterpretability.explain.explain_family.FamilyMeter.__call__",
                        lambda self: 0.95)  # fmt: skip
    monkeypatch.setattr("openinterpretability.loops.experiment_loop.reset", lambda: None)
    out = CliRunner().invoke(cli, _args(toy_runner, tmp_path, monkeypatch, "--run", "--yes"))
    assert out.exit_code == code, out.output  # the loop's code is the command's
    draws = seen["draws"]
    assert isinstance(draws.meter, FamilyMeter) and len(draws.meter.meters) == 2
    assert draws.meter.shared is draws.shared  # one measure for every slot (#7873)
    assert draws.target == 0.9
    assert ("The run stopped: done" in out.output) == (code == 0)


@pytest.mark.parametrize(
    ("extra", "says"),
    [
        (["--run", "--record"], "--run and --record are separate steps"),
        (["--parallel", "2"], "--parallel takes --run alone"),
        (["--parallel", "2", "--run", "--record"], "--run and --record are separate steps"),
    ],
)
def test_the_command_refuses_options_that_cannot_go_together(
    toy_runner, tmp_path, monkeypatch, extra, says
):
    from openinterpretability.cli import cli

    out = CliRunner().invoke(cli, _args(toy_runner, tmp_path, monkeypatch, *extra))
    assert out.exit_code == 2 and says in out.output


def test_the_command_refuses_an_empty_family(tmp_path):
    from openinterpretability.cli import cli

    family = tmp_path / "family.txt"
    family.write_text("\n")
    out = CliRunner().invoke(cli, ["explain-family", "--prompts", str(family)])
    assert out.exit_code == 2 and "holds no prompt" in out.output


def test_record_writes_each_prompts_own_record_through_explain(tmp_path, monkeypatch):
    from openinterpretability.cli import cli

    calls = []
    monkeypatch.setattr("openinterpretability.cli.runs.cli_explain._explain",
                        lambda *a, **k: calls.append(a))  # fmt: skip
    family = tmp_path / "family.txt"
    family.write_text("one\ntwo\n")
    args = ["explain-family", "--prompts", str(family), "--model", "toy", "--record",
            "--no-land", "--target", "0.8", "--wiki-dir", str(tmp_path / "wiki"),
            "--device", "cpu", "--dtype", "float32"]  # fmt: skip
    out = CliRunner().invoke(cli, args)
    assert out.exit_code == 0, out.output
    assert [a[0] for a in calls] == ["one", "two"]
    # explain's own defaults, with no run, a record, no land, not --complete, and JSON out.
    assert calls[0][:21] == ("one", "toy", None, -1, 20, 8, None, 20_000, 0.8, 10, "mechanism",
                             None, None, "", "", "", 5, True, False, False, True)  # fmt: skip
    assert calls[0][21:] == (tmp_path / "wiki", "cpu", "float32")  # the registry and model
    assert "Recording prompt 2 of 2: two" in out.output


class _Prompt:
    """A prompt's meter whose explained units the test sets, and that counts its measures."""

    def __init__(self, share):
        self.units, self.share, self.measured = ["L1/N2"], share, 0

    def key(self):
        return list(self.units)

    def __call__(self):
        self.measured += 1
        return self.share


def test_a_measure_is_reused_until_a_prompts_explained_units_change():
    # #7873: every draw measured every prompt again, 283 s of a 290 s draw.
    a, b = _Prompt(0.6), _Prompt(0.8)
    meter = FamilyMeter([a, b])
    assert meter() == 0.6 and meter() == 0.6
    assert (a.measured, b.measured) == (1, 1) and meter.note.endswith("80.0%, reused")
    b.units.append("L2/H3")  # a record landed for the second prompt
    b.share = 0.5
    assert meter() == 0.5 and (a.measured, b.measured) == (2, 2)
    assert not meter.note.endswith("reused")


def test_a_meter_without_a_key_is_measured_every_time():
    calls = []
    meter = FamilyMeter([lambda: calls.append(1) or 0.7, _Prompt(0.9)])
    meter(), meter()
    assert len(calls) == 2 and meter.last is None


def test_two_slots_share_one_measure(tmp_path):
    from openinterpretability.explain.running.explain_slots import SharedDraws

    first, second = _Prompt(0.6), _Prompt(0.6)
    one = FamilyMeter([first], shared=SharedDraws(tmp_path, pid=1))
    two = FamilyMeter([second], shared=SharedDraws(tmp_path, pid=2))
    assert one() == 0.6 and two() == 0.6
    assert (first.measured, second.measured) == (1, 0)  # the second slot reads the first's
    assert two.note.endswith("reused") and two.last == ([["L1/N2"]], [0.6])
    second.units.append("L3/N4")
    second.share = 0.7
    assert two() == 0.7 and second.measured == 1  # a new key: measured again
    with SharedDraws(tmp_path, pid=3).locked() as state:
        assert state["measure"] == {"key": [["L1/N2", "L3/N4"]], "shares": [0.7]}


def test_each_prompt_meter_keys_on_its_explained_units(tmp_path, monkeypatch):
    from openinterpretability.planning import explanation_targets as et

    asked, done = [], {(2, 3, "head"), (1, 2, "positive")}
    monkeypatch.setattr(et, "explained_now", lambda *a: asked.append(a) or done)
    order, groups = [((1, 2, "positive"), 1.0, "", False)], ["g"]
    meter = et.ShareMeter("m", order, groups, tmp_path)
    assert meter.key() == ["(1, 2, 'positive')", "(2, 3, 'head')"]
    assert asked == [("m", order, groups, tmp_path)]


def test_explain_family_forwards_backend_options_and_reuses_scorers(
    toy_runner, tmp_path, monkeypatch
):
    from openinterpretability.cli import cli

    seen = {}

    def fake_run_plan(found, ask, agents, max_attempts, limit, wiki_dir, **kwargs):
        seen["agents"] = agents
        seen["judge"] = kwargs.get("judge")
        seen["batch"] = kwargs.get("batch")
        seen["rank"] = kwargs.get("rank")
        seen["max_total_attempts"] = kwargs.get("max_total_attempts")
        return N(stopped="done"), 0, N()

    monkeypatch.setattr("openinterpretability.explain.running.explain_run.run_plan", fake_run_plan)
    extra = [
        "--run",
        "--yes",
        "--proposer",
        "deepseek/deepseek-chat",
        "--reviewer",
        "anthropic/claude-sonnet-4-5",
        "--provider",
        "openrouter",
        "--judge-model",
        "typesafe/jev-latest",
        "--batch",
        "10",
        "--batch-minutes",
        "15",
        "--max-total-attempts",
        "2",
        "--rank",
        "expected",
    ]
    out = CliRunner().invoke(cli, _args(toy_runner, tmp_path, monkeypatch, *extra))
    assert out.exit_code == 0, out.output
    assert seen["agents"] == (
        "deepseek/deepseek-chat",
        "anthropic/claude-sonnet-4-5",
        "openrouter",
    )
    assert seen["judge"] == "typesafe/jev-latest"
    assert (seen["batch"].size, seen["batch"].minutes) == (10, 15.0)
    assert seen["rank"] == "expected" and seen["max_total_attempts"] == 2

    seen.clear()
    out2 = CliRunner().invoke(cli, _args(toy_runner, tmp_path, monkeypatch, "--run", "--yes"))
    assert out2.exit_code == 0, out2.output
    assert seen["judge"] == "" and seen["batch"] is None
    assert seen["rank"] == "first" and seen["max_total_attempts"] == 0


def test_analyse_family_loads_states_once_and_clamps_or_preserves_none_coverage(
    tmp_path, monkeypatch
):
    from openinterpretability.cli.runs.cli_explain import Ask
    from openinterpretability.explain import explain_family

    loads, stages_seen = [], []
    monkeypatch.setattr(
        "openinterpretability.planning.planner.load_states",
        lambda w, model=None: loads.append((w, model)) or {},
    )
    monkeypatch.setattr(
        "openinterpretability.planning.planner.configured_windows", lambda: {"m": 1024}
    )
    monkeypatch.setattr("openinterpretability.explain.registry_labels", lambda w, m, s=None: {})
    monkeypatch.setattr("openinterpretability.explain.explain_groups.superpositions", lambda m: [])
    monkeypatch.setattr("openinterpretability.explain.explain_groups.circuits", lambda m: [])
    monkeypatch.setattr(
        "openinterpretability.explain.explain_groups.circuit_labels", lambda w, m: {}
    )
    monkeypatch.setattr(
        "openinterpretability.explain.explain",
        lambda runner, model, prompt, *a, **k: N(
            token_id=1, order=[((0, 1, "positive"), 1.0, "", prompt == "p1")], groups=[]
        ),
    )
    plan_windows = []
    monkeypatch.setattr(
        "openinterpretability.explain.explain_plan.plan",
        lambda res, states, model, **k: (
            plan_windows.append(k["window"]) or N(experiments=[], groups=[])
        ),
    )
    raws = iter([1.4, None, 0.5])
    scorer_calls = []

    def fake_scorer(runner, means, prompt, token, pos, explained):
        scorer_calls.append((prompt, explained))
        val = next(raws)
        return N(raw=lambda sets: [val for _ in sets])

    monkeypatch.setattr("openinterpretability.explain.explain_coverage.scorer", fake_scorer)
    asks = [Ask("m", "p1", None, -1, 20, 8, 0.9, 10), Ask("m", "p2", None, -1, 20, 8, 0.9, 10)]
    stages = N(next=stages_seen.append)
    founds, scorers = explain_family.analyse_family("r", "means", asks, tmp_path, stages=stages)
    assert loads == [(tmp_path, "m")]
    assert plan_windows == [1024, 1024]
    assert stages_seen == ["Analysing prompt 1 of 2: p1", "Analysing prompt 2 of 2: p2"]
    assert [f.coverage["coverage"] for f in founds] == [1.0, None]
    assert scorer_calls == [("p1", [(0, 1, "positive")]), ("p2", [])]
    # Also works without stages, and prepare_family reuses passed scorers without rebuilding.
    founds2, scorers2 = explain_family.analyse_family("r", "means", asks[:1], tmp_path, stages=None)
    assert len(founds2) == 1 and len(scorers2) == 1
    monkeypatch.setattr(
        "openinterpretability.explain.explain_coverage.scorer",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("rebuilt scorer")),
    )
    monkeypatch.setattr(
        "openinterpretability.planning.explanation_targets.standby_targets", lambda *a: []
    )
    monkeypatch.setattr("openinterpretability.explain.running.explain_run._meter", lambda *a: "m")
    monkeypatch.setattr(
        explain_family, "joint_order", lambda sc, pl, t: ([], N(chosen=[], reached=2))
    )
    plan = explain_family.prepare_family(
        founds, asks, ("r", "means"), tmp_path, 0.9, scorers=scorers
    )
    assert plan.before == 0.0


def test_family_meter_loads_registry_once_across_keyed_meters(tmp_path, monkeypatch):
    from openinterpretability import explain
    from openinterpretability.explain import explain_groups
    from openinterpretability.planning.explanation_targets import ShareMeter

    rl_calls, cl_calls = [], []
    unit = (0, 1, "positive")
    slug_a, slug_b = "m--a/L0/N1-positive", "m--b/L0/N1-positive"
    monkeypatch.setattr(
        explain,
        "registry_labels",
        lambda w, m: rl_calls.append((w, m)) or {slug_a: ("VERIFIED",), slug_b: ("VERIFIED",)},
    )
    monkeypatch.setattr(
        explain_groups, "circuit_labels", lambda w, m: cl_calls.append((w, m)) or {}
    )
    order1 = [(unit, 1.0, "", False)]
    order2 = [(unit, 1.0, "", False), ((0, 2, "positive"), 1.0, "", False)]
    m1 = ShareMeter("m/a", order1, [], tmp_path)
    m2 = ShareMeter("m/a", order2, [], tmp_path)
    m3 = ShareMeter("m/b", order1, [], tmp_path)
    meter = FamilyMeter([m1, m2, m3])
    assert meter() == 0.5
    # Two distinct (model, wiki_dir) pairs loaded once each, not 2 x 3 = 6 times.
    assert rl_calls == [(tmp_path, "m/a"), (tmp_path, "m/b")]
    assert cl_calls == [(tmp_path, "m/a"), (tmp_path, "m/b")]
    assert m1._cache is None and m2._cache is None and m3._cache is None
    # Reused call loads once per pair to verify the key and skips re-measuring.
    assert meter() == 0.5 and meter.note.endswith("reused")
    assert len(rl_calls) == 4 and len(cl_calls) == 4
    assert m1._cache is None and m1() == 1.0 and len(rl_calls) == 5


def test_a_familys_circuit_takes_the_first_prompt_that_it_carries(tmp_path, monkeypatch):  # #4488
    from openinterpretability.explain import explain_family

    c4, c5 = (N(entity="circuit", target=name, gain=0.1) for name in ("C4", "C5"))
    founds = [N(planned=N(experiments=[], groups=groups), groups=[], coverage={},
                result=N(order=[], groups=[], token_id=1))
              for groups in ([], [c4], [c4, c5])]  # fmt: skip
    asks = [N(model="m/x", prompt=p, position=-1) for p in ("p1", "p2", "p3")]
    joint = ([], N(chosen=[], reached=0))
    monkeypatch.setattr(explain_family, "joint_order", lambda scorers, plans, target: joint)
    monkeypatch.setattr("openinterpretability.explain.running.explain_run._meter", lambda *a: None)
    plan = explain_family.prepare_family(founds, asks, (None, None), tmp_path, 0.9, scorers=[])
    assert [(t.label, t.prompt) for t in plan.chosen] == [("C4", "p2"), ("C5", "p3")]
