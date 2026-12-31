"""The priority list that `next` draws first (#8491)."""

import subprocess
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability.builder.archive.wiki import write_experiment_page
from openinterpretability.checking.checks import check_registry
from openinterpretability.cli import cli
from openinterpretability.cli.runs import cli_priorities
from openinterpretability.core.schemas import AuditRecord, ReviewPolicy
from openinterpretability.loops.draw_steps import _STOPPED_CHOSEN, _post
from openinterpretability.planning import planner_models, priorities
from openinterpretability.planning.planner import SKILLS, Candidate, claim_key, plan_next
from openinterpretability.planning.planner_states import EXHAUST_AFTER, exhaustion
from openinterpretability.planning.priorities import PriorityUnit

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
MODEL = "Qwen/Qwen2.5-0.5B"
SLUG = "Qwen--Qwen2.5-0.5B"
EXHAUSTED = exhaustion(["NEEDS_REVISION"] * EXHAUST_AFTER)


@pytest.fixture(autouse=True)
def _no_cached_configs(monkeypatch):
    """Model sizes come from the records only, whatever the Hugging Face cache holds."""
    monkeypatch.setattr(planner_models, "model_dims", lambda model, download=True: None)


OLD = "0.11"  # a protocol before the confirmation review (#10730)


def _unit(layer=2, index=7, pole="positive", rank=10, model=MODEL, **kw) -> PriorityUnit:
    end = f"H{index}" if pole == "head" else f"N{index}-{pole}"
    slug = f"{SLUG if model == MODEL else model.replace('/', '--')}/L{layer}/{end}"
    return PriorityUnit(model=model, slug=slug, layer=layer, index=index, pole=pole, rank=rank,
                        **kw)  # fmt: skip


def _record(record, *, status, layer, idx, pole="positive", version=None):
    """``version`` "0.11" makes a VERIFIED record pass one probe set, before #10730."""
    ident = record.submission.identifier.model_copy(
        update={"layer": layer, "neuron_idx": idx, "pole": pole}
    )
    policy = ReviewPolicy(protocol_version=version) if version else ReviewPolicy()
    verdict = record.verdict.model_copy(update={"status": status, "policy": policy})
    return AuditRecord(
        submission=record.submission.model_copy(update={"identifier": ident}), verdict=verdict
    )


def test_paths_load_and_write_keep_other_units(tmp_path):
    root = tmp_path / "priorities"
    assert priorities.load(root) == [] and priorities.priority_files(root) == []
    a, b, c = _unit(index=1), _unit(index=2), _unit(pole="head", index=3)
    paths = priorities.write(root, [a, b])
    assert paths == [root / f"{SLUG}/L2/N1-positive.json", root / f"{SLUG}/L2/N2-positive.json"]
    assert [(u.slug, u.rank) for u in priorities.load(root)] == [(a.slug, 10), (b.slug, 20)]
    # A new plan re-ranks the units it holds, and leaves the others as they were.
    priorities.write(root, [c, b], start=5)
    assert [(u.slug, u.rank) for u in priorities.load(root)] == [
        (c.slug, 5), (a.slug, 10), (b.slug, 15),
    ]  # fmt: skip
    assert (root / f"{SLUG}/L2/H3.json").read_text().startswith('{\n  "model": ')
    # Equal ranks sort by slug.
    priorities.write(root, [b], start=10)
    assert [u.slug for u in priorities.load(root)][1:] == [a.slug, b.slug]


def test_finished_and_prune(tmp_path, record, monkeypatch):
    wiki = tmp_path / "wiki"
    for status, idx in (("VERIFIED", 1), ("NEEDS_REVISION", 2)):
        write_experiment_page(_record(record, status=status, layer=2, idx=idx, version=OLD), wiki)
    # N5 passed one probe set under 0.12: it waits for its confirmation review (#10730).
    write_experiment_page(_record(record, status="VERIFIED", layer=2, idx=5), wiki)
    for day in range(EXHAUST_AFTER):  # N4 is exhausted (#8947)
        made = _record(record, status="NEEDS_REVISION", layer=2, idx=4)
        stamp = made.verdict.timestamp + timedelta(days=day)
        write_experiment_page(made.model_copy(update={"verdict": made.verdict.model_copy(
            update={"timestamp": stamp})}), wiki)  # fmt: skip
    root = tmp_path / "priorities"
    assert priorities.prune(root, wiki) == []  # no list, nothing to read
    units = [_unit(index=1), _unit(index=2), _unit(index=3), _unit(index=4), _unit(index=5)]
    priorities.write(root, units)
    state = SimpleNamespace(standing=("NEEDS_REVISION", None), experiments=1, exhausted=None)
    assert priorities.finished(units[1].slug, {units[1].slug: state}, []) is None

    from openinterpretability.planning import planner

    stop = SimpleNamespace(slug=units[2].slug)
    monkeypatch.setattr(planner, "stopped", lambda wiki_dir: [stop])
    removed = priorities.prune(root, wiki)
    assert removed == [
        (priorities.priority_path(root, units[0].slug), "VERIFIED"),
        (priorities.priority_path(root, units[2].slug), "stopped (dead or default-on)"),
        (priorities.priority_path(root, units[3].slug), EXHAUSTED),
    ]
    assert [u.slug for u in priorities.load(root)] == [units[1].slug, units[4].slug]


def test_from_plan_keeps_planned_poles_and_heads_in_order():
    chosen = [
        SimpleNamespace(slug="EleutherAI--pythia-70m/L4/H7", gain=0.2),
        SimpleNamespace(slug="EleutherAI--pythia-70m/L3/S0123456789ab", gain=0.5),
        SimpleNamespace(slug="EleutherAI--pythia-70m/L5/N907-positive", gain=0.0),
        SimpleNamespace(slug="EleutherAI--pythia-70m/L5/N908-positive", gain=None),  # a reserve
    ]
    out = priorities.from_plan(chosen, "EleutherAI/pythia-70m", 7005, "note")
    assert [(u.slug, u.layer, u.index, u.pole, u.rank, u.gain, u.issue, u.note) for u in out] == [
        ("EleutherAI--pythia-70m/L4/H7", 4, 7, "head", 0, 0.2, 7005, "note"),
        ("EleutherAI--pythia-70m/L5/N907-positive", 5, 907, "positive", 1, 0.0, 7005, "note"),
    ]


def test_from_plan_adds_the_best_unskipped_reserves_after_the_plan():
    def reserve(slug, gain):
        return SimpleNamespace(slug=f"EleutherAI--pythia-70m/{slug}", gain=None, reserve_gain=gain)

    chosen = [
        reserve("L5/N1-positive", 0.3),
        SimpleNamespace(slug="EleutherAI--pythia-70m/L4/H7", gain=0.2, reserve_gain=None),
        reserve("L3/S0123456789ab", 0.4),
        reserve("L5/N2-negative", 0.0),
        reserve("L5/N9-positive", -0.01),  # pushes against the answer (#12924)
        reserve("L5/N8-positive", -1e-7),  # float noise on a gain of zero
        reserve("L5/N7-positive", None),  # not measured
        reserve("L4/H8", 0.05),
        reserve("L5/N3-positive", 0.0),
    ]
    skip = {"EleutherAI--pythia-70m/L5/N1-positive"}
    out = priorities.from_plan(chosen, "EleutherAI/pythia-70m", 7005, "n", reserve=4, skip=skip)
    assert [(u.slug, u.layer, u.index, u.pole, u.rank, u.gain, u.issue, u.note) for u in out] == [
        ("EleutherAI--pythia-70m/L4/H7", 4, 7, "head", 0, 0.2, 7005, "n"),
        ("EleutherAI--pythia-70m/L4/H8", 4, 8, "head", 1, 0.05, 7005, "n, reserve"),
        ("EleutherAI--pythia-70m/L5/N2-negative", 5, 2, "negative", 2, 0.0, 7005, "n, reserve"),
        ("EleutherAI--pythia-70m/L5/N3-positive", 5, 3, "positive", 3, 0.0, 7005, "n, reserve"),
        ("EleutherAI--pythia-70m/L5/N8-positive", 5, 8, "positive", 4, -1e-7, 7005, "n, reserve"),
    ]  # #12288, #12924
    best = priorities.from_plan(chosen, "EleutherAI/pythia-70m", 7005, "n", reserve=1, skip=skip)
    assert [u.slug for u in best] == [out[0].slug, out[1].slug]  # the best reserve, not the first


def test_from_plan_leaves_out_a_reserve_with_a_gain_of_minus_epsilon():
    from openinterpretability.explain.explain_joint import EPSILON

    chosen = [SimpleNamespace(slug="EleutherAI--pythia-70m/L5/N1-positive", gain=None,
                              reserve_gain=-EPSILON)]  # fmt: skip
    assert priorities.from_plan(chosen, "EleutherAI/pythia-70m", 7005, "n", reserve=1) == []


def test_write_priorities_skips_finished_reserves(tmp_path, monkeypatch):
    from openinterpretability.cli.runs import cli_explain_family
    from openinterpretability.planning import planner

    done, free = f"{SLUG}/L1/N3-positive", f"{SLUG}/L1/N4-positive"
    monkeypatch.setattr(planner, "load_states", lambda wiki: {done: "VERIFIED"})
    monkeypatch.setattr(planner, "stopped", lambda wiki: [])
    monkeypatch.setattr(priorities, "finished", lambda slug, states, stops: slug in states)
    chosen = [
        SimpleNamespace(slug=f"{SLUG}/L1/N2-negative", gain=0.1),
        SimpleNamespace(slug=done, gain=None, reserve_gain=0.2),
        SimpleNamespace(slug=free, gain=None, reserve_gain=0.1),
    ]
    cli_explain_family._write_priorities(chosen, MODEL, 7005, 3, tmp_path / "wiki", reserve=5)
    units = priorities.load(tmp_path / "priorities")
    assert [(u.slug, u.rank) for u in units] == [(f"{SLUG}/L1/N2-negative", 10), (free, 20)]


def test_priority_choice_order_and_skips(record):
    states = {}
    explore = priorities.priority_choice([_unit(rank=10, issue=7005)], states, set(), set(), [],
                                         NOW, {MODEL: 64})  # fmt: skip
    assert explore.kind == "explore" and explore.slug == f"{SLUG}/L2/N7-positive"
    assert explore.commands == [
        f"open-interpretability audit --model {MODEL} --layer 2 --neuron 7 --pole positive "
        "--selection attribution --window-tokens 64"
    ]
    assert explore.rationale.startswith("priority rank 10 (#7005): unstudied")
    assert explore.audit and explore.layer == 2 and explore.model == MODEL and explore.weight == 1.0
    assert explore.skills == SKILLS["explore"]
    head = priorities.priority_choice([_unit(pole="head", index=3)], {}, set(), set(), [], NOW, {})
    assert head.commands[0].endswith("--layer 2 --head 3 --selection attribution")
    assert head.rationale.startswith("priority rank 10: unstudied")

    a, b, c, d = (_unit(index=i, rank=10 * i) for i in range(1, 5))
    other = _unit(model="EleutherAI/pythia-70m", rank=1)
    stops = {a.slug}
    claims = [claim_key(b.slug)]
    verified = {c.slug: SimpleNamespace(standing=("VERIFIED", None), experiments=1, exhausted=None)}
    found = priorities.priority_choice([other, a, b, c, d], verified, set(), stops, claims, NOW,
                                       {}, models=[MODEL])  # fmt: skip
    assert found.slug == d.slug  # outside models, stopped, claimed and VERIFIED are skipped
    assert priorities.priority_choice([b], {}, set(), set(), [b.slug], NOW, {}) is None


def test_plan_next_draws_the_priority_unit_first(tmp_path, record, monkeypatch):
    from openinterpretability.planning import planner

    monkeypatch.setattr(planner, "focus_model", lambda coverage, target: "m/focus")
    wiki = tmp_path / "wiki"
    write_experiment_page(_record(record, status="NEEDS_REVISION", layer=2, idx=1), wiki)
    write_experiment_page(_record(record, status="VERIFIED", layer=2, idx=2, version=OLD), wiki)
    plain = plan_next(wiki, seed=1, epsilon=1.0, now=NOW)
    assert plain.explored  # no list: the draw is as before
    root = tmp_path / "priorities"
    priorities.write(root, [_unit(index=2), _unit(index=1)])
    plan = plan_next(wiki, seed=1, epsilon=1.0, now=NOW)
    assert plan.explored is False and plan.candidates
    assert plan.focus == "m/focus"  # the plan keeps the model that explore draws favour
    assert (plan.choice.kind, plan.choice.slug) == ("revise", f"{SLUG}/L2/N1-positive")
    assert plan.choice.rationale.startswith("priority rank 20: ")
    # Once that unit is claimed, the draw goes back to the planner.
    claimed = plan_next(
        wiki, seed=1, epsilon=1.0, now=NOW, claims=[claim_key(f"{SLUG}/L2/N1-positive")]
    )
    assert claimed.explored


def test_a_studied_unit_with_no_follow_up_is_skipped(monkeypatch):
    from openinterpretability.planning import planner

    state = SimpleNamespace(standing=("REJECTED", None), experiments=1, exhausted=None)
    opposite = SimpleNamespace(slug="other", weight=9.0)
    monkeypatch.setattr(planner, "candidates_for", lambda *a: iter([opposite]))
    u, v = _unit(), _unit(index=8, rank=20)
    assert priorities.priority_choice([u], {u.slug: state}, set(), set(), [], NOW, {}) is None
    found = priorities.priority_choice([u, v], {u.slug: state}, set(), set(), [], NOW, {})
    assert found.slug == v.slug  # the draw goes on past the unit with no follow-up


def test_each_attempt_after_the_first_moves_a_unit_back(monkeypatch):
    from openinterpretability.planning import planner

    a, b, c = _unit(index=1, rank=10), _unit(index=2, rank=20), _unit(index=3, rank=30)
    tried = SimpleNamespace(standing=("NEEDS_REVISION", None), experiments=4, exhausted=None)
    once = SimpleNamespace(standing=("NEEDS_REVISION", None), experiments=1, exhausted=None)
    states = {a.slug: tried, c.slug: once}
    assert [priorities.draw_rank(u, states.get(u.slug)) for u in (a, b, c)] == [100, 20, 30]
    assert [u.slug for u in priorities.draw_order([a, b, c], states)] == [b.slug, c.slug, a.slug]
    follow = Candidate(kind="revise", model=MODEL, weight=1.0, rationale="revise it",
                       commands=[], slug=a.slug)  # fmt: skip
    monkeypatch.setattr(planner, "candidates_for", lambda *x: iter([follow]))
    first = priorities.priority_choice([a, b], states, set(), set(), [], NOW, {})
    assert first.slug == b.slug and first.kind == "explore"  # a's 4 attempts move it behind b
    found = priorities.priority_choice([a, b], states, set(), set(), [claim_key(b.slug)], NOW, {})
    assert found.slug == a.slug
    assert found.rationale == "priority rank 10, drawn at 100 after 4 attempts: revise it"


def test_cli_lists_nothing_without_a_list(tmp_path):
    out = CliRunner().invoke(cli, ["priorities", "list", "--wiki-dir", str(tmp_path / "wiki")])
    assert out.exit_code == 0 and out.output == ""  # no header without units


def test_cli_lists_attempts_from_the_records(tmp_path, record):
    wiki = tmp_path / "wiki"
    for day in range(3):  # three records of N1: it is drawn back two attempts, six places
        made = _record(record, status="NEEDS_REVISION", layer=2, idx=1)
        stamp = made.verdict.timestamp + timedelta(days=day)
        made = made.model_copy(update={"verdict": made.verdict.model_copy(
            update={"timestamp": stamp})})  # fmt: skip
        write_experiment_page(made, wiki)
    priorities.write(tmp_path / "priorities", [_unit(index=1), _unit(index=2)])
    out = CliRunner().invoke(cli, ["priorities", "list", "--wiki-dir", str(wiki)])
    assert out.exit_code == 0, out.output
    assert out.output.splitlines()[1:] == [
        f"    20      20      0  {SLUG}/L2/N2-positive",
        f"    70      10      3  {SLUG}/L2/N1-positive  [{EXHAUSTED}]",
    ]  # fmt: skip


def test_cli_lists_and_prunes_with_the_deletion_staged(tmp_path, monkeypatch):
    root = tmp_path / "priorities"
    priorities.write(root, [_unit(index=1, gain=0.25), _unit(index=2)])
    runner = CliRunner()
    wiki = str(tmp_path / "wiki")
    out = runner.invoke(cli, ["priorities", "list", "--wiki-dir", wiki])
    assert out.exit_code == 0, out.output
    assert out.output == ("  draw    rank  tries  unit\n"
                          f"    10      10      0  {SLUG}/L2/N1-positive  (+0.250)\n"
                          f"    20      20      0  {SLUG}/L2/N2-positive\n")  # fmt: skip

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "priorities"], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "list"],
                   cwd=tmp_path, check=True)  # fmt: skip
    path = priorities.priority_path(root, f"{SLUG}/L2/N1-positive")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli_priorities, "prune",
                        lambda r, w: [path.unlink() or (path, "VERIFIED")])  # fmt: skip
    out = runner.invoke(cli, ["priorities", "prune", "--wiki-dir", "wiki"])
    assert out.exit_code == 0, out.output
    assert out.output == f"removed {path} (VERIFIED)\n"
    staged = subprocess.run(["git", "diff", "--cached", "--name-status"], cwd=tmp_path,
                            capture_output=True, text=True, check=True).stdout  # fmt: skip
    assert staged == f"D\tpriorities/{SLUG}/L2/N1-positive.json\n"


def test_check_reads_each_priority_file(tmp_path):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    root = tmp_path / "priorities"
    priorities.write(root, [_unit()])
    assert check_registry(wiki).ok
    (root / "bad.json").write_text("{}")
    moved = root / "elsewhere.json"
    moved.write_text(_unit(index=9).model_dump_json())
    alien = priorities.priority_path(root, "Other--model/L0/N1-positive")
    alien.parent.mkdir(parents=True)
    alien.write_text(_unit(model="Other/model", index=1, layer=0).model_dump_json()
                     .replace("Other--model", "Wrong--model"))  # fmt: skip
    problems = {
        (p.path.relative_to(root).as_posix(), p.message) for p in check_registry(wiki).problems
    }
    assert ("bad.json", "invalid priority unit") in problems
    assert (
        "elsewhere.json",
        f"priority unit belongs at {root}/{SLUG}/L2/N9-positive.json",
    ) in problems
    assert (
        "Other--model/L0/N1-positive.json",
        "the slug 'Wrong--model/L0/N1-positive' is not a unit of Other/model",
    ) in problems


def test_the_post_step_prunes_before_the_commit():
    commands = _post("key", "explore").commands
    prune = commands.index("uv run open-interpretability priorities prune")
    assert (
        commands.index("uv run open-interpretability wiki") < prune < commands.index("make check")
    )
    assert "`uv run open-interpretability priorities prune`" in _STOPPED_CHOSEN


def test_explain_family_writes_priorities_only_without_run(tmp_path, monkeypatch):
    from openinterpretability.cli.runs import cli_explain_family

    prompts = tmp_path / "p.txt"
    prompts.write_text("A b\n")
    runner = CliRunner()
    seen = []
    monkeypatch.setattr(cli_explain_family, "_plan_and_run", lambda *a: seen.append(a[-2:]))
    monkeypatch.setattr(cli_explain_family, "_record_each", lambda *a: seen.append("record"))
    for extra in (["--run"], ["--record"]):
        out = runner.invoke(cli, ["explain-family", "--prompts", str(prompts),
                                  "--write-priorities", "7005", *extra])  # fmt: skip
        assert out.exit_code == 2 and "--write-priorities only writes the plan" in out.output
    assert seen == []
    out = runner.invoke(cli, ["explain-family", "--prompts", str(prompts),
                              "--write-priorities", "7005"])  # fmt: skip
    assert out.exit_code == 0, out.output
    assert seen == [(7005, 0)]
    out = runner.invoke(cli, ["explain-family", "--prompts", str(prompts),
                              "--write-priorities", "7005", "--reserve", "30"])  # fmt: skip
    assert out.exit_code == 0, out.output
    assert seen == [(7005, 0), (7005, 30)]  # #12288
    out = runner.invoke(cli, ["explain-family", "--prompts", str(prompts), "--reserve", "30"])
    assert out.exit_code == 2 and "--reserve needs --write-priorities" in out.output

    chosen = [SimpleNamespace(slug=f"{SLUG}/L1/N2-negative", gain=0.1)]
    cli_explain_family._write_priorities(chosen, MODEL, 7005, 3, tmp_path / "wiki")
    (unit,) = priorities.load(tmp_path / "priorities")
    assert (unit.slug, unit.rank, unit.issue, unit.note) == (
        f"{SLUG}/L1/N2-negative", 10, 7005, "explain-family joint plan of 3 prompts",
    )  # fmt: skip


def test_a_studied_unit_gets_its_heaviest_follow_up_on_its_own_pole(monkeypatch):
    from dataclasses import replace

    from openinterpretability.planning import planner
    from openinterpretability.planning.planner import Candidate

    u = _unit(issue=7005)
    light = Candidate(kind="replicate", model=MODEL, weight=1.0, rationale="light", commands=[],
                      slug=u.slug)  # fmt: skip
    heavy, other = (
        replace(light, kind="revise", weight=3.0, rationale="heavy"),
        replace(light, kind="opposite_pole", weight=9.0, slug="other"),
    )
    monkeypatch.setattr(planner, "candidates_for", lambda *a: iter([light, heavy, other]))
    state = SimpleNamespace(standing=("NEEDS_REVISION", None), experiments=1, exhausted=None)
    found = priorities.priority_choice([u], {u.slug: state}, set(), set(), [], NOW, {})
    assert found == replace(heavy, rationale="priority rank 10 (#7005): heavy")


def test_priority_unit_selection_controls_audit_command_flag():
    rand = _unit(index=9, issue=13045, selection="random")
    attr = _unit(index=10, issue=7005)
    c_rand = priorities.priority_choice([rand], {}, set(), set(), [], NOW, {})
    c_attr = priorities.priority_choice([attr], {}, set(), set(), [], NOW, {})
    assert c_rand is not None and "--selection random" in c_rand.commands[0]
    assert "chosen by random" in c_rand.rationale
    assert c_attr is not None and "--selection attribution" in c_attr.commands[0]
    assert "chosen by attribution" in c_attr.rationale


def test_a_follow_up_that_cannot_run_is_passed_over_before_the_lock(monkeypatch):  # #16315
    from openinterpretability.planning import planner

    a, b, c = _unit(index=1, rank=10), _unit(index=2, rank=20), _unit(index=3, rank=30)
    state = SimpleNamespace(standing=("NEEDS_REVISION", None), experiments=1, exhausted=None)
    follow_ups = [
        Candidate(kind=kind, model=MODEL, weight=weight, rationale="", commands=[], slug=slug)
        for kind, weight, slug in [
            ("independent_review", 2.5, a.slug),
            ("independent_review", 2.5, b.slug),
            ("revise", 2.0, b.slug),
        ]
    ]
    monkeypatch.setattr(planner, "candidates_for", lambda *x: iter(follow_ups))
    states = {a.slug: state, b.slug: state}
    locked = []

    def draw(units, runnable):
        return priorities.priority_choice(
            units, states, set(), set(), [], NOW, {}, (), lambda k: locked.append(k) or True,
            runnable,
        )  # fmt: skip

    def no_review(candidate):
        return candidate.kind != "independent_review"

    # a has only the review, so it is skipped with no lock. b gets its next follow-up.
    found = draw([a, b, c], no_review)
    assert (found.kind, found.slug, found.locked) == ("revise", b.slug, True)
    assert locked == [claim_key(b.slug)]
    assert draw([a], no_review) is None and len(locked) == 1
    assert draw([a, b, c], None).kind == "independent_review"


def test_plan_next_applies_runnable_to_the_list(tmp_path, record):  # #16315
    wiki = tmp_path / "wiki"
    write_experiment_page(_record(record, status="NEEDS_REVISION", layer=2, idx=1), wiki)
    priorities.write(tmp_path / "priorities", [_unit(index=1)])
    locked = []
    plan = plan_next(wiki, seed=1, epsilon=0.0, now=NOW, runnable=lambda c: False,
                     lock=lambda k: locked.append(k) or True)  # fmt: skip
    assert plan.explored and plan.choice.kind == "explore"  # no follow-up can run
    assert plan.candidates and locked == []


def test_a_random_follow_up_that_cannot_run_is_drawn_again():  # #16315
    import random

    from openinterpretability.planning.planner_helpers import _follow_up

    heavy, light = (
        Candidate(kind=kind, model=MODEL, weight=weight, rationale="", commands=[])
        for kind, weight in (("replicate", 1e12), ("revise", 1.0))
    )
    checked = []

    def runnable(candidate):
        checked.append(candidate.kind)
        return candidate is light

    assert _follow_up(random.Random(1), [heavy, light], 1.0, runnable) is light
    assert checked == ["replicate", "revise"]  # each one is checked when drawn, and once
    assert _follow_up(random.Random(1), [heavy, light], 1.0, None) is heavy
    assert _follow_up(random.Random(1), [heavy], 1.0, runnable) is None
