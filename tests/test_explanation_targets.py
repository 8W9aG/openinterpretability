"""Draws that run an answer's planned experiments until each unit is VERIFIED (#3744)."""

from types import SimpleNamespace

import pytest

from openinterpretability.loops import experiment_loop
from openinterpretability.loops.experiment_loop import Finished
from openinterpretability.planning import planner
from openinterpretability.planning.explanation_targets import Target, TargetedDraws

A = Target("m/L1/N2-positive", "m/x", 1, "open-interpretability audit --model m/x --layer 1 "
           "--neuron 2 --pole positive --selection attribution", "L1/N2+")  # fmt: skip
B = Target("m/L3/H4", "m/x", 3, "open-interpretability audit --model m/x --layer 3 --head 4 "
           "--selection attribution", "L3/H4")  # fmt: skip


def _state(status, path="wiki/x.json"):
    return SimpleNamespace(record=SimpleNamespace(verdict=SimpleNamespace(status=status)),
                           record_path=path, standing=(status, None), history=[])  # fmt: skip


@pytest.fixture
def registry(monkeypatch):
    """The registry's states, stops and follow-ups, which each test sets."""
    world = SimpleNamespace(states={}, stops=set(), follow=[], proposer="other/model")
    monkeypatch.setattr(planner, "load_states", lambda wiki, model=None: dict(world.states))
    stops = lambda wiki: [SimpleNamespace(slug=s) for s in world.stops]  # noqa: E731
    monkeypatch.setattr(planner, "stopped", stops)
    monkeypatch.setattr(planner, "candidates_for", lambda *a: iter(world.follow))
    monkeypatch.setattr(experiment_loop, "proposer_of", lambda record: world.proposer)
    return world


def _candidate(kind, weight, record="wiki/x.json"):
    return planner.Candidate(kind=kind, model="m/x", weight=weight, rationale=kind,
                             commands=[f"run {kind}"], slug=A.slug, record=record)  # fmt: skip


def test_an_unstudied_target_gets_its_attribution_audit(registry, tmp_path):
    draws = TargetedDraws([A, B], reviewer="rev/model")
    plan = draws(tmp_path, claims=[])
    assert plan.choice.kind == "explore" and plan.choice.slug == A.slug
    assert plan.choice.commands == [A.audit] and "--selection attribution" in plan.choice.audit


def test_the_loops_draw_runs_targeted_draws_with_its_lock(registry):  # #6390
    """The loop's draw passes ``lock`` (#8703). ``explain --run`` failed on it before."""
    draws = TargetedDraws([A], reviewer="b/r")
    taken = []
    options = experiment_loop.Options("a/p", "b/r")
    plan = experiment_loop.draw(options, draws, claims=list, lock=taken.append)
    assert plan.choice.slug == A.slug and draws.started == 1
    assert taken == []  # the targets are not the planner's priority list


def test_a_studied_target_gets_its_heaviest_follow_up_until_verified(registry, tmp_path):
    registry.states = {A.slug: _state("REJECTED")}
    registry.follow = [_candidate("reevaluate", 0.2), _candidate("revise", 0.9)]
    draws = TargetedDraws([A], reviewer="rev/model")
    assert draws(tmp_path, claims=[]).choice.kind == "revise"
    registry.states = {A.slug: _state("NEEDS_REVISION")}  # the revise ran, not VERIFIED yet
    assert draws(tmp_path, claims=[]).choice.kind == "revise"  # so it runs again
    registry.states = {A.slug: _state("VERIFIED")}
    with pytest.raises(Finished, match="L1/N2\\+ VERIFIED"):
        draws(tmp_path, claims=[])
    assert draws.attempts == {A.slug: 2}


def test_self_reviews_stopped_claimed_and_exhausted_targets_are_passed_over(registry, tmp_path):
    registry.states = {A.slug: _state("NEEDS_REVISION")}
    registry.follow = [_candidate("independent_review", 0.9)]
    registry.proposer = "rev/model"  # the reviewer wrote the record: it can't review it
    registry.stops = {B.slug}
    with pytest.raises(Finished) as done:
        TargetedDraws([A, B], reviewer="rev/model")(tmp_path, claims=[])
    assert "no follow-up the reviewer can run" in str(done.value) and "stopped" in str(done.value)
    registry.proposer, registry.stops = "other/model", set()
    claimed = TargetedDraws([B], reviewer="rev/model")
    with pytest.raises(Finished, match="waiting on an open PR"):
        claimed(tmp_path, claims=[planner.claim_key(B.slug)])
    tired = TargetedDraws([B], reviewer="rev/model", max_attempts=1)
    tired(tmp_path, claims=[])
    with pytest.raises(Finished, match="not VERIFIED after 1 runs"):
        tired(tmp_path, claims=[])


def test_finished_ends_the_loop_cleanly(tmp_path, monkeypatch):
    def finished(*a, **k):
        raise Finished("all done")

    monkeypatch.setattr(experiment_loop, "iteration", finished)
    loop = experiment_loop.Loop(experiment_loop.Options("p", "r"), tmp_path, 0, 3, None, None,
                                lambda s: None)  # fmt: skip
    assert loop.run() == 0


def test_the_run_stops_when_the_share_reaches_the_target(registry, tmp_path, capsys):
    # The share is measured before each draw, after the previous experiment landed (#4473).
    shares = iter([0.5, 0.82])
    draws = TargetedDraws([A, B], reviewer="rev/model", meter=lambda: next(shares), target=0.8)
    assert draws(tmp_path, claims=[]).choice.slug == A.slug
    with pytest.raises(Finished, match="the measure 82.0% reached the target 80%"):
        draws(tmp_path, claims=[])
    out = capsys.readouterr().out
    assert "measured 50.0%, target 80%" in out and "measured 82.0%" in out


def test_the_log_gives_the_measure_and_the_registry_read_times(registry, tmp_path, capsys,
                                                                monkeypatch):  # fmt: skip
    # #7519: a draw's stages, so a slow gap can be read from the log.
    from openinterpretability.planning import explanation_targets as et

    clock = iter([10.0, 16.4, 20.0, 22.6])
    monkeypatch.setattr(et.time, "monotonic", lambda: next(clock))
    draws = TargetedDraws([A], reviewer="rev/model", meter=lambda: 0.5, target=0.8)
    draws(tmp_path, claims=[])
    out = capsys.readouterr().out
    assert "loop: measured 50.0%, target 80%, in 6 s\n" in out
    assert "loop: read the registry in 3 s\n" in out


def test_the_share_is_kept_to_four_places_and_the_target_itself_ends_the_run(registry, tmp_path):
    shares = iter([0.81234567, 0.8])
    draws = TargetedDraws([A, B], reviewer="rev/model", meter=lambda: next(shares), target=0.82)
    draws(tmp_path, claims=[])
    assert draws.shares == [0.8123]
    draws.target = 0.8
    with pytest.raises(Finished, match="the measure 80.0% reached the target 80%"):
        draws(tmp_path, claims=[])


def test_the_follow_ups_get_the_time_of_the_draw_in_utc(registry, tmp_path, monkeypatch):
    from datetime import UTC

    seen = []
    registry.states = {A.slug: _state("NEEDS_REVISION")}
    follow = [_candidate("revise", 0.9)]
    monkeypatch.setattr(planner, "candidates_for",
                        lambda s, slugs, claims, now: seen.append(now) or iter(follow))  # fmt: skip
    TargetedDraws([A], reviewer="rev/model")(tmp_path, claims=[])
    assert seen[0].tzinfo is UTC


def test_run_n_stops_after_n_experiments(registry, tmp_path):
    draws = TargetedDraws([A, B], reviewer="rev/model", limit=1)
    draws(tmp_path, claims=[])
    with pytest.raises(Finished, match="ran 1 experiments"):
        draws(tmp_path, claims=[])


def test_an_unstudied_superposition_gets_its_draw(registry, tmp_path, monkeypatch):
    from openinterpretability.planning import planner_superpositions as ps

    seen = {}

    def candidate(ident, definition, source, window):
        seen.update(definition=definition, window=window)
        return _candidate("superposition", 1.0)

    monkeypatch.setattr(ps, "_candidate", candidate)
    monkeypatch.setattr(ps, "definition_identifier", lambda d: "ident")
    s = Target("m/L2/S0123456789ab", "m/x", 2, "", "L2/S0123456789ab", {"members": []})
    draws = TargetedDraws([s], reviewer="rev/model", window=64)
    assert draws(tmp_path, claims=[]).choice.kind == "superposition"
    assert seen == {"definition": {"members": []}, "window": 64}


def test_targets_order_with_and_without_a_circuits_prompt():
    from openinterpretability.explain.explain_groups import GroupDef
    from openinterpretability.explain.explain_plan import PlannedExperiment
    from openinterpretability.planning.explanation_targets import by_gain, targets

    def planned(target, entity, gain, units=()):
        commands = ["open-interpretability audit x"]
        return PlannedExperiment(target, entity, 0.1, "unstudied", "explore", "why", commands,
                                 units=list(units), gain=gain)  # fmt: skip

    unit = planned("L1/N2+", "pole", 0.01, [(1, 2, "positive")])
    sup = planned("L2/S0123456789ab", "superposition", 0.05)
    circ = planned("C4", "circuit", 0.2)
    ordered = by_gain([unit, sup, circ])
    assert [e.target for e in ordered] == ["C4", "L2/S0123456789ab", "L1/N2+"]
    group = GroupDef("superposition", "L2/S0123456789ab", "m--x/L2/S0123456789ab", ((2, 1, 1.0),),
                     definition={"members": []})  # fmt: skip
    found = targets(ordered, "m/x", [group])
    assert [t.label for t in found] == ["L2/S0123456789ab", "L1/N2+"]  # no prompt: left out
    assert found[0].definition == {"members": []} and found[0].layer == 2
    circuit = targets(ordered, "m/x", [group], {"C4": "a b"})[0]
    assert circuit == Target("m--x/circuits/C4", "m/x", -1, "", "C4", gain=0.2, prompt="a b")


def test_the_meter_counts_verified_units_and_units_in_verified_groups(tmp_path, monkeypatch):
    from openinterpretability import explain
    from openinterpretability.explain import explain_groups
    from openinterpretability.explain.explain_groups import GroupDef
    from openinterpretability.planning.explanation_targets import ShareMeter

    slug = explain._slug("m/x", (1, 2, "positive"))
    labels = {slug: ("VERIFIED", None, None)}
    monkeypatch.setattr(explain, "registry_labels", lambda wiki, model: labels)
    circuits = {"C4": ("VERIFIED", None)}
    monkeypatch.setattr(explain_groups, "circuit_labels", lambda wiki, model: circuits)
    order = [((1, 2, "positive"), 3.0, "", False), ((5, 1, "head"), 1.0, "", False),
             ((6, 7, "negative"), 4.0, "", False)]  # fmt: skip
    circuit = GroupDef("circuit", "C4", "C4", (), heads=((5, 1),))
    meter = ShareMeter("m/x", order, [circuit], tmp_path)
    head_key = circuit.units[0]
    order[1] = (head_key, 1.0, "", False)
    assert meter() == pytest.approx(4.0 / 8.0)  # the VERIFIED pole, and the head in VERIFIED C4


def test_a_target_already_done_is_skipped_on_later_draws(registry, tmp_path):
    registry.stops = {A.slug}
    draws = TargetedDraws([A, B], reviewer="rev/model")
    assert draws(tmp_path, claims=[]).choice.slug == B.slug
    assert draws.done == {A.slug: "stopped (dead or default-on)"}
    registry.stops = set()  # A stays done: it is not looked at again
    assert draws(tmp_path, claims=[]).choice.slug == B.slug
    assert draws.attempts == {B.slug: 2}


def test_the_meter_counts_the_poles_of_a_verified_superposition(tmp_path, monkeypatch):
    from openinterpretability import explain
    from openinterpretability.explain import explain_groups
    from openinterpretability.explain.explain_groups import GroupDef
    from openinterpretability.planning.explanation_targets import ShareMeter

    slug = "m--x/L2/S0123456789ab"
    monkeypatch.setattr(explain, "registry_labels", lambda wiki, model: {slug: ("VERIFIED",)})
    monkeypatch.setattr(explain_groups, "circuit_labels", lambda wiki, model: {})
    sup = GroupDef("superposition", "L2/S0123456789ab", slug, ((2, 1, 1.0),))
    order = [((2, 1, "positive"), 3.0, "", False), ((6, 7, "negative"), 1.0, "", False)]
    assert ShareMeter("m/x", order, [sup], tmp_path)() == pytest.approx(3.0 / 4.0)


def test_each_draw_counts_and_reads_the_wiki_it_is_given(registry, tmp_path, monkeypatch):  # #6066
    asked, slugs, read = [], [], []
    monkeypatch.setattr(planner, "stopped", lambda wiki: asked.append(wiki) or [])
    monkeypatch.setattr(
        planner,
        "load_states",
        lambda wiki, model=None: read.append((wiki, model)) or dict(registry.states),
    )
    monkeypatch.setattr(
        planner, "candidates_for", lambda state, s, *a: slugs.append(s) or iter(registry.follow)
    )
    registry.states = {A.slug: _state("REJECTED")}
    registry.follow = [_candidate("revise", 0.9)]
    draws = TargetedDraws([A, B], reviewer="rev/model")
    plan = draws(tmp_path, claims=[])
    draws(tmp_path, claims=[])
    assert draws.started == 2 and asked == [tmp_path, tmp_path] and slugs[0] == {A.slug}
    assert read == [(tmp_path, "m/x"), (tmp_path, "m/x")]
    assert plan.explored is False and plan.seed == 0


def test_targeted_draws_scopes_model_and_meters_accept_preloaded_registry(
    registry, tmp_path, monkeypatch
):
    from dataclasses import replace

    from openinterpretability import explain
    from openinterpretability.explain import explain_coverage, explain_groups
    from openinterpretability.planning.explanation_targets import (
        CoverageMeter,
        ShareMeter,
        explained_now,
        standby_targets,
    )

    seen_models = []
    monkeypatch.setattr(
        planner, "load_states", lambda wiki, model=None: seen_models.append(model) or {}
    )
    # Single model with default rank scopes load_states to that model.
    TargetedDraws([A, B], reviewer="r")(tmp_path, claims=[])
    assert seen_models[-1] == "m/x"
    # Expected-gain rank reads all models for cross-model VerifyOdds.
    TargetedDraws([A, B], reviewer="r", rank="expected")(tmp_path, claims=[])
    assert seen_models[-1] is None
    # Mixed models fall back to unfiltered load_states.
    other = replace(B, slug="other/L3/H4", model="m/y")
    TargetedDraws([A, other], reviewer="r")(tmp_path, claims=[])
    assert seen_models[-1] is None
    # Standby-only targets still scope to their single model.
    TargetedDraws([], reviewer="r", standby=[A])(tmp_path, claims=[])
    assert seen_models[-1] == "m/x"

    # Preloaded labels/circuits bypass registry_labels and circuit_labels calls.
    def fail_reload(*_a):
        raise AssertionError("reloaded")

    monkeypatch.setattr(explain, "registry_labels", fail_reload)
    monkeypatch.setattr(explain_groups, "circuit_labels", fail_reload)
    unit = (0, 1, "positive")
    slug = "m--x/L0/N1-positive"
    labels = {slug: ("VERIFIED",)}
    order = [(unit, 1.0, "", False)]
    assert len(standby_targets(order, [], "m/x", tmp_path, labels)) == 1
    assert explained_now("m/x", order, [], tmp_path, labels, {}) == {unit}
    sm = ShareMeter("m/x", order, [], tmp_path)
    sm._cache = (labels, {})
    assert sm.key() == [str(unit)] and sm() == 1.0
    monkeypatch.setattr(
        explain_coverage,
        "prompt_coverage",
        lambda *a, **k: {"coverage": 0.8, "random_draws": [0.1]},
    )
    cm = CoverageMeter("r", "m", "p", 1, -1, "m/x", order, [], tmp_path)
    cm._cache = (labels, {})
    assert cm() == 0.8


def test_a_draw_takes_the_largest_expected_gain_not_the_first_target(registry, tmp_path):
    from dataclasses import replace

    small, large = replace(A, gain=0.1), replace(B, gain=0.3)
    assert TargetedDraws([small, large], reviewer="r")(tmp_path, claims=[]).choice.slug == \
        small.slug  # the default: the plan's order  # fmt: skip
    draws = TargetedDraws([small, large], reviewer="rev/model", rank="expected")
    assert draws(tmp_path, claims=[]).choice.slug == large.slug  # both unstudied: 0.3 > 0.1
    # The head failed far from passing, and no head ever verified. So its chance is the
    # floor. Its expected gain (0.3 x 0.1) then falls below the unstudied pole's (0.1 x 0.5).
    failed = _state("NEEDS_REVISION")
    failed.history = [("NEEDS_REVISION", 0.3)]
    registry.states = {large.slug: failed}
    registry.follow = [_candidate("revise", 0.9)]
    assert draws(tmp_path, claims=[]).choice.slug == small.slug


def test_targets_with_no_gain_come_after_and_keep_their_order(registry, tmp_path):
    from dataclasses import replace

    unmeasured, measured = A, replace(B, gain=0.01)
    ranked = TargetedDraws([unmeasured, measured], reviewer="r", rank="expected")
    assert ranked(tmp_path, claims=[]).choice.slug == measured.slug
    first = TargetedDraws([A, replace(B, gain=None)], reviewer="r", rank="expected")(
        tmp_path, claims=[]
    )
    assert first.choice.slug == A.slug  # a tie: the plan's order


def test_a_target_with_no_follow_up_gives_way_to_the_next_best(registry, tmp_path):
    from dataclasses import replace

    best, next_ = replace(A, gain=0.5), replace(B, gain=0.1)
    registry.states = {best.slug: _state("NEEDS_REVISION")}
    registry.follow = []  # nothing the reviewer can run on the best target
    draws = TargetedDraws([best, next_], reviewer="rev/model", rank="expected")
    assert draws(tmp_path, claims=[]).choice.slug == next_.slug
    assert draws.done == {best.slug: "no follow-up the reviewer can run"}


def test_targets_carry_the_plans_gain():
    from openinterpretability.planning.explanation_targets import targets

    planned = [SimpleNamespace(entity="pole", units=[(1, 2, "positive")], commands=[],
                               target="L1/N2+", gain=0.25)]  # fmt: skip
    (t,) = targets(planned, "m/x")
    assert t.gain == 0.25


def test_a_stopped_opposite_pole_counts_as_studied(registry, tmp_path, monkeypatch):
    # The follow-ups see the stopped units as studied, so opposite_pole isn't offered (#7454).
    seen = []

    def follow_ups(state, slugs, claims, now):
        seen.append(set(slugs))
        return iter(registry.follow)

    monkeypatch.setattr(planner, "candidates_for", follow_ups)
    registry.states = {A.slug: _state("NEEDS_REVISION")}
    registry.stops = {"m/L1/N2-negative"}
    registry.follow = [_candidate("revise", 0.9)]
    TargetedDraws([A], reviewer="rev/model")(tmp_path, claims=[])
    assert seen == [{A.slug, "m/L1/N2-negative"}]


def test_a_unit_verified_at_the_start_is_drawn_once_it_turns_contested(registry, tmp_path,
                                                                       capsys):  # fmt: skip
    # #7773: another loop's record made L2/H3 CONTESTED, and the run never drew it.
    import dataclasses

    low, high = dataclasses.replace(A, gain=0.1), dataclasses.replace(B, gain=0.5)
    C = Target("m/L2/H3", "m/x", 2, "open-interpretability audit --model m/x --layer 2 "
               "--head 3 --selection attribution", "L2/H3", gain=0.3)  # fmt: skip
    registry.states = {C.slug: _state("VERIFIED")}
    draws = TargetedDraws([high, low], reviewer="rev/model", standby=[C])
    assert draws(tmp_path, claims=[]).choice.slug == B.slug and draws.standby == [C]
    registry.states = {C.slug: _state("CONTESTED"), B.slug: _state("VERIFIED")}
    registry.follow = [planner.Candidate(kind="resolve", model="m/x", weight=1.0,
                                         rationale="resolve", commands=["run resolve"],
                                         slug=C.slug, record="wiki/x.json")]  # fmt: skip
    plan = draws(tmp_path, claims=[])
    assert (plan.choice.kind, plan.choice.slug) == ("resolve", C.slug)
    assert [t.slug for t in draws.targets] == [B.slug, C.slug, A.slug]  # by gain
    assert draws.standby == [] and draws.attempts[C.slug] == 1
    assert "L2/H3 lost VERIFIED: a target again" in capsys.readouterr().out


def test_a_target_that_left_as_verified_rejoins_when_its_standing_falls(registry, tmp_path):
    registry.states = {A.slug: _state("VERIFIED")}
    draws = TargetedDraws([A, B], reviewer="rev/model")
    assert draws(tmp_path, claims=[]).choice.slug == B.slug
    assert draws.done == {A.slug: "VERIFIED"}
    registry.states = {A.slug: _state("CONTESTED")}
    registry.follow = [_candidate("resolve", 1.0)]
    assert draws(tmp_path, claims=[]).choice.slug == A.slug and draws.done == {}
    registry.states, registry.stops = {}, {A.slug}
    draws(tmp_path, claims=[])  # a done target for another reason stays done
    registry.stops = set()
    assert draws.done == {A.slug: "stopped (dead or default-on)"}
    assert draws(tmp_path, claims=[]).choice.slug == B.slug


def test_a_standby_unit_with_no_gain_goes_last(registry, tmp_path):
    C = Target("m/L2/H3", "m/x", 2, "audit", "L2/H3")
    draws = TargetedDraws([A, B], reviewer="rev/model", standby=[C])
    draws(tmp_path, claims=[])
    assert [t.slug for t in draws.targets] == [A.slug, B.slug, C.slug]


def test_standby_targets_are_the_orders_verified_units_not_already_chosen(tmp_path, monkeypatch):
    from openinterpretability import explain
    from openinterpretability.planning.explanation_targets import standby_targets

    order = [((1, 2, "positive"), 3.0, "", True), ((2, 3, "head"), 1.0, "", True),
             ((4, 5, "negative"), 4.0, "", False)]  # fmt: skip
    slugs = [explain._slug("m/x", u) for u, *_ in order]
    labels = {slugs[0]: ("VERIFIED", None, None), slugs[1]: ("VERIFIED", None, None),
              slugs[2]: ("REJECTED", None, None)}  # fmt: skip
    monkeypatch.setattr(explain, "registry_labels", lambda wiki, model: labels)
    chosen = [Target(slugs[0], "m/x", 1, "audit", "L1/N2+")]
    (head,) = standby_targets(order, chosen, "m/x", tmp_path)
    assert (head.slug, head.layer, head.label, head.gain) == (slugs[1], 2, "L2/H3", 1.0 / 8.0)
    assert head.audit.startswith("open-interpretability audit --model m/x --layer 2 --head 3")


def test_a_standby_unit_with_a_gain_goes_before_a_target_with_none(registry, tmp_path):
    C = Target("m/L2/H3", "m/x", 2, "audit", "L2/H3", gain=0.3)
    draws = TargetedDraws([A], reviewer="rev/model", standby=[C])
    assert draws(tmp_path, claims=[]).choice.slug == C.slug
    assert [t.slug for t in draws.targets] == [C.slug, A.slug]


def test_targeted_draws_skips_opposite_pole_candidates_with_different_slug(registry, tmp_path):
    opp = planner.Candidate(
        kind="opposite_pole",
        model="m/x",
        weight=2.0,
        rationale="opp",
        commands=["run opp"],
        slug="m/L1/N2-negative",
        record="wiki/x.json",
    )
    same = _candidate("new_hypothesis", 0.5)
    registry.states = {A.slug: _state("REJECTED")}
    registry.follow = [opp, same]
    draws = TargetedDraws([A], reviewer="rev/model")
    plan = draws(tmp_path, claims=[])
    assert plan.choice.kind == "new_hypothesis" and plan.choice.slug == A.slug

    # When only an opposite_pole candidate exists, the target finishes rather than auditing it.
    registry.follow = [opp]
    draws_only_opp = TargetedDraws([A], reviewer="rev/model")
    with pytest.raises(Finished):
        draws_only_opp(tmp_path, claims=[])
    assert draws_only_opp.done == {A.slug: "no follow-up the reviewer can run"}


def test_max_total_attempts_skips_targets_exhausted_in_registry_history(registry, tmp_path):
    tired = _state("REJECTED")
    tired.history = [("REJECTED", 0.5), ("NEEDS_REVISION", 0.7)]
    fresh = _state("REJECTED")
    fresh.history = [("REJECTED", 0.5)]
    registry.states = {A.slug: tired, B.slug: fresh}
    registry.follow = [_candidate("new_hypothesis", 0.9)]
    # Default max_total_attempts=0 does not cap prior history.
    assert TargetedDraws([A, B], reviewer="rev/model")(tmp_path, claims=[]).choice.slug == A.slug
    # With max_total_attempts=2, A (2 prior) is skipped and B (1 prior) is drawn.
    capped = TargetedDraws([A, B], reviewer="rev/model", max_total_attempts=2)
    assert capped(tmp_path, claims=[]).choice.slug == A.slug  # candidate mock's slug; target is B
    assert capped.done == {A.slug: "not VERIFIED after 2 total runs"}
    assert capped.attempts == {B.slug: 1}
    # Unstudied target (state=None) is never skipped by max_total_attempts.
    registry.states = {A.slug: tired}
    unstudied = TargetedDraws([A, B], reviewer="rev/model", max_total_attempts=2)
    assert unstudied(tmp_path, claims=[]).choice.slug == B.slug
