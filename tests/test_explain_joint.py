"""The lazy greedy plan for one prompt or many (``explain_joint.py``, #7061)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from openinterpretability.explain import explain_joint as ej


class Table:
    """A prompt whose raw coverage of a kept set is ``table[frozenset(units)]``, else 0."""

    def __init__(self, table: dict):
        self.table, self.calls = {frozenset(k): v for k, v in table.items()}, []

    def raw(self, sets):
        self.calls.append(len(sets))
        return [self.table.get(frozenset(units), 0.0) for units in sets]


def _exps(*names):
    return [SimpleNamespace(target=n, units=[n]) for n in names]


def test_one_prompt_picks_by_coverage_and_counts_a_pair_that_helps_only_together():
    prompt = Table({"": 0.1, "a": 0.15, "c": 0.4, "bc": 0.7, "ac": 0.42})
    plan = ej.greedy([prompt], _exps("a", "b", "c"), 0.6)
    assert [e.target for e in plan.chosen] == ["c", "b"]
    assert plan.now == [0.1] and plan.picked == [0.7] and plan.reached == 1
    assert plan.gains == pytest.approx([0.3, 0.3])
    assert plan.scans == 1  # one full scan, then the pool was enough


def test_the_pool_holds_the_best_by_the_last_scan_and_a_stall_scans_again():
    # By the first scan, "a" and "b" are best. With "a" kept, neither "b" nor the others help
    # until "c", which the first scan ranked last, is scored again.
    prompt = Table({"a": 0.3, "b": 0.2, "ac": 0.9})
    plan = ej.greedy([prompt], _exps("a", "b", "d", "c"), 0.8, pool=2)
    assert [e.target for e in plan.chosen] == ["a", "c"]
    assert plan.scans == 2
    # Now, the first scan, the pool [a, b], the pool [b, d], the second scan, then its pool.
    assert prompt.calls == [1, 4, 2, 2, 3, 2]


def test_the_plan_stops_when_nothing_helps_and_says_the_target_is_not_reached():
    prompt = Table({"a": 0.2})
    plan = ej.greedy([prompt], _exps("a", "b"), 0.5)
    assert [e.target for e in plan.chosen] == ["a"] and plan.picked == [0.2]
    assert plan.reached == 0 and plan.scans == 2


def test_a_gain_below_epsilon_does_not_count_as_help():
    prompt = Table({"": 0.2, "a": 0.2 + ej.EPSILON / 2})
    assert ej.greedy([prompt], _exps("a"), 0.5).chosen == []
    prompt = Table({"": 0.2, "a": 0.2 + 2 * ej.EPSILON})
    assert [e.target for e in ej.greedy([prompt], _exps("a"), 0.5).chosen] == ["a"]


def test_a_reached_target_needs_no_pick_and_no_scan():
    prompt = Table({"": 0.9})
    plan = ej.greedy([prompt], _exps("a"), 0.8)
    assert plan.chosen == [] and plan.scans == 0 and plan.reached == 1
    assert prompt.calls == [1]  # only the coverage now


def test_a_prompt_within_the_tolerance_has_reached_its_target():
    prompt = Table({"": 0.2, "a": 1.0 - ej.TOLERANCE / 2, "ab": 1.0})
    plan = ej.greedy([prompt], _exps("a", "b"), 1.0)
    assert [e.target for e in plan.chosen] == ["a"] and plan.reached == 1
    prompt = Table({"": 0.2, "a": 1.0 - 2 * ej.TOLERANCE, "ab": 1.0})
    assert [e.target for e in ej.greedy([prompt], _exps("a", "b"), 1.0).chosen] == ["a", "b"]


def test_steps_cap_the_picks():
    prompt = Table({"a": 0.1, "ab": 0.2, "abc": 0.3})
    plan = ej.greedy([prompt], _exps("a", "b", "c"), 1.0, steps=2)
    assert [e.target for e in plan.chosen] == ["a", "b"]


def test_no_candidates_leaves_the_plan_empty():
    plan = ej.greedy([Table({})], [], 0.5)
    assert plan.chosen == [] and plan.scans == 1 and plan.picked == [0.0]


def test_many_prompts_share_a_unit_studied_once():
    # "s" helps both prompts a little. "x" helps only the first prompt, but more.
    first = Table({"s": 0.4, "x": 0.5, "sx": 0.9, "sy": 0.4, "sxy": 0.9})
    second = Table({"s": 0.4, "y": 0.3, "sy": 0.9, "sx": 0.45, "sxy": 0.9})
    plan = ej.greedy([first, second], _exps("x", "s", "y"), 0.8)
    assert [e.target for e in plan.chosen] == ["s", "x", "y"]
    assert plan.picked == pytest.approx([0.9, 0.9]) and plan.reached == 2
    assert plan.gains[0] == pytest.approx(0.8)  # summed over both prompts


def test_a_prompt_past_the_target_adds_nothing_to_the_value():
    # "a" raises the first prompt past the target, "b" lifts the second, which needs it.
    first = Table({"": 0.9, "a": 1.0, "b": 0.9, "ab": 1.0})
    second = Table({"": 0.0, "b": 0.05, "ab": 0.05})
    plan = ej.greedy([first, second], _exps("a", "b"), 0.8)
    assert [e.target for e in plan.chosen] == ["b"]


def test_capped_coverage_is_at_most_one_and_minus_one_when_missing():
    plan = ej.greedy([Table({"": 1.4})], _exps("a"), 1.0)
    assert plan.now == [1.0]
    missing = SimpleNamespace(raw=lambda sets: [None] * len(sets))
    assert ej.greedy([missing], _exps("a"), 0.5).now == [-1.0]


def test_candidates_of_several_plans_keep_each_target_once_in_first_seen_order():
    a, b, c = _exps("a", "b", "c")
    other_b = SimpleNamespace(target="b", units=["b"])
    found = ej.candidates_of([SimpleNamespace(experiments=[b, a]),
                              SimpleNamespace(experiments=[other_b, c])])  # fmt: skip
    assert found == [b, a, c] and found[0] is b


def test_greedy_uses_raw_add_when_the_scorer_provides_it():
    seen = []

    class FastTable(Table):
        def raw_add(self, prefix, extras):
            seen.append((list(prefix), [list(u) for u in extras]))
            return self.raw([[*prefix, *u] for u in extras])

    prompt = FastTable({"": 0.1, "a": 0.4, "b": 0.2, "ab": 0.8})
    plan = ej.greedy([prompt], _exps("a", "b"), 0.7)
    assert [e.target for e in plan.chosen] == ["a", "b"]
    assert seen[0] == ([], [["a"], ["b"]])
    assert seen[-1][0] == ["a"]


class GradTable(Table):
    """Mock scorer supporting ``raw_add`` and ``grad_deltas`` for gradient-guided greedy tests."""

    def __init__(self, table: dict, deltas_fn):
        super().__init__(table)
        self.deltas_fn = deltas_fn
        self.grad_calls: list[list] = []

    def raw_add(self, prefix, extras):
        return self.raw([[*prefix, *u] for u in extras])

    def grad_deltas(self, prefix):
        self.grad_calls.append(list(prefix))
        return self.deltas_fn(prefix)


def test_greedy_grad_guided_ranks_poles_heads_refreshes_and_falls_back(monkeypatch):
    from openinterpretability.explain.explain_groups import HEAD

    u_pos = (0, 0, "positive")
    u_neg = (0, 1, "negative")
    u_head = (0, 0, HEAD)
    u_kept = (0, 2, "positive")
    u_nonlin = (0, 3, "positive")
    cands = [
        SimpleNamespace(target=f"u{i}", units=[u])
        for i, u in enumerate([u_pos, u_neg, u_head, u_kept, u_nonlin])
    ]

    # Prompt 1: u_head and u_neg help linearly; u_nonlin helps only nonlinearly (0 gradient).
    # Prompt 2: zero-span (grad_deltas returns None), verifying None handling.
    def deltas1(prefix):
        if u_head not in prefix:
            return ([[0.05, 0.0, 0.9, 0.0]], [[0.0, 0.1, 0.0, 0.0]], [[0.4]], {u_kept})
        return ([[0.05, 0.0, 0.0, 0.0]], [[0.0, 0.3, 0.0, 0.0]], [[0.0]], {u_kept, u_head})

    p1 = GradTable(
        {
            frozenset(): 0.1,
            frozenset([u_head]): 0.5,
            frozenset([u_head, u_neg]): 0.65,
            frozenset([u_head, u_neg, u_nonlin]): 0.95,
        },
        deltas1,
    )
    p2 = SimpleNamespace(
        raw=lambda sets: [None] * len(sets),
        raw_add=lambda prefix, extras: [None] * len(extras),
        grad_deltas=lambda _p: None,
    )
    # Use GRAD_REFRESH=1 and pool=2 so stale refresh + exact nonlinear fallback both trigger.
    monkeypatch.setattr(ej, "GRAD_REFRESH", 1)
    monkeypatch.setattr(ej, "GRAD_POOL", 2)
    plan = ej.greedy([p1, p2], cands, 0.9, pool=5)
    assert [e.target for e in plan.chosen] == ["u2", "u1", "u4"]
    assert plan.reached == 1 and len(p1.grad_calls) >= 2

    # A stale gradient order with no gain refreshes gradients once before falling back to exact.
    monkeypatch.setattr(ej, "GRAD_REFRESH", 10)
    monkeypatch.setattr(ej, "GRAD_POOL", 1)
    stale_calls = []

    def stale_deltas(prefix):
        stale_calls.append(list(prefix))
        if not prefix:
            # First scan ranks u_pos first, u_neg second; after picking u_pos, pool=1 sees u_neg=0.
            return ([[0.4, 0.0, 0.0, 0.0]], [[0.0, 0.01, 0.0, 0.0]], [[0.0]], set())
        # Refresh ranks u_head first, which actually improves coverage.
        return ([[0.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]], [[0.5]], set(prefix))

    p_stale = GradTable(
        {
            frozenset(): 0.1,
            frozenset([u_pos]): 0.4,
            frozenset([u_pos, u_head]): 0.95,
        },
        stale_deltas,
    )
    plan2 = ej.greedy([p_stale], [cands[0], cands[1], cands[2]], 0.9, pool=3)
    assert [e.target for e in plan2.chosen] == ["u0", "u2"]
    assert len(stale_calls) == 2

    # Stops cleanly when neither gradient nor exact fallback finds a gain; empty candidates too.
    p_dead = GradTable({frozenset(): 0.1}, lambda _p: ([[0.0]], [[0.0]], [[0.0]], set()))
    dead_plan = ej.greedy([p_dead], [cands[0]], 0.9)
    assert dead_plan.chosen == [] and len(p_dead.grad_calls) == 1 and dead_plan.scans == 2
    assert ej.greedy([p_dead], [], 0.9).chosen == []

    # Direct grad_rank check kills pole == "positive" mutations.
    s_direct = ej._Search(
        [GradTable({}, lambda _p: ([[0.8, 0.0]], [[0.0, 0.2]], [[]], set()))],
        [cands[1], cands[0]],
        0.9,
    )
    assert [e.target for e in s_direct.grad_rank([0.1])] == ["u0", "u1"]

    # Exact scan cadence with GRAD_REFRESH=2 (no refresh at pick 2, refresh at pick 3) + Progress.
    monkeypatch.setattr(ej, "GRAD_REFRESH", 2)
    monkeypatch.setattr(ej, "GRAD_POOL", 3)
    prog_labels = []
    orig_prog = ej.Progress
    monkeypatch.setattr(
        ej, "Progress", lambda label, total: prog_labels.append(label) or orig_prog(label, total)
    )
    cadence = GradTable(
        {
            frozenset(): 0.1,
            frozenset([u_pos]): 0.3,
            frozenset([u_pos, u_neg]): 0.5,
            frozenset([u_pos, u_neg, u_head]): 0.95,
        },
        lambda p: ([[0.4, 0.0]], [[0.0, 0.3]], [[0.2]], set(p)),
    )
    cad_plan = ej.greedy([cadence], [cands[0], cands[1], cands[2]], 0.9, pool=3)
    assert [e.target for e in cad_plan.chosen] == ["u0", "u1", "u2"]
    assert len(cadence.grad_calls) == 2 and cad_plan.scans == 2
    assert prog_labels == ["experiments picked for the plan, at most"]


def test_rest_gains_sum_each_prompt_capped_at_the_target_with_the_picks_kept():
    # "a" is picked. "b" lowers the first prompt, which stays above the target, and lowers the
    # second prompt, which is below it. "c" raises the second prompt past the target (#12924).
    first = Table({"": 0.5, "a": 1.0, "ab": 0.95, "ac": 1.0})
    second = Table({"": 0.2, "a": 0.6, "ab": 0.5, "ac": 0.95})
    plan = ej.greedy([first, second], _exps("a"), 0.9)
    assert [e.target for e in plan.chosen] == ["a"]
    gains = ej.rest_gains([first, second], plan, _exps("b", "c"))
    assert gains == pytest.approx([-0.1, 0.3])
    assert ej.rest_gains([first, second], plan, []) == []
