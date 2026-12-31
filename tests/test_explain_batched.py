"""The batched coverage measure (``openinterpretability/explain/explain_batched.py``, #7061)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from openinterpretability import explain as ex
from openinterpretability.explain import explain_coverage as ec
from openinterpretability.explain.explain_batched import KeptSets
from openinterpretability.explain.explain_groups import HEAD
from tests.conftest import FakeTokenizer

TEXTS = ["the cat sat on the mat", "a dog ran in the park and sat", "hello there friend"] * 3
PROMPT = "the cat sat on"


@pytest.fixture
def gpt2(tiny_gpt2, tmp_path, monkeypatch):
    from openinterpretability.harness.hooks import NeuronHookRunner

    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    return runner, ex.unit_means(runner, "tiny", TEXTS, 200)


def _reference(runner, means, units, token, explained=()):
    """The raw coverage of ``units`` with one forward pass per set, as keep_hooks gives it."""
    clean = ec._log_prob(runner, PROMPT, token, -1)
    ablated = ec._log_prob(runner, PROMPT, token, -1, ec.keep_hooks(runner, means, []))
    kept = ec._log_prob(runner, PROMPT, token, -1,
                        ec.keep_hooks(runner, means, [*explained, *units]))  # fmt: skip
    return ec._raw(clean, ablated, kept)


SETS = [[], [(0, 3, "positive")], [(1, 0, HEAD)], [(0, 3, "positive"), (0, 3, "negative")],
        [(0, 1, "negative"), (1, 5, "positive"), (0, 1, HEAD), (1, 1, HEAD)]]  # fmt: skip


def test_each_set_gets_what_keep_hooks_gives_it_one_pass_at_a_time(gpt2):
    runner, means = gpt2
    assert means.heads  # the tiny GPT-2 has heads, so both hooks are checked
    token = 5
    sets = KeptSets(runner, means, PROMPT, token, -1, explained=[], batch=2)  # three batches
    found = sets.raw(SETS)
    expected = [_reference(runner, means, s, token) for s in SETS]
    assert found == pytest.approx(expected, abs=1e-4)
    # Nothing kept is the ablated run. The batched pass and the single one differ by float32
    # rounding, which depends on the CPU's kernels: 4e-5 on one machine (#8377).
    assert found[0] == pytest.approx(0.0, abs=1e-4)
    assert len(set(round(v, 4) for v in found)) > 2  # the sets differ, so the test can tell


def test_the_explained_units_are_kept_in_every_set(gpt2):
    runner, means = gpt2
    explained = [(1, 0, HEAD), (0, 2, "positive")]
    sets = KeptSets(runner, means, PROMPT, 7, -1, explained=explained)
    assert sets.raw(SETS[1:3]) == pytest.approx(
        [_reference(runner, means, s, 7, explained) for s in SETS[1:3]], abs=1e-4
    )


def test_the_clean_and_ablated_runs_match_the_one_pass_measure(gpt2):
    runner, means = gpt2
    sets = KeptSets(runner, means, PROMPT, 3, -1, explained=[])
    assert sets.clean == pytest.approx(ec._log_prob(runner, PROMPT, 3, -1), abs=1e-5)
    ablated = ec._log_prob(runner, PROMPT, 3, -1, ec.keep_hooks(runner, means, []))
    assert sets.ablated == pytest.approx(ablated, abs=1e-5)


def test_a_model_with_no_heads_is_scored_on_its_neurons(toy_runner, tmp_path, monkeypatch):
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    means = ex.unit_means(toy_runner, "toy", TEXTS, 200)
    assert not means.heads
    units = [[], [(0, 1, "positive")], [(1, 2, "negative"), (2, 0, "positive")]]
    found = KeptSets(toy_runner, means, PROMPT, 4, -1, explained=[]).raw(units)
    assert found == pytest.approx([_reference_toy(toy_runner, means, u) for u in units], abs=1e-4)


def _reference_toy(runner, means, units):
    return _reference(runner, means, units, 4)


def test_no_coverage_when_ablating_every_unit_changes_nothing(monkeypatch):
    sets = KeptSets.__new__(KeptSets)  # a measure whose clean and ablated runs are equal
    sets.clean = sets.ablated = -2.0
    sets.explained = []
    assert sets.raw([[], [(0, 1, "positive")]]) == [None, None]
    sets.ablated = -2.0 - 1e-10  # still within the tolerance of 1e-9
    assert sets.raw([[]]) == [None]


def test_a_span_just_outside_the_tolerance_gives_a_value(monkeypatch):
    sets = KeptSets.__new__(KeptSets)
    sets.clean, sets.ablated, sets.explained, sets.batch = -2.0, -2.0 - 1e-8, [], 256
    empty = lambda _prefix, found: (torch.zeros(1, len(found), 1),)  # noqa: E731
    monkeypatch.setattr(sets, "_mask_rows", empty, raising=False)
    monkeypatch.setattr(sets, "_log_probs", lambda masks: [-2.0] * masks[0].shape[1], raising=False)
    assert sets.raw([[]]) == [pytest.approx(1.0)]
    assert sets.raw([]) == []
    # raw_masks has its own check, for masks that a caller built.
    sets.ablated = sets.clean
    assert sets.raw_masks((torch.zeros(1, 3, 1),)) == [None, None, None]


def test_the_masks_mark_each_kind_of_unit_in_its_own_row():
    sets = KeptSets.__new__(KeptSets)
    runner = SimpleNamespace(n_layers=2, n_heads=3, device=torch.device("cpu"))
    sets.runner, sets.width, sets.means = runner, 4, SimpleNamespace(heads={0: None})
    sets.explained = []
    rows = [[(0, 1, "positive")], [(1, 2, "negative"), (1, 0, HEAD)]]
    positive, negative, heads = sets.masks(rows)
    assert positive.shape == (2, 2, 4) and heads.shape == (2, 2, 3)
    assert positive.nonzero().tolist() == [[0, 0, 1]]
    assert negative.nonzero().tolist() == [[1, 1, 2]]
    assert heads.nonzero().tolist() == [[1, 1, 0]]


def test_the_explained_units_are_in_every_row_of_the_masks_and_without_heads_one_column():
    sets = KeptSets.__new__(KeptSets)
    runner = SimpleNamespace(n_layers=1, n_heads=5, device=torch.device("cpu"))
    sets.runner, sets.width, sets.means = runner, 3, SimpleNamespace(heads={})
    sets.explained = [(0, 2, "positive")]
    positive, _, heads = sets.masks([[], [(0, 0, "positive")]])
    assert positive.nonzero().tolist() == [[0, 0, 2], [0, 1, 0], [0, 1, 2]]
    assert heads.shape == (1, 2, 1)  # no heads to keep, so n_heads is never read


def test_edited_masks_drop_a_unit_from_one_row(gpt2):
    runner, means = gpt2
    sets = KeptSets(runner, means, PROMPT, 5, -1, explained=[])
    both = [(0, 3, "positive"), (1, 0, HEAD)]
    masks = sets.masks([both, both])
    masks[2][1, 1, 0] = False  # row 1 drops the head
    found = sets.raw_masks(masks)
    assert found == pytest.approx(sets.raw([both, both[:1]]), abs=1e-5)
    assert found[0] != pytest.approx(found[1], abs=1e-4)


def test_one_batch_or_many_give_the_same_values(gpt2):
    runner, means = gpt2
    one = KeptSets(runner, means, PROMPT, 5, -1, explained=[], batch=len(SETS))
    many = KeptSets(runner, means, PROMPT, 5, -1, explained=[], batch=1)
    assert one.raw(SETS) == pytest.approx(many.raw(SETS), abs=1e-4)  # float32 rounding by batch


def test_masks_are_made_one_batch_at_a_time(gpt2, monkeypatch):
    # The masks of every row at once took tens of GB on Qwen2.5-1.5B (#8340).
    runner, means = gpt2
    one = KeptSets(runner, means, PROMPT, 5, -1, explained=[], batch=len(SETS))
    many = KeptSets(runner, means, PROMPT, 5, -1, explained=[], batch=2)
    rows, made = [], many._mask_rows
    monkeypatch.setattr(many, "_mask_rows", lambda p, sets: rows.append(len(sets)) or made(p, sets))
    assert many.raw(SETS) == pytest.approx(one.raw(SETS), abs=1e-4)
    assert rows == [2] * (len(SETS) // 2) + [1] * (len(SETS) % 2)
    rows.clear()
    prefix = [(1, 0, HEAD)]
    # A head is always active, so each row runs but [(1, 0, HEAD)], which the prefix keeps.
    extras = [[(la, h, HEAD)] for la in range(2) for h in range(2)]
    extras.append([(0, 0, HEAD), (1, 1, HEAD)])
    assert many.raw_add(prefix, extras) == pytest.approx(one.raw_add(prefix, extras), abs=1e-4)
    assert rows == [1, 2, 2]  # the base state's one row, then the 4 rows in batches of 2


def test_raw_add_matches_raw_and_skips_inactive_or_already_kept_poles(gpt2, monkeypatch):
    runner, means = gpt2
    explained = [(0, 1, "positive")]
    prefix = [(1, 0, HEAD)]
    # A 2-token prompt leaves 1 token past token 0, so every neuron has an inactive pole.
    short_prompt = "the cat"
    sets = KeptSets(runner, means, short_prompt, 5, -1, explained=explained)
    extras = [
        [],
        [(0, 1, "positive")],  # already in explained
        [(1, 0, HEAD)],  # already in prefix
        [(0, 0, HEAD)],  # active head
        *[
            [(la, i, p)]
            for la in range(2)
            for i in range(sets.width)
            for p in ("positive", "negative")
        ],
    ]
    found = sets.raw_add(prefix, extras)
    expected = sets.raw([[*prefix, *e] for e in extras])
    assert found == pytest.approx(expected, abs=1e-4)
    # Second call with same prefix reuses cached base state and skips raw_masks for no-ops.
    forward_calls = []
    orig_raw_masks = sets.raw_masks
    monkeypatch.setattr(
        sets, "raw_masks", lambda m: forward_calls.append(m[0].shape[1]) or orig_raw_masks(m)
    )
    _, _, pos_act, neg_act = sets._base_state(prefix)
    inactive_pos = [
        [(la, i, "positive")] for la in range(2) for i in range(sets.width) if not pos_act[la][i]
    ]
    inactive_neg = [
        [(la, i, "negative")] for la in range(2) for i in range(sets.width) if not neg_act[la][i]
    ]
    assert inactive_pos and inactive_neg
    no_ops = [inactive_pos[0], inactive_neg[0], [(0, 1, "positive")], [(1, 0, HEAD)]]
    skipped = sets.raw_add(prefix, no_ops)
    assert forward_calls == []
    assert skipped == pytest.approx([expected[0]] * len(no_ops), abs=1e-4)
    # Mixing one active and one inactive pole runs raw_masks for only the active row.
    active_pos = next(
        [(la, i, "positive")]
        for la in range(2)
        for i in range(sets.width)
        if pos_act[la][i] and (la, i, "positive") not in explained
    )
    mixed = sets.raw_add(prefix, [inactive_pos[0], active_pos])
    assert forward_calls == [1]
    assert mixed == pytest.approx(
        sets.raw([[*prefix, *inactive_pos[0]], [*prefix, *active_pos]]), abs=1e-4
    )


def test_raw_add_handles_zero_span_empty_extras_and_headless_model(
    toy_runner, tmp_path, monkeypatch
):
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    means = ex.unit_means(toy_runner, "toy", TEXTS, 200)
    ks = KeptSets(toy_runner, means, PROMPT, 4, -1, explained=[(0, 0, "positive")])
    extras = [[(0, 1, "positive")], [(1, 2, "negative")], [(0, 0, "positive")]]
    assert ks.raw_add([], extras) == pytest.approx(ks.raw(extras), abs=1e-4)
    assert ks.raw_add([], []) == []
    zero = KeptSets.__new__(KeptSets)
    zero.clean, zero.ablated = 0.0, 1e-9  # exact tolerance boundary
    assert zero.raw_add([], extras) == [None, None, None]
    zero.ablated = 1e-8  # outside tolerance: returns [] for empty extras
    assert zero.raw_add([], []) == []


def test_mask_rows_device_negative_prefix_and_neurons_hook_exact_boundary():
    sets = KeptSets.__new__(KeptSets)
    runner = SimpleNamespace(n_layers=1, n_heads=2, device=torch.device("meta"))
    sets.runner, sets.width, sets.means = runner, 3, SimpleNamespace(heads={0: None})
    sets.explained = [(0, 1, "negative")]
    pos, neg, hd = sets._mask_rows([(0, 0, HEAD)], [[]])
    assert pos.device.type == "meta" and neg.device.type == "meta" and hd.device.type == "meta"
    # Verify negative pole in explained lands in neg, not pos.
    sets.runner = SimpleNamespace(n_layers=1, n_heads=2, device=torch.device("cpu"))
    pos_c, neg_c, hd_c = sets._mask_rows([(0, 0, HEAD)], [[]])
    assert pos_c.nonzero().tolist() == [] and neg_c.nonzero().tolist() == [[0, 0, 1]]
    assert hd_c.nonzero().tolist() == [[0, 0, 0]]
    # _neurons: act == 0.0 is kept by neither pole (> 0 / < 0), and mean casts to act dtype.
    sets.means = SimpleNamespace(neurons={0: torch.tensor([5.0, 5.0], dtype=torch.float32)})
    hook = sets._neurons(
        0, torch.ones(1, 1, 2, dtype=torch.bool), torch.ones(1, 1, 2, dtype=torch.bool)
    )
    out = hook(torch.zeros(1, 2, 2, dtype=torch.float16))
    assert out.dtype == torch.float16
    assert out[0, 0].tolist() == [0.0, 0.0] and out[0, 1].tolist() == [5.0, 5.0]


def test_forward_pos_slices_output_head_for_negative_and_positive_positions(gpt2, monkeypatch):
    runner, means = gpt2
    seen = []
    head = runner.model.get_output_embeddings()
    handle = head.register_forward_hook(lambda _m, _in, out: seen.append(out.shape) or None)
    try:
        # Negative position (-1) and positive position (1) both slice head input to seq=1.
        ks_neg = KeptSets(runner, means, PROMPT, 5, -1, explained=[])
        ks_pos = KeptSets(runner, means, PROMPT, 5, 1, explained=[])
        assert ks_neg.raw([[(0, 1, "positive")]])[0] is not None
        assert ks_pos.raw([[(0, 1, "positive")]])[0] is not None
    finally:
        handle.remove()
    assert seen and all(shape[1] == 1 for shape in seen)

    # Verify _forward_pos passes use_cache=False on HF models and falls back when no nn.Module head.
    calls = []
    orig_fwd = runner.forward
    monkeypatch.setattr(runner, "forward", lambda enc: calls.append(dict(enc)) or orig_fwd(enc))
    ks_neg._forward_pos(2)
    assert calls[-1]["use_cache"] is False and calls[-1]["input_ids"].shape[0] == 2

    mock_sets = KeptSets.__new__(KeptSets)
    logits = torch.arange(24, dtype=torch.float16).reshape(2, 3, 4)
    mock_sets.ids = torch.zeros(1, 3, dtype=torch.long)
    mock_sets.position = 1
    mock_sets.runner = SimpleNamespace(
        model=None, forward=lambda enc: logits[: enc["input_ids"].shape[0]]
    )
    got = mock_sets._forward_pos(2)
    assert got.dtype == torch.float32 and torch.equal(got, logits[:, 1].float())


def test_grad_deltas_matches_first_order_and_handles_headless_and_zero_span(
    gpt2, toy_runner, tmp_path, monkeypatch
):
    runner, means = gpt2
    explained = [(0, 1, "positive")]
    prefix = [(1, 0, HEAD)]
    ks = KeptSets(runner, means, PROMPT, 5, -1, explained=explained)
    res = ks.grad_deltas(prefix)
    assert res is not None
    n_pos, n_neg, h_del, kept = res
    assert kept == {(0, 1, "positive"), (1, 0, HEAD)}
    assert len(n_pos) == runner.n_layers and len(n_neg) == runner.n_layers
    assert len(h_del) == runner.n_layers and len(h_del[0]) == runner.n_heads
    # For last-layer neurons (no downstream nonlinearity), grad_deltas is close to raw_add delta.
    base = ks.raw([prefix])[0]
    last = runner.n_layers - 1
    exact = ks.raw_add(prefix, [[(last, i, "positive")] for i in range(ks.width)])
    diffs = [abs((e - base) - n_pos[last][i]) for i, e in enumerate(exact)]
    assert max(diffs) < 0.1 and any(abs(v) > 1e-4 for v in n_pos[last])
    assert any(abs(v) > 1e-4 for v in n_neg[last]) and any(abs(v) > 1e-4 for v in h_del[0])

    # Headless model returns empty head deltas list.
    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    toy_means = ex.unit_means(toy_runner, "toy", TEXTS, 200)
    toy_ks = KeptSets(toy_runner, toy_means, PROMPT, 4, -1, explained=[])
    toy_res = toy_ks.grad_deltas([])
    assert toy_res is not None and toy_res[2] == []
    assert len(toy_res[0]) == toy_runner.n_layers

    # Zero-span prompt returns None (including exact 1e-9 boundary).
    zero = KeptSets.__new__(KeptSets)
    zero.clean, zero.ablated = 0.0, 1e-9
    assert zero.grad_deltas([]) is None
