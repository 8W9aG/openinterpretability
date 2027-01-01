"""The base rate of the multi-dimensional feature check (scripts/manifold_base_rate.py, #8531)."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from openinterpretability.core.analysis.manifold import ManifoldPole
from openinterpretability.harness.scoring import manifold
from scripts import manifold_base_rate as br
from scripts import manifold_base_rate_math as bm


def _rows(family: str, kind: str) -> torch.Tensor:
    """A batch of row matrices of one kind.

    Args:
        family: The family, which gives the number of members.
        kind: Dense, sparse with ties, rank 2 or silent.
    """
    n = len(manifold.FAMILIES[family][1])
    x = torch.rand(40, n, 6, generator=torch.Generator().manual_seed(n))
    if kind == "sparse":
        return torch.where(x > 0.7, x, 0.0)
    if kind == "rank 2":
        x[:, :, 2:] = 0.0
    return x * (kind != "silent")


@pytest.mark.parametrize("family", manifold.FAMILIES)
@pytest.mark.parametrize("kind", ["dense", "sparse", "rank 2", "silent"])
def test_score_batch_agrees_with_the_check(family, kind):
    rows = _rows(family, kind)
    found = bm.score_batch(manifold.FAMILIES[family][0], rows)
    for i, one in enumerate(rows):
        want = manifold.family_manifold(family, one, 0.5)
        if found.noise[i]:  # rounding noise, which the batched SVD need not repeat
            continue
        assert float(found.score[i]) == pytest.approx(want.score, abs=1e-3)
        assert float(found.p_value[i]) == pytest.approx(want.p_value, abs=2e-3)
        assert float(found.roundness[i]) == pytest.approx(want.roundness or 0.0, abs=1e-3)


def test_noise_marks_a_shape_in_components_with_no_variance():
    rows = torch.zeros(1, 7, 6)
    rows[0, 1, 2] = 0.7  # one pole on one day: one component, so no plane
    assert bm.score_batch("circle", rows).noise.tolist() == [True]
    assert bm.score_batch("line", rows).noise.tolist() == [False]


def test_without_frequency_removes_a_frequency_line_and_keeps_the_rest():
    f = torch.tensor([3.0, 2.0, 2.5, 0.0])
    other = torch.tensor([1.0, 0.0, 0.0, 1.0])
    rows = torch.stack([2 * f + 1, other], dim=1)[None]
    left = bm.without_frequency(rows, f)
    assert left[0, :, 0].tolist() == [0.0] * 4
    assert left[0, :, 1].abs().max() > 0.1
    assert float(left[0, :, 1] @ (f - f.mean()).double()) == pytest.approx(0.0, abs=1e-9)


def test_control_sets_match_case_tokens_and_frequency_and_hold_no_ordered_word(monkeypatch):
    monkeypatch.setattr(br, "NEAREST", 8)
    _, words = manifold.FAMILIES["weekdays"]
    counts = Counter(dict.fromkeys(words, 100))
    letters = "abcdefghij"
    near = [f"Nam{a}{b}" for a in letters for b in letters][:20]
    counts.update(dict.fromkeys(near, 101))
    counts.update({"Faraway": 9000, "lower": 100, "Second": 100, "Sat": 100, "USA": 100})
    counts.update({"Longname": 100})

    def length(word):
        """Give one word a second token.

        Args:
            word: The word.
        """
        return 2 if word == "Longname" else 1

    sets = br.control_sets(words, counts, length, 0)
    assert len(sets) == br.SETS and all(len(set(s)) == len(words) for s in sets)
    assert {w for s in sets for w in s} <= set(near)
    assert sets == br.control_sets(words, counts, length, 0)


class _Runner:
    """A model whose activations depend on the text's length only."""

    n_layers = 1

    def tokenizer(self, text, **_):
        """Give one token for each character.

        Args:
            text: The text.
        """
        return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def mlp_width(self, layer):
        """Give the width.

        Args:
            layer: Unused.
        """
        return 3

    def layer_activations(self, text, layers):
        """Give fixed activations for ``text``.

        Args:
            text: The text.
            layers: The layers.
        """
        g = torch.Generator().manual_seed(sum(map(ord, text)))
        return {la: torch.randn(1, len(text), 3, generator=g) for la in layers}


def test_word_table_reads_what_word_vector_reads():
    picked = [(2, "negative"), (0, "positive")]
    poles = [ManifoldPole(neuron_idx=n, pole=p) for n, p in picked]
    cols = br.columns(picked, 3)
    table = br.word_table(_Runner(), ["Monday", "cat"])[0]
    for i, word in enumerate(("Monday", "cat")):
        want = manifold.word_vector(_Runner(), 0, poles, word)
        assert torch.allclose(table[i, cols], want)


def test_score_units_agrees_with_the_check_on_the_real_family():
    scales, poles = [2.0, 1.5], [[2, "negative"], [0, "positive"]]
    row = br.unit_row("random", None, 0, [SimpleNamespace(neuron_idx=n, pole=p) for n, p in poles],
                      torch.tensor(scales), 4.0, unit="L0/N2-negative")  # fmt: skip
    assert row["poles"] == poles and row["threshold"] == 1.0
    sets = {f: [list(reversed(w))] * 3 for f, (_, w) in manifold.FAMILIES.items()}
    log_f = {w: float(len(w)) for _, words in manifold.FAMILIES.values() for w in words}
    (got,) = br.score_units(_Runner(), [row], sets, log_f, "cpu")
    axes = [ManifoldPole(neuron_idx=n, pole=p) for n, p in poles]
    for family, (_, words) in manifold.FAMILIES.items():
        rows = torch.stack([manifold.word_vector(_Runner(), 0, axes, w) for w in words])
        want = manifold.family_manifold(family, rows, 1.0, torch.tensor(scales))
        found = got["families"][family]
        assert found["p"] == pytest.approx(want.p_value, abs=2e-3)
        assert found["active"] == want.active_members
        # A reversed family traces the same line or circle, so each control scores the same.
        assert found["matched_p"] == 1.0
    assert set(got["arc"]) == {"weekdays", "months"}


def test_device_helpers_pick_available_backend(monkeypatch):
    cleared = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append("cuda"))
    assert br._model_device() == "cuda"
    assert br._score_device() == "cuda"
    br._empty_cache()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: cleared.append("mps"))
    assert br._model_device() == "mps"
    assert br._score_device() == "cpu"
    br._empty_cache()

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert br._model_device() == "cpu"
    assert br._score_device() == "cpu"
    br._empty_cache()
    assert cleared == ["cuda", "mps"]


def test_random_rows_scans_in_layer_order_and_passes_cache(monkeypatch):
    seen = []

    def fake_scan(runner, texts, layer, neuron, pole, *, window_tokens, cache):
        seen.append((layer, neuron, pole, cache))
        if not seen or len(seen) == 1:
            return SimpleNamespace(correlated=[], examples=[], first_token_floor=False)
        corr = [SimpleNamespace(neuron_idx=0, pole="positive")]
        ex = [SimpleNamespace(max_activation=2.0)]
        return SimpleNamespace(correlated=corr, examples=ex, first_token_floor=False)

    monkeypatch.setattr("openinterpretability.harness.scanning.scan.scan_neuron", fake_scan)
    monkeypatch.setattr(br, "_scales", lambda r, la, poles, ex, skip: torch.ones(len(poles)))
    runner = SimpleNamespace(n_layers=6, mlp_width=lambda layer: 10)
    sentinel = object()
    rows = list(br.random_rows(runner, ["hi"], "random", None, 8, set(), cache=sentinel))
    assert len(rows) == 8
    layers = [layer for layer, _, _, _ in seen]
    assert layers == sorted(layers)
    assert all(c is sentinel for _, _, _, c in seen)
    assert rows[0]["poles"] == [] and rows[1]["poles"] != []
