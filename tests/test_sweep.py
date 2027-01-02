"""``open-interpretability sweep``: cheap statistics for every pole (#3961)."""

import json
import math

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.explain import _captured
from openinterpretability.scans import sweep as sw

TEXTS = ["a b c d e f g h", "h g f e d c b a", "a c e g b d f h"] * 20
WIDTH = 8


@torch.no_grad()
def _acts(runner, layer: int) -> tuple[torch.Tensor, list[int]]:
    """Every window's activations of ``layer`` after its first token, and the token ids."""
    rows, ids = [], []
    for window in sw.windows(runner, TEXTS, 400, WIDTH):
        act = _captured(runner, runner.encode(torch.tensor([window])), False)[1][layer]
        rows.append(act[0, 1:].double().cpu())
        ids += window[1:]
    return torch.cat(rows), ids


def test_the_sweep_matches_a_direct_computation(toy_runner):
    rows = sw.sweep(toy_runner, TEXTS, 400, WIDTH)
    act, ids = _acts(toy_runner, 1)
    width = act.shape[1]
    assert len(rows) == toy_runner.n_layers * width * 2
    for neuron in (0, width - 1):
        pos = next(
            r for r in rows if (r["layer"], r["neuron"], r["pole"]) == (1, neuron, "positive")
        )
        neg = next(
            r for r in rows if (r["layer"], r["neuron"], r["pole"]) == (1, neuron, "negative")
        )
        a = act[:, neuron]
        assert pos["max_activation"] == pytest.approx(float(a.clamp(min=0).max()))
        assert neg["max_activation"] == pytest.approx(float((-a).clamp(min=0).max()))
        top = float(a.max())
        if top > 0:
            assert pos["active_share"] == pytest.approx(
                float((a >= 0.25 * top).double().mean()), abs=0.03
            )
        means = {t: float(a[[i for i, s in enumerate(ids) if s == t]].mean()) for t in set(ids)}
        fitted = torch.tensor([means[t] for t in ids], dtype=torch.float64)
        r2 = 1 - float(((a - fitted) ** 2).sum() / ((a - a.mean()) ** 2).sum())
        assert pos["token_r2"] == pytest.approx(r2, abs=1e-6)
        assert neg["token_r2"] == pos["token_r2"]  # the same variance for both signs
        counts = {t: ids.count(t) for t in set(ids)}
        logf = torch.tensor([math.log(counts[t] / len(ids)) for t in ids], dtype=torch.float64)
        pearson = float(torch.corrcoef(torch.stack([a, logf]))[0, 1])
        assert pos["frequency_correlation"] == pytest.approx(pearson, abs=1e-6)
        assert neg["frequency_correlation"] == pytest.approx(-pearson, abs=1e-6)
        assert pos["logit_kurtosis"] == pytest.approx(
            float(sw.weight_stats(toy_runner, 1)["logit_kurtosis"][neuron]), rel=1e-6
        )
        assert 0 <= pos["position_r2"] <= 1


def test_the_weight_statistics_read_the_output_weights_through_the_unembedding(toy_runner):
    stats = sw.weight_stats(toy_runner, 0)
    w = toy_runner.down_proj(0).weight.detach().float().T
    assert stats["output_norm"][3] == pytest.approx(float(w[3].norm()))
    lens = w @ toy_runner.model.get_output_embeddings().weight.detach().float().T
    assert stats["logit_kurtosis"][3] == pytest.approx(float(sw.kurtosis(lens[3:4])[0]), rel=1e-5)


def test_a_silent_pole_has_an_empty_shape():
    shape = sw._shape(
        torch.tensor([5.0] + [0.0] * (sw.BINS - 1), dtype=torch.float64),
        (torch.arange(sw.BINS) + 0.5) / sw.BINS,
    )
    assert shape == {"active_share": 0.0, "hist_mean": 0.0, "hist_std": 0.0, "hist_top_half": 0.0}


def test_the_shape_of_a_pole_that_fires_high():
    hist = torch.zeros(sw.BINS, dtype=torch.float64)
    hist[0], hist[sw.BINS - 1] = 3, 1  # 3 silent tokens, 1 at the maximum
    shape = sw._shape(hist, (torch.arange(sw.BINS, dtype=torch.float64) + 0.5) / sw.BINS)
    assert shape["active_share"] == 0.25 and shape["hist_top_half"] == 0.25
    assert shape["hist_mean"] == pytest.approx((sw.BINS - 0.5) / sw.BINS) and shape["hist_std"] == 0


def test_no_variance_explains_nothing():
    sums = torch.tensor([[2.0]], dtype=torch.float64)
    counts = torch.tensor([2.0], dtype=torch.float64)
    assert float(sw.explained(sums, counts, torch.tensor([2.0]), torch.tensor([2.0]), 2)[0]) == 0.0


def test_the_command_writes_one_row_per_pole(toy_runner, tmp_path, monkeypatch):
    from openinterpretability.cli import cli

    monkeypatch.setattr(
        "openinterpretability.cli.auditing.cli_sweep._load_runner", lambda *a, **k: toy_runner
    )
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS))
    out = tmp_path / "sweep.jsonl"
    args = [
        "sweep",
        "--model",
        "toy",
        "--corpus",
        str(corpus),
        "--tokens",
        "400",
        "--window",
        str(WIDTH),
        "--out",
        str(out),
    ]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0]["model"] == "toy" and rows[0]["tokens"] == 400
    assert {r["pole"] for r in rows} == {"positive", "negative"}
    assert f"{len(rows)} poles" in result.output


def test_kurtosis_of_small_and_off_centre_rows():
    # [0, 0, 0, 4]: mean 1, variance 3, fourth moment 21, so 21 / 9 - 3
    assert float(sw.kurtosis(torch.tensor([[0.0, 0.0, 0.0, 4.0]]))[0]) == pytest.approx(-2 / 3)
    # a variance of 0.01 must not be clamped up
    small = torch.tensor([[0.1, -0.1, 0.1, -0.1]], dtype=torch.float64)
    assert float(sw.kurtosis(small)[0]) == pytest.approx(-2.0)


def test_explained_with_a_small_variance():
    # values 0.1, 0.1, 0.3, 0.3 in two groups (plus one unused group): the groups explain all of it
    sums = torch.tensor([[0.2], [0.6], [0.0]], dtype=torch.float64)
    counts = torch.tensor([2.0, 2.0, 0.0], dtype=torch.float64)
    r2 = sw.explained(sums, counts, torch.tensor([0.8]), torch.tensor([0.2]), 4)
    assert float(r2[0]) == pytest.approx(1.0)


def _sums(acts: list[float], log_freq: list[float]) -> sw.LayerSums:
    """The running sums of one neuron over the given tokens."""
    a = torch.tensor(acts, dtype=torch.float64)
    f = torch.tensor(log_freq, dtype=torch.float64)
    return sw.LayerSums(1, count=len(acts), total=a.sum()[None], square=(a**2).sum()[None],
                        freq=(a * f).sum()[None], freq_total=float(f.sum()),
                        freq_square=float((f**2).sum()))  # fmt: skip


def test_the_frequency_correlation_is_pearsons_with_small_values():
    acts, logf = (
        [0.01, 0.02, 0.04, 0.03],
        [-1.2, -1.1, -1.0, -1.05],
    )  # a log-frequency variance below 1
    want = float(torch.corrcoef(torch.tensor([acts, logf], dtype=torch.float64))[0, 1])
    assert float(sw._correlation(_sums(acts, logf))[0]) == pytest.approx(want)


def test_a_neuron_with_no_variance_has_no_frequency_correlation():
    assert float(sw._correlation(_sums([1.0, 1.0], [-1.0, -2.0]))[0]) == 0.0


def test_the_spread_and_upper_share_of_a_histogram():
    hist = torch.zeros(sw.BINS, dtype=torch.float64)
    hist[sw.BINS // 3 + 1], hist[sw.BINS - 1] = 1, 1  # one below half the maximum, one at it
    centres = (torch.arange(sw.BINS, dtype=torch.float64) + 0.5) / sw.BINS
    shape = sw._shape(hist, centres)
    low, high = float(centres[sw.BINS // 3 + 1]), float(centres[sw.BINS - 1])
    assert shape["hist_std"] == pytest.approx((high - low) / 2)
    assert shape["hist_top_half"] == 0.5


def test_the_sums_add_each_windows_frequency_terms():
    s = sw.LayerSums(1, n_tokens=3, n_positions=2)
    top = {"positive": torch.tensor([1.0], dtype=torch.float64),
           "negative": torch.tensor([1.0], dtype=torch.float64)}  # fmt: skip
    lf1 = -1.1234567890123
    s.add(torch.tensor([[0.5], [0.2]]), [0, -1], [lf1, -2.0], top)
    s.add(torch.tensor([[0.1], [0.4]]), [0, -1], [-1.0, -3.0], top)
    assert float(s.freq[0]) == pytest.approx(0.5 * lf1 + 0.2 * -2 + 0.1 * -1 + 0.4 * -3)
    assert s.freq_total == pytest.approx(lf1 - 6.0, abs=1e-12)
    assert s.freq_square == pytest.approx(lf1**2 + 14.0, abs=1e-12)
    assert s.singleton_count == 2
    assert float(s.singleton_sum[0]) == pytest.approx(0.2 + 0.4)
    assert float(s.singleton_sq[0]) == pytest.approx(0.2**2 + 0.4**2)


def test_windows_leave_out_a_short_last_window():
    from types import SimpleNamespace as N

    runner = N(tokenizer=N(encode=lambda t: list(range(len(t)))))
    assert [len(w) for w in sw.windows(runner, ["x" * 16], 100, 8)] == [8, 8]
    assert [len(w) for w in sw.windows(runner, ["x" * 15], 100, 8)] == [8]


def test_pole_rows_give_each_poles_histogram_and_the_neurons_weights():
    s = sw.LayerSums(1, n_tokens=2, n_positions=3)
    top = {
        "positive": torch.tensor([1.0], dtype=torch.float64),
        "negative": torch.tensor([1.0], dtype=torch.float64),
    }
    s.add(torch.tensor([[0.95], [0.0], [-0.5]]), [0, 1, 0], [-1.0, -2.0, -1.0], top)
    weights = {"output_norm": torch.tensor([2.5]), "logit_kurtosis": torch.tensor([7.0])}
    pos, neg = sw.pole_rows(4, s, top, weights)
    assert (pos["layer"], pos["neuron"], pos["pole"]) == (4, 0, "positive")
    centre = (int(0.95 * sw.BINS) + 0.5) / sw.BINS  # the one lit bin of the positive pole
    assert pos["hist_mean"] == pytest.approx(centre) and pos["hist_std"] == 0.0
    assert neg["hist_mean"] == pytest.approx((int(0.5 * sw.BINS) + 0.5) / sw.BINS)
    assert pos["output_norm"] == 2.5 and neg["logit_kurtosis"] == 7.0


def test_dense_r2_matches_float64_dict_to_1e_6(toy_runner):
    """Centered float32 sums + singleton folding match float64 reference R² to 1e-6 (#8007)."""
    # Put singletons BEFORE repeated tokens so dense repeated indices stay in 0..n_repeated-1.
    mixed_texts = ["x y z q w e r t u i o p", *TEXTS]
    rows = sw.sweep(toy_runner, mixed_texts, 450, WIDTH)
    cut = sw.windows(toy_runner, mixed_texts, 450, WIDTH)
    act_rows, ids = [], []
    for window in cut:
        a_win = _captured(toy_runner, toy_runner.encode(torch.tensor([window])), False)[1][0]
        act_rows.append(a_win[0, 1:].detach().double().cpu())
        ids += window[1:]
    act = torch.cat(act_rows)
    pos_ids = [i % (WIDTH - 1) for i in range(len(ids))]
    for neuron in range(act.shape[1]):
        a = act[:, neuron]
        row = next(
            r for r in rows if (r["layer"], r["neuron"], r["pole"]) == (0, neuron, "positive")
        )
        for key, group_ids in (("token_r2", ids), ("position_r2", pos_ids)):
            means = {
                g: float(a[[i for i, x in enumerate(group_ids) if x == g]].mean())
                for g in set(group_ids)
            }
            fitted = torch.tensor([means[g] for g in group_ids], dtype=torch.float64)
            denom = float(((a - a.mean()) ** 2).sum())
            ref = 0.0 if denom <= 1e-12 else 1.0 - float(((a - fitted) ** 2).sum()) / denom
            assert row[key] == pytest.approx(ref, abs=1e-6)
    # Pure-singleton slice (all tokens distinct, n_repeated == 0): token_r2 must be 1.0.
    singles = sw.sweep(toy_runner, ["abcdefghij"], 20, 8)
    assert any(r["token_r2"] == pytest.approx(1.0, abs=1e-6) for r in singles)


def test_token_index_maps_repeated_and_folds_singletons():
    """Repeated tokens (count >= 2) get dense 0..k-1 indices; singletons get -1 (#8007)."""
    index_map, n_repeated, log_freq = sw._token_index([[99, 20, 10, 10, 30, 30, 30]])
    assert n_repeated == 2
    assert index_map == {20: -1, 10: 0, 30: 1}
    assert log_freq[20] == pytest.approx(math.log(1 / 6))
    assert log_freq[10] == pytest.approx(math.log(2 / 6))
    assert log_freq[30] == pytest.approx(math.log(3 / 6))


def test_block_wise_sweep_matches_single_block_and_cli_layers(toy_runner, tmp_path, monkeypatch):
    """Running pass 2 one layer at a time produces identical rows and --layers forwards."""
    from openinterpretability.cli import cli

    full = sw.sweep(toy_runner, TEXTS, 400, WIDTH, layers=toy_runner.n_layers)
    blocked = sw.sweep(toy_runner, TEXTS, 400, WIDTH, layers=1)
    assert blocked == full
    assert sw.sweep(toy_runner, ["short"], 400, WIDTH) == []
    assert sw.block_size(24, 4864, 2214) == 6
    assert sw.block_size(6, 2048, 2214) == 6
    assert sw.block_size(10, 1024, 32768) == 2  # exact 256 MB/layer -> 2 layers in 512 MB cap
    assert sw.block_size(10, 1024, 32769) == 1  # 1 token over 256 MB/layer drops to 1 layer
    assert sw.block_size(10, 0, 0) == 10  # zero width/tokens clamps per_layer to 1
    assert sw.block_size(24, 4864, 2214, layers=100) == 24
    assert sw.block_size(24, 4864, 2214, layers=0) == 1

    seen = []
    monkeypatch.setattr(
        "openinterpretability.cli.auditing.cli_sweep._load_runner", lambda *a, **k: toy_runner
    )
    monkeypatch.setattr(
        sw, "sweep", lambda r, texts, tokens, width, layers=None: seen.append(layers) or []
    )
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"text": "hello world"}\n')
    res = CliRunner().invoke(
        cli,
        [
            "sweep",
            "--model",
            "toy",
            "--corpus",
            str(corpus),
            "--layers",
            "2",
            "--out",
            str(tmp_path / "o.jsonl"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen == [2]
