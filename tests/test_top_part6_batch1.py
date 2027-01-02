"""Unit tests for sweep, loop_sessions, head_sisters, and model_check."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import torch

from openinterpretability import model_check
from openinterpretability.core.schemas import ExperimentProvenance, HeadIdentifier
from openinterpretability.crossmodel import head_sisters
from openinterpretability.loops import loop_sessions
from openinterpretability.scans import sweep


def test_sweep_layer_sums_by_position_keys():
    sums = sweep.LayerSums(width=2, n_tokens=2, n_positions=2)
    acts = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    maxima = {"positive": torch.tensor([3.0, 4.0]), "negative": torch.tensor([1.0, 1.0])}
    sums.add(acts, [0, 1], [0.1, 0.2], maxima)
    assert torch.allclose(sums.pos_sums[0], torch.tensor([1.0, 2.0], dtype=torch.float64))
    assert torch.allclose(sums.pos_sums[1], torch.tensor([3.0, 4.0], dtype=torch.float64))
    assert torch.allclose(sums.pos_counts, torch.tensor([1.0, 1.0], dtype=torch.float64))


def test_loop_sessions_landed_pr_boundary_and_stranded_branch():
    since = datetime(2026, 11, 24, 1, 0, tzinfo=UTC)
    prs = [
        {
            "headRefName": "experiment/m-L1-N2-positive-revise-1124010000",
            "createdAt": "2026-11-24T01:00:00Z",
            "state": "MERGED",
            "url": "https://example/7",
            "isCrossRepository": False,
        }
    ]
    found = loop_sessions.landed_pr("m/L1/N2-positive", "revise", since, prs)
    assert found == ("https://example/7", True)

    out = {
        "ls-remote": "abc refs/heads/experiment/m-L1-N2-positive",
        "log": "2026-11-24T01:05:00+00:00",
        "diff": "wiki/experiments/r.json",
    }
    assert loop_sessions.stranded_branch(
        "m/L1/N2-positive", "explore", since, git=lambda *args: out.get(args[0], "")
    ) == ("experiment/m-L1-N2-positive", True)


def test_head_sisters_verified_heads_measure_pair_rows_and_run(tmp_path, record, monkeypatch):
    head_id = HeadIdentifier(model_name="m/a", layer=0, head_idx=0)
    prov1 = ExperimentProvenance(
        corpus="c",
        corpus_sha256="a" * 64,
        n_snippets=1,
        tokens_scanned=10,
        selection="random",
        model_revision="rev1",
        dtype="float32",
        harness_version="0.6.4",
    )
    prov2 = prov1.model_copy(update={"model_revision": "rev2"})
    h_rec1 = record.model_copy(
        update={
            "submission": record.submission.model_copy(
                update={"identifier": head_id, "provenance": prov1}
            ),
            "verdict": record.verdict.model_copy(update={"status": "VERIFIED"}),
        }
    )
    h_rec2 = h_rec1.model_copy(deep=True)
    h_rec3 = h_rec1.model_copy(
        update={"submission": h_rec1.submission.model_copy(update={"provenance": prov2})}
    )
    neuron_same_model = record.model_copy(
        update={
            "submission": record.submission.model_copy(
                update={
                    "identifier": record.submission.identifier.model_copy(
                        update={"model_name": "m/a"}
                    )
                }
            ),
            "verdict": record.verdict.model_copy(update={"status": "VERIFIED"}),
        }
    )
    vh = head_sisters.verified_heads([h_rec1, h_rec2, h_rec3, neuron_same_model], [], "m/a")
    assert set(vh) == {head_id.slug}
    assert vh[head_id.slug][1]["rev1"] == 2
    assert vh[head_id.slug][1]["rev2"] == 1

    import openinterpretability.harness.head_sisters as h_hs
    import openinterpretability.harness.sister_passes as h_sp
    import openinterpretability.harness.sisters as h_sis

    fake_runner = SimpleNamespace(n_layers=1, n_heads=2)
    monkeypatch.setattr(h_sis, "tokenize", lambda _r, t: [1, 2])
    monkeypatch.setattr(h_hs, "model_docs", lambda toks: toks)
    monkeypatch.setattr(
        h_hs,
        "head_strengths",
        lambda _r, _d, _n: (torch.ones(2, 2), torch.ones(2, 2)),
    )
    monkeypatch.setattr(h_sp, "_revision", lambda r: "rev-loaded" if r is fake_runner else None)
    got_m = head_sisters.measure(
        "m/a",
        "rev1",
        lambda _n, _rev: fake_runner,
        lambda _n, _rev: "RDR",
        ["hello"],
    )
    assert got_m.revision == "rev-loaded"

    # Pair rows: test coverage denominator 1 vs 2 and rotated rounding 4 vs 5 decimals.
    monkeypatch.setattr(h_hs, "paired_rows", lambda _a, _b: ([0], [0]))
    monkeypatch.setattr(
        head_sisters,
        "matches_of",
        lambda col, sa, sb, heads, pref, k: [
            head_sisters.HeadSisterMatch(
                layer=0, head_idx=0, pearson=0.9, back_slug=head_id.slug, back_pearson=0.9
            )
        ],
    )
    monkeypatch.setattr(h_hs, "pearson", lambda _a, _b: torch.tensor([[0.12346]]))
    m_a = head_sisters.Measured("m/a", "rev1", [[1, 2]], torch.ones(1, 1), torch.ones(1, 1), 1, 1)
    m_b = head_sisters.Measured("m/b", "revB", [[1, 2]], torch.ones(1, 1), torch.ones(1, 1), 1, 1)
    rows = head_sisters.pair_rows(
        {head_id.slug: (head_id, None)}, m_a, m_b, 5, {"corpus": "c", "corpus_sha256": "0" * 64}
    )
    assert rows[0].coverage == 1.0
    assert rows[0].rotated == 0.1235

    # head_sisters(): revision forwarding, echo messages, nested out parent, default k=5.
    seen_measure, seen_pair_k, echoes = [], [], []

    def spy_measure(name, rev, lr, lrd, txts):
        seen_measure.append((name, rev))
        return m_a if name == "m/a" else m_b

    def spy_pair(heads, a, b, k, common):
        seen_pair_k.append(k)
        return rows

    monkeypatch.setattr(head_sisters, "measure", spy_measure)
    monkeypatch.setattr(head_sisters, "pair_rows", spy_pair)
    monkeypatch.setattr(head_sisters, "null_hits", lambda a, b, shifts: [[0]])
    out_file = tmp_path / "deep" / "nested" / "sisters.jsonl"
    wrote = head_sisters.head_sisters(
        [h_rec1, h_rec2, h_rec3],
        lambda *_a: None,
        lambda *_a: None,
        out_file,
        ["hello"],
        [("m/a", "m/b")],
        corpus="c",
        corpus_sha256="0" * 64,
        errata=[],
        echo=echoes.append,
    )
    assert wrote == {("m/a", "m/b"): 1}
    assert seen_measure == [("m/a", "rev1"), ("m/b", None)]
    assert seen_pair_k == [5]
    assert "1 VERIFIED heads of m/a against m/b" in echoes
    assert out_file.exists()


def test_model_check_probes_layout_ablation_final_read_and_check(monkeypatch):
    import openinterpretability.harness.wiring as wiring_mod

    assert model_check._probe("item", lambda: "ok") == model_check.Finding("item", "pass", "ok")

    class FakeNorm(torch.nn.Module):
        def forward(self, x):
            return x

    class AltNorm(torch.nn.Module):
        def forward(self, x):
            return x

    class FakeRunner:
        layers = [torch.nn.Module(), torch.nn.Module()]
        n_layers = 2
        n_heads = 4
        layer_path = "blk"
        down_proj_path = "dp"
        model = SimpleNamespace(config=SimpleNamespace(activation_function="gelu"))

        def mlp(self, layer):
            assert layer == 0
            return torch.nn.Linear(2, 2)

        def mlp_width(self, layer):
            return 16 if layer == 0 else 99

        def attn_out(self, layer):
            assert layer == 0
            return torch.nn.Linear(2, 2)

        def head_dim(self, layer):
            return 8 if layer == 0 else 99

        def mlp_norm(self, layer):
            return FakeNorm() if layer == 0 else AltNorm()

        def final_norm(self):
            return FakeNorm()

    monkeypatch.setattr(wiring_mod, "parallel_residual", lambda _r: False)
    runner = FakeRunner()
    assert model_check.mlp_family(runner) == "plain, gelu"
    assert model_check._final_norm(runner) == "FakeNorm"
    assert model_check._attention(runner) == "4 heads of width 8"
    assert model_check._residual(runner) == "sequential: the MLP reads its own layer's heads"
    assert model_check.layout(runner) == [
        model_check.Finding("layers", "pass", "2 at blk"),
        model_check.Finding("MLP", "pass", "16 neurons, read at dp"),
        model_check.Finding("MLP family", "pass", "plain, gelu"),
        model_check.Finding("attention", "pass", "4 heads of width 8"),
        model_check.Finding("norm before the MLP", "pass", "FakeNorm"),
        model_check.Finding("final norm", "pass", "FakeNorm"),
        model_check.Finding("block", "pass", "sequential: the MLP reads its own layer's heads"),
    ]

    # _ablation: non-finite, positive (0 < max < 1, fail), negative (max == 0, pass).
    ablate_calls = []

    def spy_ablate(peak, pole):
        ablate_calls.append((peak, pole))
        return ("ABL", peak, pole)

    monkeypatch.setattr(model_check, "ablate_pole", spy_ablate)

    class AblRunner:
        n_layers = 2

        def __init__(self, acts, move):
            self._acts = acts
            self._move = move

        def layer_activations(self, _inp, layers):
            return {layers[0]: self._acts}

        def run_with_interventions(self, _inp, interventions=None):
            if interventions and self._move:
                return torch.tensor([1.0, 2.0])
            return torch.tensor([0.0, 0.0])

    nan_acts = torch.tensor([[[float("nan"), 0.0]]])
    assert model_check._ablation(AblRunner(nan_acts, True), "x") == model_check.Finding(
        "neurons", "fail", "layer 1 gives values that are not finite"
    )

    # Shape (2, 3, 4): batch=2, seq=3, neurons=4. Peak is neuron 2 at [1, 2, 2] = 0.5 (>0, <1).
    pos_acts = torch.zeros(2, 3, 4)
    pos_acts[0, 1, 0] = 0.1
    pos_acts[1, 2, 2] = 0.5
    assert model_check._ablation(AblRunner(pos_acts, False), "x") == model_check.Finding(
        "ablation", "fail", "ablating L1/N2 positive leaves the logits"
    )
    assert ablate_calls[-1] == (2, "positive")

    # Negative pole with max == 0.0 (kills > 0 vs >= 0) and abs peak at neuron 3 = -2.0.
    neg_acts = torch.zeros(2, 3, 4)
    neg_acts[1, 0, 3] = -2.0
    assert model_check._ablation(AblRunner(neg_acts, True), "x") == model_check.Finding(
        "ablation", "pass", "ablating L1/N3 negative moves the logits"
    )
    assert ablate_calls[-1] == (3, "negative")

    # _final_read: no final norm, mismatch, and match; checks neuron_output_direction(0, 0).
    class NoNormRunner:
        def final_norm(self):
            return None

    assert model_check._final_read(NoNormRunner(), "x") == model_check.Finding(
        "final read", "fail", "no final norm to read"
    )

    class ReadRunner:
        def __init__(self, width):
            self._norm = FakeNorm()
            self._width = width

        def final_norm(self):
            return self._norm

        def run_with_interventions(self, _inp):
            self._norm(torch.zeros(1, 2, self._width))

        def neuron_output_direction(self, layer, neuron):
            return torch.zeros(8 if (layer, neuron) == (0, 0) else 4)

    assert model_check._final_read(ReadRunner(4), "x") == model_check.Finding(
        "final read", "fail", "read widths [4], residual stream 8"
    )
    assert model_check._final_read(ReadRunner(8), "x") == model_check.Finding(
        "final read", "pass", "the final norm reads a 8-wide residual stream"
    )

    # check(): forwards inputs to smoke, name to config_findings, and concatenates all three.
    smoke_args, cfg_args = [], []
    f_lay = [model_check.Finding("l", "pass", "ok")]
    f_smk = [model_check.Finding("s", "pass", "ok")]
    f_cfg = [model_check.Finding("c", "pass", "ok")]
    monkeypatch.setattr(model_check, "layout", lambda _r: list(f_lay))
    monkeypatch.setattr(
        model_check,
        "smoke",
        lambda r, inp=model_check.SMOKE_TEXT: smoke_args.append((r, inp)) or list(f_smk),
    )
    monkeypatch.setattr(
        model_check,
        "config_findings",
        lambda n: cfg_args.append(n) or list(f_cfg),
    )
    assert model_check.check(runner, "org/m", "TOK") == f_lay + f_smk + f_cfg
    assert smoke_args == [(runner, "TOK")]
    assert cfg_args == ["org/m"]
