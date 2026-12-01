"""Sister heads across models (#4438): strengths, matches, the rotated reference and rows."""

from __future__ import annotations

import copy
import random
from collections import Counter

import pytest
import torch
from click.testing import CliRunner

from openinterpretability import cli_sisters, head_sisters
from openinterpretability.builder import wiki as wiki_module
from openinterpretability.cli import cli
from openinterpretability.core.identifiers import HeadIdentifier
from openinterpretability.harness import head_sisters as hs
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.sisters import Tokens, tokenize
from tests.conftest import FakeTokenizer

TEXTS = ["abcabcabc hello", "hello hello world", "zyxw vut", "mixed case 123", "aaaa bbbb"]


def _head(record, model, layer, head, status="VERIFIED"):
    ident = HeadIdentifier(model_name=model, layer=layer, head_idx=head)
    return record.model_copy(update={
        "submission": record.submission.model_copy(update={"identifier": ident}),
        "verdict": record.verdict.model_copy(update={"status": status}),
    })  # fmt: skip


@pytest.fixture
def runner(tiny_gpt2):
    return NeuronHookRunner(tiny_gpt2, FakeTokenizer())


def _docs(runner):
    return hs.model_docs([tokenize(runner, t) for t in TEXTS])


def test_a_heads_strength_is_its_write_away_from_its_mean(runner, monkeypatch):
    monkeypatch.setenv("OPENINTERPRETABILITY_ROTATION_CACHE", "0")
    docs = _docs(runner)
    strengths, rotated = hs.head_strengths(runner, docs, "tiny", batch_tokens=16)  # in groups
    assert strengths.shape == rotated.shape == (sum(len(t) - 1 for t in TEXTS), 2 * 2)
    z = torch.cat([runner.head_outputs(text, 1)[0, 1:] for text in TEXTS])
    mean = z.reshape(len(z), -1).mean(0)
    for head in range(2):
        w_o = runner.head_output_weights(1, head).float()
        want = ((z[:, head] - mean.reshape(2, -1)[head]) @ w_o.T).norm(dim=-1)
        torch.testing.assert_close(strengths[:, 2 + head], want, atol=1e-4, rtol=0)
    assert not torch.allclose(rotated, strengths, atol=1e-3)  # other units than the heads


def test_with_no_turn_the_pseudo_heads_are_the_heads(runner, monkeypatch):
    monkeypatch.setattr(hs, "rotation", lambda name, layer, width: torch.eye(width))
    strengths, rotated = hs.head_strengths(runner, _docs(runner) + [hs.Doc([3], [])], "tiny")
    torch.testing.assert_close(rotated, strengths, atol=1e-4, rtol=0)


def test_a_rotation_keeps_the_layers_write():
    weights = torch.randn(3, 5, 2)
    turn, _ = torch.linalg.qr(torch.randn(6, 6))
    z = torch.randn(4, 6)
    write = torch.einsum("nhd,hed->ne", z.reshape(4, 3, 2), weights)
    turned = hs.turned_weights(weights, turn)
    again = torch.einsum("nhd,hed->ne", (z @ turn.T).reshape(4, 3, 2), turned)
    torch.testing.assert_close(again, write, atol=1e-4, rtol=0)


def test_with_no_shared_boundary_the_rows_are_still_indices():
    rows_a, rows_b = hs.paired_rows([Tokens([1], [1])], [Tokens([2], [1])])
    assert rows_a.dtype == rows_b.dtype == torch.long and len(rows_a) == 0


def test_each_layer_has_its_own_rotation(runner, monkeypatch):
    calls = []
    monkeypatch.setattr(hs, "rotation", lambda *a: calls.append(a) or torch.eye(a[2]))
    hs.head_strengths(runner, _docs(runner), "tiny")
    assert calls == [("tiny", 0, 32), ("tiny", 1, 32)]


def test_paired_rows_count_past_a_text_of_one_token():
    a = [Tokens([1], [1]), Tokens([1, 2], [1, 2])]
    b = [Tokens([5, 6], [1, 2]), Tokens([5, 6], [1, 2])]
    assert [d.positions for d in hs.model_docs(a)] == [[], [1]]
    assert [rows.tolist() for rows in hs.paired_rows(a, b)] == [[0], [1]]
    assert [rows.tolist() for rows in hs.paired_rows(b, a)] == [[1], [0]]
    with pytest.raises(ValueError):  # the two lists must be the same texts
        hs.paired_rows(a, b[:1])


def test_the_inputs_go_to_the_models_device():
    from types import SimpleNamespace

    seen = []
    fake = type(
        "R",
        (),
        {
            "tokenizer": SimpleNamespace(pad_token_id=7),
            "n_layers": 1,
            "device": torch.device("meta"),
            "run_with_interventions": lambda self, i, head_interventions: seen.append(i),
        },
    )()
    hs._outputs(fake, [hs.Doc([1, 2], [1]), hs.Doc([3, 4, 5], [1, 2])])
    assert {t.device.type for t in seen[0].values()} == {"meta"}
    assert set(seen[0]) == {"input_ids", "attention_mask"}

    seen_cpu = []
    fake_cpu = type(
        "R",
        (),
        {
            "tokenizer": SimpleNamespace(pad_token_id=7),
            "n_layers": 1,
            "device": torch.device("cpu"),
            "run_with_interventions": lambda self, i, head_interventions: seen_cpu.append(i),
        },
    )()
    hs._outputs(fake_cpu, [hs.Doc([1, 2], [1]), hs.Doc([3, 4, 5], [1, 2])])
    assert seen_cpu[0]["input_ids"].tolist() == [[1, 2, 7], [3, 4, 5]]
    assert seen_cpu[0]["attention_mask"].tolist() == [[1, 1, 0], [1, 1, 1]]


def test_strengths_of_subtracts_mean_and_means_handles_single_token(monkeypatch):
    assert hs.strengths_of(
        torch.tensor([[3.0, 4.0]]), torch.tensor([3.0, 4.0]), torch.eye(2)[None]
    ).tolist() == [[0.0]]

    monkeypatch.setattr(hs, "_outputs", lambda r, docs: {0: torch.tensor([[6.0, 8.0]])})
    means = hs._means(None, [hs.Doc([1, 2], [1])], 16)
    assert means[0].tolist() == [6.0, 8.0]


def test_pearson_and_columns():
    x = torch.tensor([[1.0], [2.0], [3.0], [5.0]])
    y = torch.cat([2 * x, -x, torch.ones(4, 1)], dim=1)
    assert hs.pearson(x, y).round(decimals=4).tolist() == [[1.0, -1.0, 0.0]]
    # Scale == 1e-12 exactly returns 0.0 (> 1e-12, not >= 1e-12).
    tiny = torch.tensor([[-0.5e-6], [0.5e-6], [-0.5e-6], [0.5e-6]], dtype=torch.float64)
    assert hs.pearson(tiny, tiny).item() == 0.0
    assert hs.head_of(5, 2) == (2, 1) and hs.head_of(1, 2) == (0, 1)
    assert hs.head_weights(type("R", (), {"n_heads": 3, "head_output_weights":
                                          lambda self, layer, h: torch.ones(4, 2) * h})(), 0
                           )[:, 0, 0].tolist() == [0.0, 1.0, 2.0]  # fmt: skip


def test_matches_are_ranked_and_point_back(runner):
    s = torch.tensor([[1.0, 0.0, 2.0], [2.0, 1.0, 1.0], [4.0, 0.0, 3.0], [3.0, 2.0, 0.0]])
    found = head_sisters.matches_of(0, s, s[:, [2, 0]], (3, 1), "m", 2)
    assert [(m.layer, m.head_idx) for m in found] == [(1, 0), (0, 0)]  # column 1 is s's 0
    assert found[0].pearson == 1.0 and found[0].back_slug == "m/L0/H0"
    assert found[1].back_slug == "m/L0/H2" and found[1].back_pearson == 1.0


def _row(**fields):
    match = {"layer": 0, "head_idx": 1, "pearson": 0.8, "back_slug": "m/L0/H0",
             "back_pearson": 0.8}  # fmt: skip
    base = {"slug": "m/L0/H0", "other": "o", "model_revision": None, "other_revision": None,
            "corpus": "c", "corpus_sha256": "s", "tokens": 3, "coverage": 1.0,
            "matches": [match], "rotated": 0.5, "layers": 1, "other_layers": 1}  # fmt: skip
    return head_sisters.HeadSisterRow.model_validate(base | fields)


def test_a_sister_is_a_mutual_best_match_above_the_rotated_reference():
    assert _row().sister is not None
    assert _row(rotated=0.8).sister is None  # not above the reference
    assert _row(matches=[_row().matches[0].model_copy(update={"back_slug": "m/L0/H1"})]
                ).sister is None  # not mutual  # fmt: skip
    assert _row(matches=[]).sister is None


def test_pinned_and_missing_rows(tmp_path):
    assert head_sisters.pinned(Counter({None: 3})) is None
    assert head_sisters.pinned(Counter({"a": 1, "b": 2, None: 5})) == "b"
    assert head_sisters.load_rows(None) == []
    (tmp_path / "rows.jsonl").write_text(_row().model_dump_json() + "\n\n")
    assert head_sisters.load_rows(tmp_path / "rows.jsonl") == [_row()]


def test_matches_round_both_correlations_to_four_places():
    torch.manual_seed(0)
    s = torch.randn(50, 4)
    found = head_sisters.matches_of(0, s, s + torch.randn(50, 4), (4, 4), "m", 3)
    for r in [m.pearson for m in found] + [m.back_pearson for m in found]:
        assert r == round(r, 4) and 0 < abs(r) < 1


def test_the_rotated_reference_is_the_first_matchs_layer_only():
    # Model a has one head, and b has two layers of one head. The match is b's L0/H0.
    # The pseudo-head of b's layer 1 tracks a's head better. The reference must not see it.
    torch.manual_seed(0)
    x = torch.randn(40)
    tokens = [Tokens(list(range(41)), list(range(1, 42)))]
    a = head_sisters.Measured("a", "r1", tokens, x[:, None], None, 1, 1)
    noise = torch.randn(40)
    s_b = torch.stack([x + 0.1 * noise, torch.randn(40)], 1)
    r_b = torch.stack([torch.randn(40), x], 1)
    b = head_sisters.Measured("b", "r2", tokens, s_b, r_b, 2, 1)
    ident = HeadIdentifier(model_name="a", layer=0, head_idx=0)
    (row,) = head_sisters.pair_rows(
        {"a/L0/H0": (ident, None)}, a, b, 2, {"corpus": "c", "corpus_sha256": "s"}
    )
    assert (row.matches[0].layer, row.model_revision, row.other_revision) == (0, "r1", "r2")
    assert row.rotated < 0.5 and row.tokens == 40 and row.coverage == 1.0


def test_coverage_is_the_share_of_the_source_positions_paired():
    a = head_sisters.Measured("a", None, [Tokens([0, 1, 2, 3], [1, 2, 3, 4])],
                              torch.tensor([[1.0], [2.0], [4.0]]), None, 1, 1)  # fmt: skip
    s_b, r_b = torch.tensor([[1.0], [3.0]]), torch.tensor([[2.0], [1.0]])
    b = head_sisters.Measured("b", None, [Tokens([0, 1, 2], [1, 3, 4])], s_b, r_b, 1, 1)
    ident = HeadIdentifier(model_name="a", layer=0, head_idx=0)
    (row,) = head_sisters.pair_rows(
        {"a/L0/H0": (ident, None)}, a, b, 1, {"corpus": "c", "corpus_sha256": "s"}
    )
    assert (row.tokens, row.coverage) == (2, 0.6667)


def test_a_head_record_of_another_model_doesnt_set_the_revision(record):
    from openinterpretability.core.schemas import ExperimentProvenance

    def pinned_to(rec, revision):
        prov = ExperimentProvenance(dtype="float32", corpus="c.jsonl", n_snippets=1,
                                    tokens_scanned=64, selection="random", harness_version="t",
                                    snippet_tokens=64, model_revision=revision)  # fmt: skip
        return rec.model_copy(update={
            "submission": rec.submission.model_copy(update={"provenance": prov})})  # fmt: skip

    records = [pinned_to(_head(record, "tiny", 0, 0), "a"),
               pinned_to(_head(record, "other", 0, 0), "b"),
               pinned_to(_head(record, "other", 1, 0), "b")]  # fmt: skip
    assert head_sisters._revision_of(records, "tiny") == "a"


def test_a_model_is_measured_once_at_its_revision(runner, monkeypatch):
    seen = []
    monkeypatch.setattr(
        hs, "head_strengths", lambda r, docs, name: seen.append((r, len(docs), name)) or ("s", "r")
    )
    loads = []
    found = head_sisters.measure("tiny", "rev", lambda *a: loads.append(a) or runner,
                                 lambda *a: loads.append(a) or runner, TEXTS)  # fmt: skip
    assert loads == [("tiny", "rev"), ("tiny", "rev")] and seen == [(runner, 5, "tiny")]
    assert (found.strengths, found.rotated, found.layers, found.heads) == ("s", "r", 2, 2)
    assert [len(t.ids) for t in found.tokens] == [len(t) for t in TEXTS]


def test_the_reader_loads_the_tokenizer_and_config_at_the_revision(monkeypatch):
    import transformers

    calls = []
    for cls in ("AutoConfig", "AutoTokenizer"):
        monkeypatch.setattr(getattr(transformers, cls), "from_pretrained",
                            lambda name, revision, cls=cls: calls.append((cls, name, revision))
                            or cls)  # fmt: skip
    reader = cli_sisters._reader("m", "rev")
    assert (reader.tokenizer, reader.model.config) == ("AutoTokenizer", "AutoConfig")
    assert calls == [("AutoConfig", "m", "rev"), ("AutoTokenizer", "m", "rev")]


def test_only_a_models_verified_heads_are_searched(record):
    from openinterpretability.core.schemas import ExperimentProvenance

    provenance = ExperimentProvenance(dtype="float32", corpus="c.jsonl", n_snippets=1,
                                      tokens_scanned=64, selection="random",
                                      harness_version="t", snippet_tokens=64,
                                      model_revision="abc")  # fmt: skip
    pinned = _head(record, "tiny", 1, 1)
    pinned = pinned.model_copy(
        update={"submission": pinned.submission.model_copy(update={"provenance": provenance})}
    )
    records = [pinned, _head(record, "tiny", 0, 1, status="REJECTED"),
               _head(record, "tiny-twin", 1, 0), record]  # fmt: skip
    found = head_sisters.verified_heads(records, [], "tiny")
    assert list(found) == ["tiny/L1/H1"]
    assert found["tiny/L1/H1"][0].head_idx == 1
    assert found["tiny/L1/H1"][1] == Counter({"abc": 1})


@pytest.fixture
def registry(tmp_path, record, monkeypatch):
    """A registry of two configured models, each with one VERIFIED head, and a corpus."""
    (tmp_path / "pyproject.toml").write_text(
        '[tool.openinterpretability]\nmodels = ["tiny", "tiny-twin"]\n'
    )
    wiki = tmp_path / "wiki"
    (wiki / "experiments").mkdir(parents=True)
    records = [_head(record, "tiny", 1, 1), _head(record, "tiny-twin", 0, 0)]
    # A head's record needs a full head profile to be archived, so the load is replaced.
    monkeypatch.setattr(wiki_module, "load_archive", lambda d: records)
    rng = random.Random(0)
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(
        " ".join("".join(rng.choice("abcdefgh") for _ in range(rng.randint(2, 6)))
                 for _ in range(8))
        for _ in range(20)
    ))  # fmt: skip
    return wiki, corpus


def test_a_model_and_its_copy_are_each_others_sisters(registry, runner, monkeypatch, tmp_path):
    twin = NeuronHookRunner(copy.deepcopy(runner.model), FakeTokenizer())
    loads = []

    def load(name, device, dtype, revision=None):
        loads.append(name)
        return runner if name == "tiny" else twin

    monkeypatch.setattr(cli_sisters, "_load_runner", load)
    monkeypatch.setattr(cli_sisters, "_reader", lambda name, revision: runner)
    monkeypatch.setenv("OPENINTERPRETABILITY_ROTATION_CACHE", "0")
    wiki, corpus = registry
    out = tmp_path / "heads.jsonl"
    args = ["head-sisters", "--wiki-dir", str(wiki), "--corpus", str(corpus), "--out",
            str(out), "-k", "2", "--device", "cpu", "--model", "tiny"]  # fmt: skip
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert f"Matched 1 heads of tiny against tiny-twin → {out}" in result.output
    assert "Reading the corpus with tiny\n" in result.output
    (row,) = head_sisters.load_rows(out)
    assert (row.slug, row.other, row.layers, row.other_layers) == ("tiny/L1/H1", "tiny-twin", 2, 2)
    top = row.matches[0]
    assert (top.layer, top.head_idx, top.back_slug) == (1, 1, "tiny/L1/H1")
    assert top.pearson == pytest.approx(1.0) and row.rotated < top.pearson
    assert row.sister == top and len(row.matches) == 2 and row.coverage == 1.0
    assert row.tokens > 0 and loads == ["tiny", "tiny-twin"]
    again = CliRunner().invoke(cli, args)
    assert "Matched 0 heads of tiny against tiny-twin" in again.output  # it resumes
    assert head_sisters.load_rows(out) == [row]


def test_with_no_verified_head_no_file_is_written(registry, monkeypatch, tmp_path):
    monkeypatch.setattr(wiki_module, "load_archive", lambda d: [])
    wiki, corpus = registry
    out = tmp_path / "heads.jsonl"
    args = ["head-sisters", "--wiki-dir", str(wiki), "--corpus", str(corpus), "--out",
            str(out), "--model", "tiny"]  # fmt: skip
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert "Matched 0 heads of tiny against tiny-twin" in result.output and not out.exists()
