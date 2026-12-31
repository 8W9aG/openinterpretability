"""Sister heads across models (#4438): strengths, matches, the rotated reference and rows."""

from __future__ import annotations

import copy
import random
from collections import Counter

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.builder.archive import wiki as wiki_module
from openinterpretability.cli import cli
from openinterpretability.cli.archive import cli_sisters
from openinterpretability.core.identifiers import HeadIdentifier
from openinterpretability.crossmodel import head_sister_null, head_sisters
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
    assert row.null_shifts == head_sisters.NULL_SHIFTS == 100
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


# The null of the mutual test (#7745).


def test_paired_sizes_add_up_to_the_paired_rows():
    a = [Tokens([1], [1]), Tokens([1, 2, 3], [1, 2, 3]), Tokens([1, 2, 3], [1, 2, 4])]
    b = [Tokens([5, 6], [1, 2]), Tokens([5, 6, 7], [1, 2, 3]), Tokens([5, 6], [2, 4])]
    sizes = hs.paired_sizes(a, b)
    assert sizes == [0, 2, 1] and sum(sizes) == len(hs.paired_rows(a, b)[0])
    with pytest.raises(ValueError):  # the two lists must be the same texts
        hs.paired_sizes(a, b[:1])


def test_a_shift_turns_each_text_by_a_quarter_to_three_quarters():
    generator = torch.Generator().manual_seed(0)
    sizes = [0, 1, 2, 3, 8, 40]
    for _ in range(50):
        order = hs.shift_rows(sizes, generator)
        assert order.dtype == torch.long and sorted(order.tolist()) == list(range(sum(sizes)))
        start = 0
        for size in sizes:
            part = order[start : start + size] - start
            assert part.tolist() == sorted(part.tolist(), key=lambda r: (r - part[0]) % size)
            if size > 1:
                offset = int(part[0])
                assert max(1, size // 4) <= offset <= max(1, 3 * size // 4)
            start += size
    offsets = {int(hs.shift_rows([8], generator)[0]) for _ in range(200)}
    assert offsets == {2, 3, 4, 5, 6}  # every offset of the middle half, and no other
    assert hs.shift_rows([], generator).tolist() == []


def test_mutual_heads_needs_the_best_match_back():
    torch.manual_seed(0)
    s = torch.randn(30, 4)
    assert hs.mutual_heads(s, s).all()
    assert hs.mutual_heads(s, s[:, [2, 0, 3, 1]]).all()
    # b's one head tracks a's head 1 best, so a's head 0 is not mutual with it.
    b = s[:, [1]] + 0.1 * s[:, [0]]
    assert hs.mutual_heads(s[:, :2], b).tolist() == [False, True]


def _measured(name, strengths, sizes):
    tokens = [Tokens(list(range(n + 1)), list(range(1, n + 2))) for n in sizes]
    return head_sisters.Measured(name, None, tokens, strengths, None, 1, strengths.shape[1])


def test_the_null_of_a_copy_is_rarely_mutual_and_is_seeded():
    torch.manual_seed(0)
    sizes = [40] * 10
    s = torch.randn(sum(sizes), 6)
    a, b = _measured("a", s, sizes), _measured("b", s.clone(), sizes)
    hits = head_sister_null.null_hits(a, b, 20)
    assert len(hits) == 6 and all(h == sorted(h) and set(h) <= set(range(20)) for h in hits)
    assert sum(map(len, hits)) < 6 * 20  # noise has no mutual match that every shift keeps
    assert head_sister_null.null_hits(a, b, 20) == hits  # the same shifts on a rerun
    assert head_sister_null.null_hits(b, a, 20) != hits  # each pair has its own seed
    # A shift keeps each text's rows inside it. So a series that is constant in each text
    # is mutual in every shift, when it differs between texts.
    steps = torch.repeat_interleave(torch.randn(10, 2), 40, dim=0)
    both = _measured("a", steps, sizes), _measured("b", steps, sizes)
    assert head_sister_null.null_hits(*both, 5) == [list(range(5))] * 2


def test_a_row_is_mutual_when_its_best_match_points_back():
    assert _row().mutual and _row().null_shifts == 0 and _row().null_hits == []
    assert not _row(matches=[]).mutual
    assert head_sisters._column("m--x/L0/H1", 4) == 1


def _null_row(slug, other, hits, shifts=10, mutual=True):
    back = slug if mutual else "m/L9/H9"
    match = _row().matches[0].model_copy(update={"back_slug": back})
    return _row(slug=slug, other=other, matches=[match], null_shifts=shifts, null_hits=hits)


def test_pair_null_counts_the_mutual_heads_in_each_shift():
    rows = [
        _null_row("m/L0/H0", "o", [0, 1, 2]),
        _null_row("m/L0/H1", "o", [0, 1]),
        _null_row("m/L0/H2", "o", [0, 9, 10, 12], mutual=False),  # 10 and 12: past the shifts
        _row(slug="m/L0/H3"),  # no null: left out
        _null_row("m/L0/H0", "p", [5], shifts=12),
        _null_row("n/L0/H0", "o", [1], shifts=4, mutual=False),
    ]
    rows[2] = rows[2].model_copy(update={"null_shifts": 13})
    found = head_sister_null.pair_null(rows)
    assert [(p.source, p.other) for p in found] == [("m", "o"), ("m", "p"), ("n", "o")]
    m_o, m_p, n_o = found
    # Shift counts: 0 → 3, 1 → 2, 2 → 1, 9 → 1, others 0. Two heads are mutual.
    assert (m_o.heads, m_o.mutual, m_o.sisters, m_o.expected) == (3, 2, 2, 0.7)
    assert m_o.p == round(3 / 11, 4)  # shifts 0 and 1, and the observation
    assert (m_p.mutual, m_p.expected, m_p.p) == (1, 0.08, round(2 / 13, 4))
    assert (n_o.mutual, n_o.sisters, n_o.p) == (0, 0, 1.0)  # every shift has at least 0


def test_a_rerun_fills_the_null_of_an_old_row(registry, runner, monkeypatch, tmp_path):
    twin = NeuronHookRunner(copy.deepcopy(runner.model), FakeTokenizer())
    monkeypatch.setattr(cli_sisters, "_load_runner",
                        lambda name, *a, **k: runner if name == "tiny" else twin)  # fmt: skip
    monkeypatch.setattr(cli_sisters, "_reader", lambda name, revision: runner)
    monkeypatch.setenv("OPENINTERPRETABILITY_ROTATION_CACHE", "0")
    wiki, corpus = registry
    out = tmp_path / "heads.jsonl"
    from openinterpretability.scans.evidence import read_corpus

    sha = read_corpus(corpus)[2]
    old = _row(slug="tiny/L1/H1", other="tiny-twin", rotated=0.1, corpus_sha256=sha)
    elsewhere = _row(slug="tiny/L0/H0", other="tiny-twin", corpus_sha256="another")
    out.write_text(old.model_dump_json() + "\n" + elsewhere.model_dump_json() + "\n")
    args = ["head-sisters", "--wiki-dir", str(wiki), "--corpus", str(corpus), "--out",
            str(out), "--device", "cpu", "--model", "tiny", "--shifts", "7"]  # fmt: skip
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert "Filled the null of 1 rows of tiny against tiny-twin" in result.output
    assert "Matched 0 heads of tiny against tiny-twin" in result.output
    assert "1 rows of tiny against tiny-twin are of another corpus" in result.output
    row, kept = sorted(head_sisters.load_rows(out), key=lambda r: r.slug != "tiny/L1/H1")
    assert kept == elsewhere  # no null from another corpus
    assert row.matches == old.matches and row.rotated == 0.1  # only the null is new
    assert row.null_shifts == 7 and set(row.null_hits) <= set(range(7))
    assert "tiny → tiny-twin: 0 of 1 heads mutual, 0 sisters; null " in result.output
    again = CliRunner().invoke(cli, args)
    assert "Filled the null" not in again.output and "Reading" not in again.output
    assert sorted(head_sisters.load_rows(out), key=lambda r: r.slug) == [kept, row]
    assert [p.name for p in tmp_path.iterdir() if ".tmp" in p.name] == []


def test_a_rerun_fills_old_rows_by_slug_and_adds_new_ones(record, monkeypatch, tmp_path):
    # Model names have a "/", and rows name the model by slug ("org--a").
    records = [_head(record, "org/a", 0, 0), _head(record, "org/a", 0, 1)]
    one = [Tokens([0, 1], [1, 2])]
    reading = {name: head_sisters.Measured(name, None, one, None, None, 1, 2)
               for name in ("org/a", "org/b", "org/c")}  # fmt: skip
    monkeypatch.setattr(head_sisters, "measure", lambda name, *a: reading[name])
    monkeypatch.setattr(head_sisters, "null_hits", lambda a, b, shifts: [[3], [1, 2]])
    monkeypatch.setattr(head_sisters, "pair_rows", lambda heads, a, b, k, common: [
        _row(slug=slug, other=b.name, corpus_sha256="s") for slug in heads])  # fmt: skip
    out = tmp_path / "rows.jsonl"
    old = [_row(slug="org--a/L0/H0", other="org/c", corpus_sha256="s"),  # filled
           _row(slug="org--a/L0/H1", other="org/c", corpus_sha256="s", null_shifts=9),
           _row(slug="org--a/L0/H0", other="org/b", corpus_sha256="s")]  # fmt: skip
    out.write_text("".join(row.model_dump_json() + "\n" for row in old))
    echoes = []
    wrote = head_sisters.head_sisters(
        records, None, None, out, [], [("org/a", "org/c"), ("org/a", "org/b")], corpus="c",
        corpus_sha256="s", errata=[], shifts=5, echo=echoes.append,
    )  # fmt: skip
    assert wrote == {("org/a", "org/c"): 0, ("org/a", "org/b"): 1}
    rows = head_sisters.load_rows(out)
    assert [(r.slug, r.other, r.null_shifts, r.null_hits) for r in rows] == [
        ("org--a/L0/H0", "org/c", 5, [3]),
        ("org--a/L0/H1", "org/c", 9, []),  # it had a null: left as it was
        ("org--a/L0/H0", "org/b", 5, [3]),
        ("org--a/L0/H1", "org/b", 5, [1, 2]),  # the new head's row, with its null
    ]
    assert "Filled the null of 1 rows of org/a against org/c" in echoes
    assert "1 VERIFIED heads of org/a against org/b" in echoes
    # With nothing left in the first pair, the second pair is still done.
    out.write_text("".join(row.model_dump_json() + "\n" for row in [*rows[:2], old[2]]))
    head_sisters.head_sisters(
        records, None, None, out, [], [("org/a", "org/c"), ("org/a", "org/b")], corpus="c",
        corpus_sha256="s", errata=[], shifts=5, echo=echoes.append,
    )  # fmt: skip
    assert len(head_sisters.load_rows(out)) == 4


def test_the_null_seed_takes_both_names():
    torch.manual_seed(0)
    sizes = [40] * 10
    s = torch.randn(sum(sizes), 6)
    a, b = _measured("a", s, sizes), _measured("b", s.clone(), sizes)
    renamed = _measured("c", s.clone(), sizes)
    assert head_sister_null.null_hits(a, b, 20) != head_sister_null.null_hits(a, renamed, 20)
