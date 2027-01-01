"""Sister superpositions across models (#4439): directions, rows and the mutual test."""

import copy
import random

import pytest
import torch
from click.testing import CliRunner

from openinterpretability import superposition_sisters as ss
from openinterpretability.builder import wiki as wiki_module
from openinterpretability.cli import cli
from openinterpretability.core.identifiers import SuperpositionIdentifier
from openinterpretability.core.profiles import (
    SuperpositionMember,
    SuperpositionProfile,
    superposition_id,
)
from openinterpretability.core.schemas import NeuronIdentifier
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.readouts.sisters import _source_rows, find_sisters
from tests.conftest import FakeTokenizer
from tests.test_wiring import qwen_runner  # noqa: F401  (fixture)

MEMBERS = [
    SuperpositionMember(neuron_idx=5, weight=2.0),
    SuperpositionMember(neuron_idx=7, weight=-1.0),
]
PROFILE = SuperpositionProfile(members=MEMBERS, method="circuit", source="test")


@pytest.fixture
def texts():
    rng = random.Random(0)
    return [
        "".join(rng.choice("abcdefghijklmno") for _ in range(rng.randint(20, 40)))
        for _ in range(30)
    ]


def _record(record, model, layer, status="VERIFIED"):
    ident = SuperpositionIdentifier(
        model_name=model, layer=layer, superposition_id=superposition_id(MEMBERS)
    )
    return record.model_copy(update={
        "submission": record.submission.model_copy(
            update={"identifier": ident, "superposition_profile": PROFILE}
        ),
        "verdict": record.verdict.model_copy(update={"status": status}),
    })  # fmt: skip


def test_a_direction_is_the_unit_vector_of_the_members():
    w = ss.direction(PROFILE, 9)
    assert w.norm().item() == pytest.approx(1.0)
    assert w[5] > 0 > w[7] and w[5] == pytest.approx(-2 * w[7])
    assert w[[0, 1, 2, 3, 4, 6, 8]].abs().sum() == 0


def test_a_superpositions_strength_is_the_positive_part_of_its_direction():
    acts = torch.tensor([[0.0, 1.0, 3.0], [0.0, 5.0, 1.0]])
    w = torch.tensor([0.0, 0.6, -0.8])
    got = _source_rows({4: acts}, [(4, 0, "positive")], [w])
    assert got.shape == (2, 1)
    assert got[:, 0].tolist() == pytest.approx([0.0, 3.0 - 0.8])  # negative part is cut


def test_the_search_finds_a_superposition_in_a_twin_model(qwen_runner, texts):  # noqa: F811
    twin = NeuronHookRunner(copy.deepcopy(qwen_runner.model), FakeTokenizer())
    w = ss.direction(PROFILE, qwen_runner.mlp_width(1))
    unit = (1, 0, "positive")
    found, tokens = find_sisters(
        qwen_runner, twin, [unit], texts, other_name="twin", k=3, directions=[w]
    )
    assert tokens > 0
    top = found[unit].matches[0]
    # An identical model has a pole whose series tracks the direction well, at layer 1.
    assert top.layer == 1 and top.pearson > 0.5
    assert found[unit].matches[0].pearson >= found[unit].matches[-1].pearson


def _row(pearson, back_pearson, rotated):
    return ss.SuperpositionSisterRow.model_validate({
        "slug": "m/L1/S" + superposition_id(MEMBERS), "other": "s", "model_revision": None,
        "other_revision": None, "corpus": "c", "corpus_sha256": "0", "tokens": 10,
        "coverage": 1.0, "rotated": rotated,
        "matches": [{"layer": 2, "neuron_idx": 9, "pole": "positive", "pearson": pearson,
                     "back_slug": "m/L1/N5-positive", "back_pearson": back_pearson}],
    })  # fmt: skip


def test_a_sister_needs_no_better_pole_back_and_beats_the_rotated_basis():
    assert _row(0.8, 0.7, 0.3).sister is not None
    assert _row(0.8, 0.8, 0.3).sister is not None  # a tie keeps the superposition
    assert _row(0.8, 0.9, 0.3).sister is None  # a pole of its own model tracks it better
    assert _row(0.8, 0.7, 0.9).sister is None  # a random basis does as well
    empty = _row(0.8, 0.7, 0.3).model_copy(update={"matches": []})
    assert not empty.mutual


def _pinned_to(rec, revision):
    from openinterpretability.core.schemas import ExperimentProvenance

    prov = ExperimentProvenance(
        dtype="float32", corpus="c.jsonl", n_snippets=1, tokens_scanned=64, selection="random",
        harness_version="t", snippet_tokens=64, model_revision=revision,
    )  # fmt: skip
    sub = rec.submission.model_copy(update={"provenance": prov})
    return rec.model_copy(update={"submission": sub})


def test_rows_cover_each_studied_superposition_once(
    tmp_path,
    qwen_runner,  # noqa: F811
    texts,
    record,
    monkeypatch,
):
    twin = NeuronHookRunner(copy.deepcopy(qwen_runner.model), FakeTokenizer())
    seen_directions = []
    real_find_sisters = find_sisters

    def spy_find_sisters(*args, **kwargs):
        seen_directions.append(kwargs.get("directions"))
        return real_find_sisters(*args, **kwargs)

    monkeypatch.setattr(
        "openinterpretability.harness.readouts.sisters.find_sisters", spy_find_sisters
    )
    records = [
        _pinned_to(_record(record, "tiny", 1), "rev-a"),
        _pinned_to(_record(record, "tiny", 1), "rev-a"),
        _pinned_to(_record(record, "tiny", 1), "rev-b"),  # the revision that most records pin wins
        _record(record, "tiny", 2, status="REJECTED"),
        record.model_copy(
            update={
                "submission": record.submission.model_copy(
                    update={
                        "identifier": NeuronIdentifier(
                            model_name="tiny", layer=1, neuron_idx=5, pole="positive"
                        )
                    }
                )
            }
        ),  # a neuron of the same model is no superposition
    ]
    out = tmp_path / "s.jsonl"
    said, loads = [], []
    kw = {"corpus": "c", "corpus_sha256": "0" * 64, "errata": [], "echo": said.append}

    def load(name, revision):
        loads.append((name, revision))
        return qwen_runner if name == "tiny" else twin

    pair = ("tiny", "tiny-twin")
    assert ss.superposition_sisters(records, load, out, texts, [pair], k=2, **kw) == {pair: 2}
    assert seen_directions[0] is not None and len(seen_directions[0]) == 2
    assert loads == [("tiny", "rev-a"), ("tiny-twin", None)]
    assert "2 superpositions of tiny against tiny-twin" in said
    assert any(m.startswith("forward: ") for m in said)
    assert any(m.startswith("backward: ") for m in said)
    rows = ss.load_rows(out)
    assert {r.slug for r in rows} == {f"tiny/L{n}/S{superposition_id(MEMBERS)}" for n in (1, 2)}
    assert all(r.coverage == 1.0 and r.other == "tiny-twin" for r in rows)
    assert all(r.layers == r.other_layers == qwen_runner.n_layers for r in rows)
    assert all(r.matches[0].back_slug.startswith("tiny/L") for r in rows)
    assert ss.superposition_sisters(records, load, out, texts, [pair], **kw) == {pair: 0}
    fresh = tmp_path / "default-k.jsonl"  # five matches are kept unless -k says otherwise
    assert ss.superposition_sisters(records, load, fresh, texts, [pair], **kw) == {pair: 2}
    assert {len(r.matches) for r in ss.load_rows(fresh)} == {5}
    other = ("other", "tiny")  # a model with no superposition reads nothing
    assert ss.superposition_sisters(records, load, out, texts, [other], **kw) == {other: 0}


def test_coverage_is_the_paired_share_of_the_readable_positions(
    tmp_path,
    qwen_runner,  # noqa: F811
    texts,
    record,
    monkeypatch,
):
    twin = NeuronHookRunner(copy.deepcopy(qwen_runner.model), FakeTokenizer())
    records = [_record(record, "tiny", 1)]
    kw = {"corpus": "c", "corpus_sha256": "0" * 64, "errata": [], "echo": lambda _: None}
    tokens = sum(len(t) - 1 for t in texts)
    pair = ("tiny", "tiny-twin")

    def run(name, readable):
        monkeypatch.setattr(ss, "_readable", lambda runner, ts: readable)
        out = tmp_path / name
        load = lambda n, r: qwen_runner if n == "tiny" else twin  # noqa: E731
        ss.superposition_sisters(records, load, out, texts, [pair], k=1, **kw)
        return ss.load_rows(out)[0]

    assert run("a.jsonl", 3 * tokens).coverage == round(1 / 3, 4)
    assert run("b.jsonl", 0).coverage == tokens  # a model that reads nothing divides by 1


def test_readable_positions_leave_out_each_texts_first_token(qwen_runner):  # noqa: F811
    assert ss._readable(qwen_runner, ["abc", "a", "de"]) == 3


def test_a_direction_on_one_neuron_is_that_neurons_pole(qwen_runner, texts):  # noqa: F811
    twin = NeuronHookRunner(copy.deepcopy(qwen_runner.model), FakeTokenizer())
    e3 = torch.zeros(qwen_runner.mlp_width(1))
    e3[3] = 1.0
    # Unit index 0 of the directions is neuron 3's own direction, not neuron 0.
    unit, k = (1, 0, "positive"), {"other_name": "t", "k": 2}
    d = find_sisters(qwen_runner, twin, [unit], texts, directions=[e3], **k)[0][unit]
    own = (1, 3, "positive")
    pole = find_sisters(qwen_runner, twin, [own], texts, **k)[0][own]
    assert d.matches == pole.matches
    assert d.rotated == pole.rotated
    assert d.back == pole.back


def test_the_command_writes_sorted_rows(tmp_path, qwen_runner, texts, record, monkeypatch):  # noqa: F811
    twin = NeuronHookRunner(copy.deepcopy(qwen_runner.model), FakeTokenizer())
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (tmp_path / "corpus.jsonl").write_text("".join(f'{{"text": "{t}"}}\n' for t in texts))
    monkeypatch.setattr(wiki_module, "load_archive", lambda _: [_record(record, "tiny", 1)])
    monkeypatch.setattr(
        "openinterpretability.cli_sisters._load",
        lambda name, revision, device: qwen_runner if name == "tiny" else twin,
    )
    monkeypatch.setattr("openinterpretability.core.errata.load_errata", lambda _: [])
    out = tmp_path / "rows.jsonl"
    result = CliRunner().invoke(cli, [
        "superposition-sisters", "--wiki-dir", str(wiki), "--model", "tiny", "--other",
        "tiny-twin", "--corpus", str(tmp_path / "corpus.jsonl"), "--out", str(out),
        "--device", "cpu", "-k", "2",
    ])  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "Matched 1 superpositions of tiny against tiny-twin" in result.output
    assert len(ss.load_rows(out)) == 1


def test_the_command_with_no_superposition_writes_no_file(tmp_path, record, monkeypatch):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (tmp_path / "corpus.jsonl").write_text('{"text": "abc"}\n')
    monkeypatch.setattr(wiki_module, "load_archive", lambda _: [])
    monkeypatch.setattr("openinterpretability.core.errata.load_errata", lambda _: [])
    out = tmp_path / "rows.jsonl"
    result = CliRunner().invoke(cli, [
        "superposition-sisters", "--wiki-dir", str(wiki), "--model", "tiny", "--other",
        "tiny-twin", "--corpus", str(tmp_path / "corpus.jsonl"), "--out", str(out),
    ])  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "Matched 0 superpositions of tiny against tiny-twin" in result.output
    assert not out.exists()
