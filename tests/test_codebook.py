"""The explanation codebook and its tools (#3573)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


codebook = _script("codebook")
codebook_sample = _script("codebook_sample")


def test_every_fine_code_is_unique_and_every_example_names_a_record():
    repo = ROOT.parent if ROOT.name == "mutants" else ROOT
    book = codebook.load()
    names = [fine["name"] for code in book["code"] for fine in code["fine"]]
    assert len(names) == len(set(names))
    for code in book["code"]:
        for fine in code["fine"]:
            refs = fine["examples"] + [c.split(":", 1)[0] for c in fine["counterexamples"]]
            for ref in refs:
                assert (repo / "wiki" / "experiments" / ref).is_file(), ref


def test_every_counterexample_names_another_code():
    names = set(codebook.fine_to_coarse(codebook.load())) | {
        c["name"] for c in codebook.load()["code"]
    }
    for code in codebook.load()["code"]:
        for fine in code["fine"]:
            for counter in fine["counterexamples"]:
                named = counter.rsplit("(", 1)[1].rstrip(")")
                assert named in names and named != fine["name"], counter


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_prompt_check_and_alpha_commands(tmp_path):
    sample = _write(tmp_path / "s.jsonl", [{"id": "r1", "text": "a"}, {"id": "r2", "text": "b"}])
    runner = CliRunner()
    out = runner.invoke(codebook.cli, ["prompt", str(sample), "--answer", "x.jsonl",
                                       "--out", str(tmp_path / "p" / "prompt.md")])  # fmt: skip
    assert out.exit_code == 0, out.output
    assert '{"id": "r1", "text": "a"}' in (tmp_path / "p" / "prompt.md").read_text()
    a = _write(
        tmp_path / "a.jsonl",
        [
            {"id": "r1", "coarse": "token", "fine": "token.word"},
            {"id": "r2", "coarse": "token", "fine": "token.set"},
        ],
    )
    b = _write(
        tmp_path / "b.jsonl",
        [
            {"id": "r1", "coarse": "token", "fine": "token.word"},
            {"id": "r2", "coarse": "syntax", "fine": "syntax.wordclass"},
        ],
    )
    assert runner.invoke(codebook.cli, ["check", str(sample), str(a)]).exit_code == 0
    bad = _write(tmp_path / "bad.jsonl", [{"id": "r1", "coarse": "token", "fine": "subword.onset"}])
    failed = runner.invoke(codebook.cli, ["check", str(sample), str(bad)])
    assert failed.exit_code == 1
    assert (
        "r1: subword.onset is not under token" in failed.output and "r2: not coded" in failed.output
    )
    result = runner.invoke(
        codebook.cli, ["alpha", str(a), str(b), "--out", str(tmp_path / "r.json")]
    )
    assert result.exit_code == 0, result.output
    found = json.loads((tmp_path / "r.json").read_text())
    assert found["coders"] == ["a", "b"] and found["codebook"] == codebook.load()["version"]
    assert found["coarse"]["agree"] == 0.5 and found["fine"]["agree"] == 0.5
    assert found["confusion"] == {"token": {"syntax": 1, "token": 1}}
    one = runner.invoke(codebook.cli, ["alpha", str(a), "--out", str(tmp_path / "r.json")])
    assert one.exit_code == 2 and "give two or more codings" in one.output


def test_sample_command_writes_disjoint_blind_samples(tmp_path, monkeypatch):
    pool = [
        {"id": f"r{i}", "text": f"t{i}", "model": "m", "band": "early", "verdict": v}
        for i, v in enumerate(["VERIFIED", "REJECTED"] * 5)
    ]
    monkeypatch.setattr(codebook_sample, "items", lambda records, errata: pool)
    monkeypatch.setattr("openinterpretability.builder.archive.wiki.load_archive", lambda wiki: [])
    monkeypatch.setattr("openinterpretability.core.errata.load_errata", lambda wiki: [])
    result = CliRunner().invoke(
        codebook_sample.main, ["--out", str(tmp_path), "--induction", "4", "--reliability", "3"]
    )
    assert result.exit_code == 0, result.output
    first = codebook.read_jsonl(tmp_path / "induction.jsonl")
    second = codebook.read_jsonl(tmp_path / "reliability.jsonl")
    assert len(first) == 4 and len(second) == 3
    assert not {x["id"] for x in first} & {x["id"] for x in second}
    assert set(first[0]) == {"id", "text"}  # the coders don't see the verdict
    assert "verdict" in codebook.read_jsonl(tmp_path / "induction.key.jsonl")[0]


@pytest.mark.parametrize("aside", [True, False])
def test_items_leaves_out_what_an_erratum_sets_aside(monkeypatch, aside):
    from types import SimpleNamespace as N

    ident = N(model_name="m", layer=3)
    record = N(
        submission=N(natural_language_explanation=" Fires. ", identifier=ident, model_num_layers=6),
        verdict=N(status="VERIFIED"),
    )
    monkeypatch.setattr("openinterpretability.core.errata.corrected", lambda r, e: (r, aside))
    monkeypatch.setattr("openinterpretability.core.errata.record_ref", lambda r: "m/L3/x.json")
    found = codebook_sample.items([record], [])
    expected = [{"id": "m/L3/x.json", "text": "Fires.", "model": "m", "band": "middle",
                 "verdict": "VERIFIED"}]  # fmt: skip
    assert found == ([] if aside else expected)


def test_registry_and_dataset_commands_code_each_distinct_text_once(tmp_path, monkeypatch):
    pool = [{"id": f"r{i}", "text": f"t{i % 3}", "model": "m", "band": "early",
             "verdict": "VERIFIED"} for i in range(5)]  # fmt: skip
    monkeypatch.setattr(codebook_sample, "items", lambda records, errata: pool)
    monkeypatch.setattr("openinterpretability.builder.archive.wiki.load_archive", lambda wiki: [])
    monkeypatch.setattr("openinterpretability.core.errata.load_errata", lambda wiki: [])
    runner = CliRunner()
    out = runner.invoke(codebook.cli, ["registry", "--out", str(tmp_path), "--size", "2"])
    assert out.exit_code == 0, out.output
    assert "3 distinct texts in 2 batches" in out.output
    batches = [codebook.read_jsonl(tmp_path / f"batch-0{n}.jsonl") for n in (1, 2)]
    assert [x["id"] for b in batches for x in b] == ["r0", "r1", "r2"]
    first = [
        {"id": "r0", "coarse": "token", "fine": "token.set"},
        {"id": "r1", "coarse": "topic", "fine": "topic.domain"},
    ]
    _write(tmp_path / "coding-01.jsonl", first)
    data = tmp_path / "codes.jsonl"
    missing = runner.invoke(codebook.cli, ["dataset", str(tmp_path), "--coder", "m",
                                           "--out", str(data)])  # fmt: skip
    assert missing.exit_code == 1 and "1 texts not coded, such as r2" in missing.output
    _write(tmp_path / "coding-02.jsonl", [{"id": "r2", "coarse": "other", "fine": "other"}])
    done = runner.invoke(
        codebook.cli, ["dataset", str(tmp_path), "--coder", "m", "--out", str(data)]
    )
    assert done.exit_code == 0, done.output
    rows = codebook.read_jsonl(data)
    assert [(r["id"], r["fine"]) for r in rows] == [
        ("r0", "token.set"), ("r1", "topic.domain"), ("r2", "other"), ("r3", "token.set"),
        ("r4", "topic.domain"),
    ]  # fmt: skip
    assert {r["codebook"] for r in rows} == {codebook.load()["version"]}
