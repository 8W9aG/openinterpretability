"""``reproduce`` measures an explanation record again from its stored inputs (#4793)."""

import json

import pytest
from click.testing import CliRunner

from openinterpretability import explain as ex
from openinterpretability.checking.explanation_registry import NO_PIN
from openinterpretability.core.records.explanation_records import Narration, load_all
from openinterpretability.reproduction.half_precision import reproduction_dtype
from openinterpretability.reproduction.reproduce import Tolerance
from openinterpretability.reproduction.reproduce_explanation import (
    means_corpus,
    not_reproducible,
    reproduce_explanation,
    unquoted_numbers,
)

TEXTS = ["a b c d e f g h", "h g f e d c b a", "a c e g b d f h"] * 20
PROMPT = "a b c d"


@pytest.fixture
def recorded(toy_runner, tmp_path, monkeypatch):
    """``explain --record`` on the toy model, with its top unit VERIFIED: (path, record)."""
    from openinterpretability.cli import cli

    monkeypatch.setenv(ex.MEANS_ENV, str(tmp_path / "means"))
    monkeypatch.setattr(ex, "WINDOW", 4)
    monkeypatch.setattr(
        "openinterpretability.cli.runs.cli_explain._load_runner", lambda *a, **k: toy_runner
    )
    means = ex.unit_means(toy_runner, "toy", TEXTS, 200)
    top = ex.explain(toy_runner, "toy", PROMPT, means, {}, top=1).poles[0]
    labels = {ex._slug("toy", top.key): ("VERIFIED", "fires on a", 1.0)}
    monkeypatch.setattr(ex, "registry_labels", lambda *a, **k: labels)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS))
    wiki = tmp_path / "wiki"
    args = ["explain", PROMPT, "--model", "toy", "--corpus", str(corpus), "--mean-tokens", "200",
            "--wiki-dir", str(wiki), "--top", "5", "--edges", "2", "--record",
            "--no-land"]  # fmt: skip
    out = CliRunner().invoke(cli, args)
    assert out.exit_code == 0, out.output
    (((path, record),),) = load_all(wiki).values()
    return path, record, corpus


def _scaled(unit):
    return unit.model_copy(update={"attribution": unit.attribution * 1.5})


def _again(record, toy_runner):
    return reproduce_explanation(record, toy_runner, TEXTS, Tolerance(), groups=[])


def test_the_record_keeps_its_inputs(recorded):
    _, record, _ = recorded
    inputs = record.inputs
    assert inputs.explained and inputs.means_tokens == 200 and inputs.means_window == 4
    assert inputs.environment.dtype and (inputs.top, inputs.edges) == (5, 2)
    assert inputs.attribution_dtype == "float64"
    assert record.explained_share > 0 and not_reproducible(record) is None


def test_reproduce_honours_attribution_dtype_and_defaults_legacy_records_to_float32(
    recorded, toy_runner, monkeypatch
):
    path, record, _ = recorded
    seen = []
    seen_means_models = []
    orig_explain = ex.explain
    orig_means = ex.unit_means

    def spy_means(runner, model, *args, **kwargs):
        seen_means_models.append(model)
        return orig_means(runner, model, *args, **kwargs)

    def spy_explain(*args, **kwargs):
        seen.append(
            (
                kwargs.get("token"),
                kwargs.get("position"),
                kwargs.get("top"),
                kwargs.get("edges"),
                kwargs.get("attribution_dtype"),
            )
        )
        return orig_explain(*args, **kwargs)

    monkeypatch.setattr(ex, "unit_means", spy_means)
    monkeypatch.setattr(ex, "explain", spy_explain)
    report = reproduce_explanation(record, toy_runner, TEXTS, Tolerance(), path=path, groups=[])
    assert report.ok, report.mismatches
    assert report.path == path and report.record == record
    assert seen_means_models == [record.model_name]
    base = (record.inputs.token_id, record.position, record.inputs.top, record.inputs.edges)
    assert seen == [(*base, "float64")]

    # Older records have no attribution_dtype and must reproduce in float32, not float64.
    seen.clear()
    legacy = record.model_copy(
        update={"inputs": record.inputs.model_copy(update={"attribution_dtype": None})}
    )
    _again(legacy, toy_runner)
    assert seen == [(*base, "float32")]

    # A 16-bit record without attribution_dtype reproduces in float32 through reproduction_dtype.
    seen.clear()
    bf16_env = record.inputs.environment.model_copy(update={"dtype": "bfloat16"})
    bf16_legacy = record.model_copy(
        update={
            "inputs": record.inputs.model_copy(
                update={"environment": bf16_env, "attribution_dtype": None}
            )
        }
    )
    _again(bf16_legacy, toy_runner)
    assert seen == [(*base, "float32")]


def test_inputs_of_uses_configured_random_draws(toy_runner, monkeypatch):
    from types import SimpleNamespace

    from openinterpretability.core.corpora import CorpusSource
    from openinterpretability.reproduction.reproduce_explanation import inputs_of

    monkeypatch.setattr("openinterpretability.explain.explain_coverage.SEED", 9)
    monkeypatch.setattr("openinterpretability.explain.explain_coverage.DRAWS", 7)
    source = CorpusSource(
        dataset="org/a",
        revision="r1",
        files="*.parquet",
        documents=2,
        seed=7,
        max_chars=9,
        sha256="5" * 64,
    )
    ask = SimpleNamespace(top=5, edges=2)
    result = SimpleNamespace(token_id=1, order=[], attribution_dtype="float64")
    planned = SimpleNamespace(blocked_units=[{"target": "L0/N1+"}])
    inputs = inputs_of(toy_runner, ask, result, planned, ("0" * 64, source), 200)
    assert (inputs.random_seed, inputs.random_draws) == (9, 7)
    assert inputs.attribution_dtype == "float64"
    assert inputs.means_corpus_source == source and inputs.blocked == ["L0/N1+"]


def test_a_recorded_explanation_reproduces(recorded, toy_runner):
    report = _again(recorded[1], toy_runner)
    assert report.ok, report.mismatches
    assert report.compared > 20


@pytest.mark.parametrize("edit", [
    lambda r: {"explained_share": r.explained_share + 0.2},
    lambda r: {"prompt_coverage": (r.prompt_coverage or 0.0) - 0.3},
    lambda r: {"units": [_scaled(r.units[0]), *r.units[1:]]},
    lambda r: {"figures": r.figures.model_copy(update={"logit": r.figures.logit + 1.0})},
    lambda r: {"answer": " zz"},
    lambda r: {"inputs": r.inputs.model_copy(update={"explained": []})},
])  # fmt: skip
def test_an_edited_record_fails(recorded, toy_runner, edit):
    record = recorded[1]
    report = _again(record.model_copy(update=edit(record)), toy_runner)
    assert not report.ok and all(not m.startswith("None:") for m in report.mismatches)


def test_an_old_record_is_reported_and_a_new_one_must_have_inputs(recorded, toy_runner,
                                                                  monkeypatch):  # fmt: skip
    from openinterpretability.cli import cli

    path, record, corpus = recorded
    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *a, **k: toy_runner)
    out = CliRunner().invoke(cli, ["reproduce", str(path), "--corpus", str(corpus)])
    assert out.exit_code == 0, out.output
    assert "REPRODUCED" in out.output and "1/1 record(s) reproduced" in out.output
    path.write_text(record.model_copy(update={"inputs": None}).model_dump_json())
    old = CliRunner().invoke(cli, ["reproduce", str(path)])
    assert old.exit_code == 0 and "NOT REPRODUCIBLE" in old.output and "#4793" in old.output


def test_an_edited_record_fails_the_command(recorded, toy_runner, monkeypatch):
    from openinterpretability.cli import cli

    path, record, corpus = recorded
    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *a, **k: toy_runner)
    path.write_text(record.model_copy(update={"blocked_share": 0.5}).model_dump_json())
    out = CliRunner().invoke(cli, ["reproduce", str(path), "--corpus", str(corpus)])
    assert out.exit_code == 1 and "blocked share" in out.output


def test_a_corpus_with_no_source_must_be_given(recorded):
    record = recorded[1]
    with pytest.raises(ValueError, match=r"^its means corpus \(SHA-256 .*no source$"):
        means_corpus(record, {})
    assert means_corpus(record, {record.inputs.means_corpus_sha256: TEXTS}) == TEXTS


def test_the_narration_may_quote_only_the_records_numbers(recorded):
    record = recorded[1]
    share = f"{record.explained_share:.1%}"
    told = Narration(paragraph=f"Verified units hold {share}; the rest is 12.345 logits.",
                     narrator_model="external/x")  # fmt: skip
    assert unquoted_numbers(record.model_copy(update={"narration": told})) == ["12.345"]


def test_means_read_another_way_are_not_reproducible(recorded):
    record = recorded[1]
    old = record.model_copy(
        update={"inputs": record.inputs.model_copy(update={"means_window": 99})}
    )
    why = not_reproducible(old)
    assert why.startswith("its means were read in windows of 99 tokens") and "reads 4" in why


def test_the_built_in_corpus_is_used_when_its_hash_matches(recorded):
    from openinterpretability.scans.evidence import read_corpus

    record = recorded[1]
    texts, _, sha, _ = read_corpus(None)
    builtin = record.model_copy(
        update={"inputs": record.inputs.model_copy(update={"means_corpus_sha256": sha})}
    )
    assert means_corpus(builtin, {}) == texts


def _sourced(record):
    from openinterpretability.core.corpora import CorpusSource

    source = CorpusSource(dataset="org/a", revision="r1", files="*.parquet", documents=2,
                          seed=7, max_chars=9, sha256="5" * 64)  # fmt: skip
    inputs = record.inputs.model_copy(update={"means_corpus_source": source})
    return record.model_copy(update={"inputs": inputs})


def test_a_corpus_with_a_source_is_built_again_once_into_the_cache(recorded, monkeypatch,
                                                                   tmp_path):  # fmt: skip
    built = []

    def rebuild(source, out):
        built.append(out)
        out.write_text("".join(json.dumps({"text": t}) + "\n" for t in ["one", "two"]))
        return source

    monkeypatch.setenv("OPENINTERPRETABILITY_REBUILT_CORPORA", str(tmp_path / "rebuilt"))
    monkeypatch.setattr("openinterpretability.corpora.corpus_rebuild.rebuild", rebuild)
    record = _sourced(recorded[1])
    assert means_corpus(record, {}) == ["one", "two"]
    assert means_corpus(record, {}) == ["one", "two"]
    assert built == [tmp_path / "rebuilt" / f"{'5' * 64}.jsonl"]  # built once, then read


def test_a_corpus_cannot_be_built_again_with_the_cache_off(recorded, monkeypatch):
    monkeypatch.setenv("OPENINTERPRETABILITY_REBUILT_CORPORA", "off")
    with pytest.raises(ValueError, match="corpus cache is off"):
        means_corpus(_sourced(recorded[1]), {})


def test_a_record_without_figures_reproduces_without_them(recorded, toy_runner):
    record = recorded[1].model_copy(update={"figures": None})
    full = _again(recorded[1], toy_runner)
    report = _again(record, toy_runner)
    assert report.ok, report.mismatches
    assert report.compared < full.compared


def test_a_narration_quoting_other_numbers_is_a_warning(recorded, toy_runner):
    told = Narration(paragraph="It holds 12.345 and 67.890 logits.", narrator_model="external/x")
    report = _again(recorded[1].model_copy(update={"narration": told}), toy_runner)
    assert report.ok, report.mismatches
    assert report.warnings == [
        "the narration quotes numbers that the record doesn't hold: 12.345, 67.890"
    ]


def test_a_narration_that_quotes_no_number_has_no_warning(recorded, toy_runner):
    told = Narration(paragraph="It copies the subject.", narrator_model="external/x")
    report = _again(recorded[1].model_copy(update={"narration": told}), toy_runner)
    assert report.ok, report.mismatches
    assert report.warnings == []


def test_a_unit_that_is_no_longer_attributed_fails(recorded, toy_runner):
    record = recorded[1]
    gone = record.units[0].model_copy(update={"unit": "L0/N999+"})
    report = _again(record.model_copy(update={"units": [gone, *record.units[1:]]}), toy_runner)
    assert "L0/N999+: recorded 'attributed', reproduced 'no attribution'" in report.mismatches


def test_a_circuit_is_compared_and_a_lost_definition_is_a_warning(recorded, toy_runner):
    from openinterpretability.core.records.explanation_records import ExplainedUnit
    from openinterpretability.explain.explain_groups import GroupDef

    record = recorded[1]
    circuit = GroupDef("circuit", "C4", "C4", ((1, 2, 1.0),))
    inputs = record.inputs
    means = ex.unit_means(toy_runner, "toy", TEXTS, inputs.means_tokens)
    result = ex.explain(toy_runner, "toy", record.prompt, means, {}, token=inputs.token_id,
                        position=record.position, top=inputs.top, edges=inputs.edges,
                        groups=[circuit])  # fmt: skip
    (found,) = result.groups

    def group(name, attribution):
        return ExplainedUnit(unit=name, kind="circuit", share=0.0, attribution=attribution,
                             status="unstudied")  # fmt: skip

    honest = record.model_copy(update={"units": [*record.units, group("C4", found.attribution),
                                                 group("C9", 1.0)]})  # fmt: skip
    report = reproduce_explanation(honest, toy_runner, TEXTS, Tolerance(), groups=[circuit])
    assert report.ok, report.mismatches
    assert report.warnings == ["C9: its definition is no longer in the repository"]
    edited = honest.model_copy(update={"units": [*record.units, group("C4", 99.0)]})
    report = reproduce_explanation(edited, toy_runner, TEXTS, Tolerance(), groups=[circuit])
    assert any(m.startswith("C4 attribution: recorded 99.0") for m in report.mismatches)


def test_a_record_without_its_coverage_detail_fails(recorded, toy_runner):
    report = _again(recorded[1].model_copy(update={"coverage_detail": None}), toy_runner)
    assert "coverage detail: recorded True, reproduced False" in report.mismatches


def test_a_reading_of_a_unit_the_figures_no_longer_hold_fails(recorded, toy_runner):
    record = recorded[1]
    reading = {**record.figures.reading, "L9/N9+": [1.0, 2.0]}
    figures = record.figures.model_copy(update={"reading": reading})
    report = _again(record.model_copy(update={"figures": figures}), toy_runner)
    assert report.mismatches == ["L9/N9+ reading: recorded 2, reproduced None"]


def test_a_single_random_draw_or_its_spread_that_differs_is_a_warning(recorded, toy_runner):
    record = recorded[1]
    draws = [*record.figures.random_draws]
    assert len(draws) > 1  # the toy record has draws to edit
    draws[1] += 0.3  # one draw moved on another CPU (#13764)
    figures = record.figures.model_copy(update={"random_draws": draws})
    spread = (record.coverage_detail.random_spread or 0.0) + 0.3
    detail = record.coverage_detail.model_copy(update={"random_spread": spread})
    edited = record.model_copy(update={"figures": figures, "coverage_detail": detail})
    report = _again(edited, toy_runner)
    assert report.ok, report.mismatches
    assert [w.split(":")[0] for w in report.warnings] == ["coverage random_spread",
                                                         "random draw 1"]  # fmt: skip
    assert report.warnings[1] == f"random draw 1: recorded {draws[1]}, " + \
        f"reproduced {record.figures.random_draws[1]}"  # fmt: skip


@pytest.mark.parametrize("edit", [
    lambda r: {"random_coverage": (r.random_coverage or 0.0) + 0.3},
    lambda r: {"figures": r.figures.model_copy(
        update={"random_draws": [*r.figures.random_draws, 0.5]})},
    lambda r: {"coverage_detail": r.coverage_detail.model_copy(
        update={"heads_only": (r.coverage_detail.heads_only or 0.0) + 0.3})},
])  # fmt: skip
def test_the_mean_random_coverage_and_the_number_of_draws_must_agree(recorded, toy_runner,
                                                                      edit):  # fmt: skip
    record = recorded[1]
    report = _again(record.model_copy(update=edit(record)), toy_runner)
    assert not report.ok and not report.warnings


def test_figures_without_an_ablation_table_skip_its_top_token(recorded, toy_runner):
    record = recorded[1]
    assert record.figures.ablation  # the toy record has one
    figures = record.figures.model_copy(update={"ablation": []})
    report = _again(record.model_copy(update={"figures": figures}), toy_runner)
    assert report.ok, report.mismatches
    assert report.compared < _again(record, toy_runner).compared


def _reproducer(toy_runner, monkeypatch, **options):
    from openinterpretability.cli.archive.cli_reproduce import _Reproducer

    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *a, **k: toy_runner)
    defaults = {"signers": "", "landed": {}, "tolerance": Tolerance(), "scan_corpora": {},
                "allowed_models": (), "device": "cpu"}  # fmt: skip
    return _Reproducer(**(defaults | options))


def test_an_invalid_explanation_record_fails(recorded, toy_runner, monkeypatch):
    from openinterpretability.reproduction.reproduce_explanation import check_path

    path = recorded[0]
    path.write_text("{}")
    assert check_path(_reproducer(toy_runner, monkeypatch), path) == (
        "FAILED", ["invalid explanation record"], [])  # fmt: skip


def test_a_new_explanation_record_must_be_reproducible(recorded, toy_runner, monkeypatch):
    from openinterpretability.reproduction.reproduce_explanation import check_path

    path, record, _ = recorded
    path.write_text(record.model_copy(update={"inputs": None}).model_dump_json())
    reproducer = _reproducer(toy_runner, monkeypatch, new={path.resolve()})
    status, (message,), _ = check_path(reproducer, path)
    assert status == "FAILED"
    assert message.startswith("a new explanation record must be reproducible: it was written")


def test_a_new_explanation_record_that_matches_the_registry_reproduces(recorded, toy_runner,
                                                                       monkeypatch):  # fmt: skip
    from openinterpretability.reproduction.reproduce_explanation import check_path

    path, record, _ = recorded
    corpora = {record.inputs.means_corpus_sha256: TEXTS}
    reproducer = _reproducer(toy_runner, monkeypatch, new={path.resolve()}, scan_corpora=corpora)
    status, mismatches, warnings = check_path(reproducer, path)
    assert (status, mismatches) == ("REPRODUCED", [])
    assert warnings[0] == NO_PIN  # the toy registry is not in a git repository (#13678)


def test_explain_record_pins_the_registry_commit(toy_runner, monkeypatch, request):
    import openinterpretability.checking.explanation_registry as er

    seen = []
    monkeypatch.setattr(er, "registry_commit", lambda root: seen.append(root) or "a" * 40)
    _, record, _ = request.getfixturevalue("recorded")
    assert record.inputs.registry_commit == "a" * 40
    assert [p.name for p in seen] == ["wiki"]


def test_an_explanation_of_a_model_ci_may_not_run_fails(recorded, toy_runner, monkeypatch):
    from openinterpretability.reproduction.reproduce_explanation import check_path

    reproducer = _reproducer(toy_runner, monkeypatch, allowed_models=("other/model",))
    status, (message,), _ = check_path(reproducer, recorded[0])
    assert status == "FAILED" and message == "model toy is not on the allow-list (other/model)"


def test_an_explanation_whose_means_corpus_cannot_be_had_fails(recorded, toy_runner,
                                                               monkeypatch):  # fmt: skip
    from openinterpretability.reproduction.reproduce_explanation import check_path

    status, (message,), _ = check_path(_reproducer(toy_runner, monkeypatch), recorded[0])
    assert status == "FAILED"
    assert message.startswith("its means corpus can't be had:") and "no source" in message


def test_check_path_loads_the_model_at_the_records_revision(recorded, toy_runner, monkeypatch):
    from openinterpretability.reproduction.reproduce_explanation import check_path

    path, record, _ = recorded
    env = record.inputs.environment.model_copy(update={"model_revision": "abc123"})
    pinned = record.inputs.model_copy(update={"environment": env})
    path.write_text(record.model_copy(update={"inputs": pinned}).model_dump_json())
    corpora = {record.inputs.means_corpus_sha256: TEXTS}
    reproducer = _reproducer(toy_runner, monkeypatch, scan_corpora=corpora)
    loads, refusals = [], []
    monkeypatch.setattr(reproducer, "load", lambda *a: loads.append(a) or toy_runner)
    monkeypatch.setattr(reproducer, "model_refusal", lambda *a: refusals.append(a))
    status, _, _ = check_path(reproducer, path)
    assert status == "REPRODUCED" and refusals == [("toy", "abc123")]
    assert loads[0][:3] == ("toy", "abc123", reproduction_dtype(env.dtype))


def test_check_path_fails_a_record_whose_numbers_differ(recorded, toy_runner, monkeypatch):
    from openinterpretability.reproduction.reproduce_explanation import check_path

    path, record, _ = recorded
    path.write_text(record.model_copy(update={"units": [_scaled(u) for u in record.units]})
                    .model_dump_json())  # fmt: skip
    corpora = {record.inputs.means_corpus_sha256: TEXTS}
    status, mismatches, _ = check_path(
        _reproducer(toy_runner, monkeypatch, scan_corpora=corpora), path
    )
    assert status == "FAILED" and mismatches
