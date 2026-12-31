"""The reproduce and sign commands' own paths (cli_reproduce.py)."""

from datetime import date
from pathlib import Path

from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.cli.archive.cli_reproduce import _default_key, _rebuild_hint, _Reproducer
from openinterpretability.core.errata import Erratum, ErratumRule
from tests.test_dead import PROVENANCE


def _reproducer(**options):
    """A reproducer that trusts no signer and may load any model."""
    defaults = {"signers": "", "landed": {}, "tolerance": None, "scan_corpora": {},
                "allowed_models": (), "device": "cpu"}  # fmt: skip
    return _Reproducer(**(defaults | options))


def test_no_records_means_nothing_to_reproduce():
    result = CliRunner().invoke(cli, ["reproduce"])
    assert result.exit_code == 0, result.output
    assert result.output == "No records to reproduce.\n"


def test_a_file_that_is_not_a_record_fails(tmp_path):
    path = tmp_path / "r.json"
    path.write_text('{"submission": {}}')
    assert _reproducer().check(path) == ("FAILED", ["invalid experiment record"], [])


def test_a_record_an_erratum_sets_aside_is_skipped_unless_new(tmp_path, record):
    path = tmp_path / "r.json"
    path.write_text(record.model_dump_json())
    rule = ErratumRule(models=[record.submission.identifier.model_name])
    erratum = Erratum(id="bad-scan", date=date(2026, 11, 1), title="t", bug="b",
                      fixed_in="abcdef1", set_aside=True, rule=rule)  # fmt: skip
    skipped = _reproducer(errata=[erratum]).check(path)
    assert skipped == ("SET ASIDE by erratum bad-scan (reproduction skipped)", [], [])
    new = _reproducer(errata=[erratum], new={path.resolve()}).check(path)
    assert new == ("FAILED", ["a new record can't be set aside (erratum bad-scan)"], [])


def test_a_scan_pinned_to_auto_is_reproduced_in_the_reviews_dtype(record, monkeypatch):
    from openinterpretability.core.runtime.run_environment import RunEnvironment

    loads = []
    monkeypatch.setattr(
        "openinterpretability.cli._load_runner",
        lambda model, device, dtype, revision=None, attn=None: loads.append(dtype) or "runner",
    )
    prov = PROVENANCE.model_copy(update={"dtype": "auto"})
    env = RunEnvironment(device="cpu", dtype="bfloat16", openinterp_version="t", torch_version="t")
    record = record.model_copy(
        update={"submission": record.submission.model_copy(update={"provenance": prov}),
                "verdict": record.verdict.model_copy(update={"environment": env})}
    )  # fmt: skip
    assert _reproducer().runner(record, scan=True) == "runner"
    assert loads == ["float32"]  # the review's bfloat16, reproduced in float32


def test_the_default_key_is_the_new_key_file_on_a_new_machine(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))  # no key files of either name
    assert _default_key() == Path("~/.ssh/openinterpretability_signing")


def test_a_record_with_a_known_source_says_how_to_rebuild_it(record):
    from openinterpretability.corpora.corpus_rebuild import COMMITTED_SIDECARS, load_sources

    sha, source = next(iter(load_sources(COMMITTED_SIDECARS).items()))
    prov = PROVENANCE.model_copy(update={"corpus_sha256": sha, "corpus_source": source})
    record = record.model_copy(
        update={"submission": record.submission.model_copy(update={"provenance": prov})}
    )
    hint = _rebuild_hint(record, Path("r.json"))
    assert hint == "Rebuild it with `open-interpretability corpus --same-as r.json --out <file>`."


def test_a_key_outside_its_window_signs_nothing(tmp_path, record):
    from tests.test_signing import keypair, signer_line

    path = tmp_path / "wiki" / "experiments" / "m" / "r.json"
    path.parent.mkdir(parents=True)
    path.write_text(record.model_dump_json())
    key = keypair(tmp_path, "maintainer")
    signers = tmp_path / "allowed_signers"
    signers.write_text(signer_line("will", key, 'valid-before="20200101Z"'))  # revoked
    args = ["sign", str(path), "--key", str(key), "--allowed-signers", str(signers)]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 1
    assert f"Did not sign {path}" in result.output and "not valid now" in result.output
    assert not path.with_name("r.json.sig").exists()


def _reproduce_a_non_record(tmp_path):
    path = tmp_path / "r.json"
    path.write_text('{"submission": {}}')
    return path, CliRunner().invoke(cli, ["reproduce", str(path)])


def test_outside_github_actions_no_step_summary_is_written(tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    path, result = _reproduce_a_non_record(tmp_path)
    assert result.exit_code == 1
    assert "0/1 record(s) reproduced." in result.output
    assert f"::error file={path}" not in result.output
    assert not summary.exists()


def test_in_github_actions_without_a_step_summary_the_result_is_only_echoed(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    path, result = _reproduce_a_non_record(tmp_path)
    assert result.exit_code == 1
    assert f"::error file={path}::" in result.output
    assert "0/1 record(s) reproduced." in result.output


def _local_dictionary_record(record, repo: Path, filename: str):
    from openinterpretability.core.identifiers import FeatureIdentifier
    from openinterpretability.core.profiles import DictionaryProfile
    from openinterpretability.harness.dictionaries import LOCAL_REVISION

    ident = FeatureIdentifier(
        model_name=record.submission.identifier.model_name,
        layer=0,
        dictionary="gpt2-spd-split4",
        feature_idx=0,
    )
    profile = DictionaryProfile(
        kind="spd", repo=str(repo), revision=LOCAL_REVISION, path=filename,
        input_site="mlp_hidden", activation="causal_importance", n_features=2, density=0.5,
        tokens=1,
    )  # fmt: skip
    sub = record.submission.model_copy(update={"identifier": ident, "dictionary_profile": profile})
    return record.model_copy(update={"submission": sub})


def test_signed_local_dictionary_record_skips_when_weights_are_absent(
    tmp_path, record, monkeypatch
):
    from openinterpretability.checking.signing import sign_record
    from openinterpretability.core.errata import Edit
    from openinterpretability.reproduction.reproduce import ReproductionReport
    from tests.test_signing import keypair, signer_line

    rec = _local_dictionary_record(record, tmp_path / "missing", "layer_0.safetensors")
    path = tmp_path / "r.json"
    path.write_text(rec.model_dump_json())
    key = keypair(tmp_path, "maintainer")
    sign_record(path, key)
    signers = signer_line("will", key)
    missing = tmp_path / "missing" / "layer_0.safetensors"
    expected = f"local dictionary weights {missing} are not present here"

    # Signed with missing weights and include_signed=True: skip with warning, keep prior notes.
    erratum = Erratum(
        id="note-edit", date=date(2026, 12, 1), title="t", bug="b", fixed_in="abcdef1",
        rule=ErratumRule(models=[rec.submission.identifier.model_name]),
        edits=[Edit(path="verdict.notes", value="edited")],
    )  # fmt: skip
    reproducer = _reproducer(signers=signers, include_signed=True, errata=[erratum])
    status, problems, warnings = reproducer.check(path)
    assert status == "SIGNED by will (reproduction skipped)"
    assert problems == []
    assert warnings == ["checked with the edits of erratum note-edit", expected]

    # Revoked key (outside window): signer is None, so missing local weights fail cleanly.
    revoked = signer_line("will", key, 'valid-before="20200101Z"')
    status, problems, warnings = _reproducer(signers=revoked, include_signed=True).check(path)
    assert status == "FAILED" and problems == [expected]
    assert any("not valid now" in w for w in warnings)

    # Unsigned record: fails cleanly with the missing-weights refusal.
    unsigned = tmp_path / "unsigned.json"
    unsigned.write_text(rec.model_dump_json())
    assert _reproducer(include_signed=True, measurements_only=True).check(unsigned) == (
        "FAILED",
        [expected],
        [],
    )

    # Earlier refusal (unallowed model or non-preset dictionary) takes precedence.
    ci = _reproducer(allowed_models=("other/model",))
    assert "allow-list" in ci.refusal(rec)

    # When local weights ARE on disk, include_signed reproduces instead of skipping.
    (tmp_path / "missing").mkdir()
    (tmp_path / "missing" / "layer_0.safetensors").write_bytes(b"")
    called = []
    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *a, **k: "runner")
    monkeypatch.setattr(
        "openinterpretability.reproduction.reproduce.reproduce_record",
        lambda rec, *a, **k: called.append(rec) or ReproductionReport(path=path, record=rec),
    )
    status, problems, warnings = _reproducer(
        signers=signers, include_signed=True, measurements_only=True
    ).check(path)
    assert (status, problems, warnings) == ("REPRODUCED", [], [])
    assert len(called) == 1

    # Tampered signed record still fails signature verification even when weights are absent.
    (tmp_path / "missing" / "layer_0.safetensors").unlink()
    path.write_text(path.read_text() + "\n")
    status, problems, warnings = _reproducer(signers=signers, include_signed=True).check(path)
    assert status == "FAILED" and any("not a valid signature" in p for p in problems)


def test_check_uses_landing_time_scan_corpus_and_reports_mismatches(tmp_path, record, monkeypatch):
    from datetime import UTC, datetime

    from openinterpretability.checking.signing import sign_record
    from openinterpretability.core.schemas import CorpusSample
    from openinterpretability.reproduction.reproduce import ReproductionReport
    from tests.test_signing import keypair, signer_line

    # Landing time validates a signature whose key was revoked later.
    path = tmp_path / "signed.json"
    path.write_text(record.model_dump_json())
    key = keypair(tmp_path, "maintainer")
    sign_record(path, key)
    revoked_later = signer_line("will", key, 'valid-before="20260101Z"')
    landed = {path.resolve(): datetime(2025, 6, 1, tzinfo=UTC)}
    assert _reproducer(signers=revoked_later, landed=landed).check(path) == (
        "SIGNED by will (reproduction skipped)",
        [],
        [],
    )

    # refusal checks protocol version directly when measurements_only is False.
    assert "protocol" in (_reproducer(measurements_only=False).refusal(record) or "")

    # check passes path and scan_corpus to reproduce_record, records corpus notes, and fails on
    # mismatches.
    from openinterpretability.corpora.corpus_rebuild import COMMITTED_SIDECARS, load_sources

    known_sha, known_source = next(iter(load_sources(COMMITTED_SIDECARS).items()))
    sample = CorpusSample(
        seed=0, max_tokens=10, documents=2, corpus_documents=2, tokens=4, sha256="0" * 64
    )
    prov = PROVENANCE.model_copy(
        update={
            "corpus_sha256": known_sha,
            "corpus_source": known_source,
            "corpus_sample": sample,
        }
    )
    rec = record.model_copy(
        update={"submission": record.submission.model_copy(update={"provenance": prov})}
    )
    rec_path = tmp_path / "rec.json"
    rec_path.write_text(rec.model_dump_json())
    seen = []
    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *a, **k: "runner")
    monkeypatch.setattr(
        "openinterpretability.reproduction.reproduce.reproduce_record",
        lambda r, _run, _tol, p=None, corpus=None, **k: (
            seen.append((p, corpus)) or ReproductionReport(path=p, record=r, mismatches=["bad"])
        ),
    )
    known = _reproducer(
        scan_corpora={known_sha: ["doc"]}, corpus_given=True, measurements_only=True
    )
    assert known.check(rec_path) == ("FAILED", ["bad"], [])
    assert seen == [(rec_path, (["doc"], known_sha))]

    unknown = _reproducer(scan_corpora={}, corpus_given=True, measurements_only=True)
    status, problems, warnings = unknown.check(rec_path)
    assert status == "FAILED" and problems == ["bad"]
    assert any(f"--same-as {rec_path}" in w for w in warnings)


def test_reproducer_load_evicts_other_models_but_keeps_same_model_dtypes(monkeypatch):
    import gc

    import torch

    loaded = []
    gc_calls = []
    cuda_clears = []

    def fake_load(model, device, dtype, revision=None, attn=None):
        loaded.append((model, device, dtype, revision, attn))
        return f"{model}:{dtype}"

    monkeypatch.setattr("openinterpretability.cli._load_runner", fake_load)
    monkeypatch.setattr(gc, "collect", lambda: gc_calls.append(1) or 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cuda_clears.append(1))

    reproducer = _reproducer()
    assert reproducer.load("m1", "r1", "float32", "eager") == "m1:float32"
    assert loaded == [("m1", "cpu", "float32", "r1", "eager")]
    # Cache hit does not reload or evict.
    assert reproducer.load("m1", "r1", "float32", "eager") == "m1:float32"
    # Same model with a second dtype (scan vs review) keeps both cached without eviction.
    assert reproducer.load("m1", "r1", "bfloat16", "eager") == "m1:bfloat16"
    assert sorted(reproducer.runners) == [
        ("m1", "r1", "bfloat16", "eager"),
        ("m1", "r1", "float32", "eager"),
    ]
    assert gc_calls == [] and cuda_clears == []

    # Switching models evicts every runner for the previous model before loading the new one.
    seen_before_load = []

    def spy_load(model, device, dtype, revision=None, attn=None):
        seen_before_load.append(dict(reproducer.runners))
        return fake_load(model, device, dtype, revision, attn)

    monkeypatch.setattr("openinterpretability.cli._load_runner", spy_load)
    assert reproducer.load("m2", "r2", "float32", "sdpa") == "m2:float32"
    assert seen_before_load == [{}]
    assert list(reproducer.runners) == [("m2", "r2", "float32", "sdpa")]
    assert loaded[-1] == ("m2", "cpu", "float32", "r2", "sdpa")
    assert len(gc_calls) == 1 and cuda_clears == []

    # When CUDA is available, switching models also clears the CUDA cache.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert reproducer.load("m3", "r3", "float32", "eager") == "m3:float32"
    assert list(reproducer.runners) == [("m3", "r3", "float32", "eager")]
    assert len(gc_calls) == 2 and len(cuda_clears) == 1


def test_reproduce_model_slug_filters_selected_records(tmp_path):
    from openinterpretability.cli.archive.cli_reproduce_helpers import _chosen_records

    a = tmp_path / "wiki" / "experiments" / "model--a" / "L0" / "N0-positive" / "1.json"
    b = tmp_path / "wiki" / "explanations" / "model--b" / "abc" / "1.json"
    stray = tmp_path / "wiki" / "experiments" / "stray.json"
    for p in (a, b, stray):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{"submission": {}}')

    assert _chosen_records((a, b, stray), None, None, None, tmp_path / "wiki") == [a, b, stray]
    assert _chosen_records((a, b, stray), None, None, None, tmp_path / "wiki", ("model--a",)) == [a]
    assert _chosen_records(
        (a, b, stray), None, None, None, tmp_path / "wiki", ("model--a", "model--b")
    ) == [a, b]
    assert _chosen_records((a, b, stray), None, None, None, tmp_path / "wiki", ("model--c",)) == []

    # CLI flag filters out non-matching records and reports nothing to reproduce.
    none_res = CliRunner().invoke(cli, ["reproduce", str(a), str(b), "--model-slug", "model--c"])
    assert none_res.exit_code == 0, none_res.output
    assert none_res.output == "No records to reproduce.\n"

    # CLI flag selects only the matching model's record.
    one_res = CliRunner().invoke(cli, ["reproduce", str(a), str(b), "--model-slug", "model--a"])
    assert one_res.exit_code == 1
    assert "0/1 record(s) reproduced." in one_res.output
    assert str(a) in one_res.output and str(b) not in one_res.output


def test_chosen_records_combines_explicit_changed_and_sampled(tmp_path, monkeypatch):
    import os
    import time
    from datetime import UTC, datetime

    from openinterpretability.cli.archive.cli_reproduce_helpers import _chosen_records

    wiki = tmp_path / "wiki"
    a = wiki / "experiments" / "model--a" / "L0" / "N0-positive" / "1.json"
    b = wiki / "experiments" / "model--b" / "L0" / "N0-positive" / "2.json"
    c = wiki / "experiments" / "model--a" / "L0" / "N1-positive" / "3.json"
    for p in (a, b, c):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")

    changed_calls = []
    monkeypatch.setattr(
        "openinterpretability.checking.checks.changed_records",
        lambda w, ref: changed_calls.append((w, ref)) or [a, b],
    )
    sample_calls = []
    monkeypatch.setattr(
        "openinterpretability.reproduction.reproduce.rotating_sample",
        lambda reg, n, day: sample_calls.append((list(reg), n, day)) or [b, c],
    )

    explicit_day = datetime(2026, 12, 1, tzinfo=UTC)
    got = _chosen_records((a,), "origin/main", 2, explicit_day, wiki)
    assert got == [a, b, c]
    assert changed_calls == [(wiki, "origin/main")]
    assert sample_calls == [([a, c, b], 2, date(2026, 12, 1))]

    # Default sample_date uses UTC today even when the local timezone is on another calendar day.
    utc_now = datetime.now(UTC)
    old_tz = os.environ.get("TZ")
    os.environ["TZ"] = "UTC-14" if utc_now.hour >= 12 else "UTC+14"
    if hasattr(time, "tzset"):
        time.tzset()
    try:
        sample_calls.clear()
        got_utc = _chosen_records((), None, 1, None, wiki, ("model--a",))
        assert got_utc == [c]
        assert sample_calls[0][2] == datetime.now(UTC).date()
    finally:
        if old_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old_tz
        if hasattr(time, "tzset"):
            time.tzset()


def test_reproduce_gives_the_base_ref_to_the_reproducer(tmp_path, monkeypatch):
    """A new explanation record's registry pin is checked against --base-ref, not HEAD."""
    from openinterpretability.checking import checks, signing
    from openinterpretability.cli.archive import cli_reproduce

    record = tmp_path / "r.json"
    record.write_text("{}")
    seen = []

    def check_all(reproducer, paths, *rest):
        seen.append(reproducer.base_ref)
        return [], [], []

    monkeypatch.setattr(cli_reproduce, "_check_all", check_all)
    monkeypatch.setattr(checks, "changed_records", lambda wiki, ref: [])
    monkeypatch.setattr(signing, "allowed_signers_text", lambda path, ref: "")
    monkeypatch.setattr(signing, "landing_times", lambda ref: {})
    for options in (["--base-ref", "origin/main"], []):
        result = CliRunner().invoke(cli, ["reproduce", str(record), *options])
        assert result.exit_code == 0, result.output
    assert seen == ["origin/main", "HEAD"]
