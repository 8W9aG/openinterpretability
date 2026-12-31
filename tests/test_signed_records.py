"""Signed explanation, fix and patch records (#13618)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from click.testing import CliRunner

from openinterpretability.checking.signing import sign_record
from openinterpretability.cli import cli
from tests.test_cli_reproduce import _reproducer
from tests.test_signing import keypair, keys, signer_line  # noqa: F401  (fixture)

STAMP = "20261216T000000Z.json"


@pytest.fixture
def explanation(tmp_path, monkeypatch):
    """An explanation-record path, and the calls that reach ``check_path``."""
    path = tmp_path / "wiki" / "explanations" / "m" / "abc" / STAMP
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    calls = []

    def check_path(reproducer, where):
        calls.append(where)
        return "REPRODUCED", [], ["measured"]

    monkeypatch.setattr(
        "openinterpretability.reproduction.reproduce_explanation.check_path", check_path
    )
    return path, calls


def test_a_signed_explanation_skips_reproduction(tmp_path, explanation):
    path, calls = explanation
    key = keypair(tmp_path, "maintainer")
    sign_record(path, key)
    result = _reproducer(signers=signer_line("will", key)).check(path)
    assert result == ("SIGNED by will (reproduction skipped)", [], [])
    assert calls == []


def test_an_unsigned_explanation_is_reproduced(explanation):
    path, calls = explanation
    assert _reproducer().check(path) == ("REPRODUCED", [], ["measured"])
    assert calls == [path]


def test_include_signed_reproduces_a_signed_explanation(tmp_path, explanation):
    path, calls = explanation
    key = keypair(tmp_path, "maintainer")
    sign_record(path, key)
    reproducer = _reproducer(signers=signer_line("will", key), include_signed=True)
    assert reproducer.check(path) == ("REPRODUCED", [], ["measured"])
    assert calls == [path]


def test_a_bad_explanation_signature_fails(tmp_path, explanation):
    path, calls = explanation
    key = keypair(tmp_path, "maintainer")
    sign_record(path, key)
    path.write_text('{"changed": true}')
    status, problems, warnings = _reproducer(signers=signer_line("will", key)).check(path)
    assert status == "FAILED" and "not a valid signature" in problems[0] and warnings == []
    assert calls == []


def test_an_explanation_signed_outside_the_window_is_reproduced_with_a_note(tmp_path, explanation):
    path, calls = explanation
    key = keypair(tmp_path, "maintainer")
    sign_record(path, key)
    revoked = signer_line("will", key, 'valid-before="20200101Z"')
    status, problems, warnings = _reproducer(signers=revoked).check(path)
    assert (status, problems) == ("REPRODUCED", [])
    assert "not valid now" in warnings[0] and warnings[0].endswith("so it is reproduced")
    assert warnings[1:] == ["measured"]
    assert calls == [path]


def test_the_landing_time_decides_an_explanation_signature(tmp_path, explanation):
    path, calls = explanation
    key = keypair(tmp_path, "maintainer")
    sign_record(path, key)
    revoked_later = signer_line("will", key, 'valid-before="20260101Z"')
    landed = {path.resolve(): datetime(2025, 6, 1, tzinfo=UTC)}
    result = _reproducer(signers=revoked_later, landed=landed).check(path)
    assert result == ("SIGNED by will (reproduction skipped)", [], [])
    assert calls == []


def test_the_ci_gate_skips_validly_signed_explanations(tmp_path, monkeypatch):
    from openinterpretability.checking.signing import needs_reproduction

    monkeypatch.chdir(tmp_path)
    key = keypair(tmp_path, "maintainer")
    signers = signer_line("will", key)
    paths = []
    for kind in ("experiments", "explanations"):
        path = tmp_path / "wiki" / kind / "m" / "a" / STAMP
        path.parent.mkdir(parents=True)
        path.write_text("{}")
        sign_record(path, key)
        paths.append(path.relative_to(tmp_path).as_posix())
    assert needs_reproduction(paths, signers, {}) is False
    fix = tmp_path / "wiki" / "fixes" / "m" / "a" / STAMP
    fix.parent.mkdir(parents=True)
    fix.write_text("{}")
    sign_record(fix, key)
    assert needs_reproduction([*paths, "wiki/fixes/m/a/" + STAMP], signers, {}) is True


@pytest.mark.parametrize("kind", ["explanations", "fixes", "patches"])
def test_sign_accepts_explanation_fix_and_patch_records(tmp_path, keys, kind):  # noqa: F811
    maintainer, _ = keys
    path = tmp_path / "wiki" / kind / "m" / "a" / STAMP
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    signers = tmp_path / "allowed_signers"
    signers.write_text(signer_line("will", maintainer))
    args = ["sign", str(path), "--key", str(maintainer), "--allowed-signers", str(signers)]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert path.with_name(STAMP + ".sig").exists()


def test_sign_refuses_other_files_and_signs_none(tmp_path, keys):  # noqa: F811
    maintainer, _ = keys
    good = tmp_path / "wiki" / "fixes" / "m" / "a" / STAMP
    good.parent.mkdir(parents=True)
    good.write_text("{}")
    draw = tmp_path / "wiki" / "draws" / "m" / STAMP
    draw.parent.mkdir(parents=True)
    draw.write_text("{}")
    args = ["sign", str(good), str(draw), "--key", str(maintainer)]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 2
    assert f"can be signed: {draw}" in result.output
    assert "wiki/experiments/, wiki/explanations/, wiki/patches/, wiki/fixes/" in result.output
    assert not good.with_name(STAMP + ".sig").exists()


def test_sign_written_reports_a_signature_and_a_failure(tmp_path, monkeypatch):
    from openinterpretability.checking import signing

    path = tmp_path / "r.json"
    said = []
    monkeypatch.setattr(signing, "auto_sign", lambda p: "will")
    assert signing.sign_written(path, said.append) == "will"
    assert said == [f"Signed as will: {path}.sig"]

    def refuse(p):
        raise signing.SignatureError("expired")

    monkeypatch.setattr(signing, "auto_sign", refuse)
    said.clear()
    assert signing.sign_written(path, said.append) is None
    assert said == [f"warning: could not sign {path}: expired"]


def test_sign_written_says_to_stderr_by_default(tmp_path, monkeypatch, capsys):
    from openinterpretability.checking import signing

    monkeypatch.setattr(signing, "auto_sign", lambda p: None)
    assert signing.sign_written(tmp_path / "r.json") is None
    out, err = capsys.readouterr()
    assert out == ""
    note = "Not signed: r.json. Sign it with `open-interpretability sign` and a trusted key.\n"
    assert err == note


def test_explanation_write_local_signs_the_record(tmp_path, monkeypatch):
    from openinterpretability.checking import signing
    from openinterpretability.explain.running import explain_land

    signed = []
    monkeypatch.setattr(signing, "auto_sign", lambda p: signed.append(p))
    record = _explanation_record()
    path = explain_land.write_local(record, tmp_path)
    assert signed == [path]


def test_land_record_commits_the_signature_when_signed(tmp_path, monkeypatch):
    from openinterpretability.explain.running import explain_land
    from openinterpretability.loops import experiment_loop, git_fetch

    monkeypatch.setattr(git_fetch, "fetch_main_or_raise", lambda *a: None)
    commands = []
    for name in ("openinterpretability", "land", "say"):
        monkeypatch.setattr(experiment_loop, name, lambda *a, **k: True)

    def fake_sh(cmd, **k):
        commands.append(cmd)
        return "main" if "--abbrev-ref" in cmd else ""

    monkeypatch.setattr(experiment_loop, "sh", fake_sh)
    monkeypatch.setattr(experiment_loop, "pr_url", lambda: "url")
    monkeypatch.setattr(explain_land, "sign_written", lambda p: "will")
    record = _explanation_record()
    monkeypatch.chdir(tmp_path)
    explain_land.land_record(record)
    add = next(c for c in commands if c[:2] == ["git", "add"])
    assert len(add) == 4 and add[3] == add[2] + ".sig"

    commands.clear()
    monkeypatch.setattr(explain_land, "sign_written", lambda p: None)
    record = _explanation_record(prompt="Bye")
    explain_land.land_record(record)
    add = next(c for c in commands if c[:2] == ["git", "add"])
    assert len(add) == 3


def test_fix_page_says_whether_the_fix_is_signed(tmp_path):
    from openinterpretability.builder.pages.fix_pages import signature_of

    key = keypair(tmp_path, "maintainer")
    path = tmp_path / STAMP
    path.write_text("{}")
    assert signature_of(path, "") == "Unsigned"
    sign_record(path, key)
    assert signature_of(path, signer_line("will", key)) == "Signed by will"
    assert signature_of(path, "") == "Signature not trusted"


def _explanation_record(prompt: str = "Hi"):
    from openinterpretability.core.records.explanation_records import ExplanationRecord

    return ExplanationRecord(
        model_name="m", prompt=prompt, position=0, answer="!", explained_share=0.5,
        blocked_share=0.0, prompt_coverage=0.8, random_coverage=0.1, units=[],
        package_version="0.1", written=datetime(2026, 1, 1, tzinfo=UTC),
    )  # fmt: skip


def test_load_fixes_reads_each_fix_signature_from_the_allowed_signers(tmp_path):
    from openinterpretability.builder.pages.fix_pages import load_fixes
    from tests.test_builder_fix_pages import _record, _write

    wiki = tmp_path / "wiki"
    path = _write(wiki, _record(datetime(2026, 12, 1, tzinfo=UTC)))
    assert [v.signature for v in load_fixes(wiki)] == ["Unsigned"]
    key = keypair(tmp_path, "maintainer")
    sign_record(path, key)
    assert [v.signature for v in load_fixes(wiki)] == ["Signature not trusted"]  # no list
    signers = tmp_path / ".github" / "allowed_signers"
    signers.parent.mkdir()
    signers.write_text(signer_line("will", key))
    assert [v.signature for v in load_fixes(wiki)] == ["Signed by will"]


def test_load_fixes_takes_the_newest_version_by_its_written_time(tmp_path):
    from openinterpretability.builder.pages.fix_pages import load_fixes
    from tests.test_builder_fix_pages import _record, _write

    wiki = tmp_path / "wiki"
    newer = _write(wiki, _record(datetime(2026, 12, 2, tzinfo=UTC), chosen="E"))
    older = _record(datetime(2026, 12, 1, tzinfo=UTC))
    # A file name that sorts after the newer one, so that only the written time decides.
    (newer.parent / "99991231T000000Z.json").write_text(older.model_dump_json())
    (view,) = load_fixes(wiki)
    assert view.record.plan.chosen == "E" and view.versions == 2


def test_signable_reads_relative_and_absolute_paths():
    from openinterpretability.core.record_kinds import signable

    assert signable("wiki/errata.jsonl") and signable("/repo/wiki/errata.jsonl")
    assert signable("wiki/patches/m/a.json") and not signable("wiki/patches/m/a.json.sig")
    assert not signable("notwiki/errata.jsonl") and not signable("wiki/draws/m/a.json")
