import json
import re
import subprocess
from datetime import timedelta
from pathlib import Path

import pytest

from openinterpretability.builder.archive.wiki import archive_path, write_experiment_page
from openinterpretability.checking.checks import check_registry
from openinterpretability.core.schemas import AuditRecord


@pytest.fixture
def submission(submission):
    """The shared submission, with the model fields that a new record must have."""
    return submission.model_copy(update={"model_num_layers": 2, "model_mlp_width": 8})


@pytest.fixture
def repo(tmp_path, monkeypatch, record):
    """A minimal registry: one experiment (record + page), committed to git."""
    monkeypatch.chdir(tmp_path)
    write_experiment_page(record, tmp_path / "wiki")
    (tmp_path / ".gitignore").write_text("wiki/README.md\nwiki/experiments/**/README.md\n")
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "base"], check=True)
    return tmp_path


def messages(report):
    return " | ".join(p.message for p in report.problems)


def page_of(repo):
    return next(p for p in (repo / "wiki").rglob("2*.md"))


def test_consistent_registry_passes(repo):
    report = check_registry()
    assert report.ok, messages(report)
    assert (report.records, report.pages) == (1, 1)


def _later(record, hours):
    verdict = record.verdict.model_copy(
        update={"timestamp": record.verdict.timestamp + timedelta(hours=hours)}
    )
    return record.model_copy(update={"verdict": verdict})


def test_many_experiments_per_neuron(repo, record):
    for hours in (1, 2):
        write_experiment_page(_later(record, hours), repo / "wiki", kind="reevaluation")
    report = check_registry()
    assert report.ok, messages(report)
    assert (report.records, report.pages) == (3, 3)


def _revision(record, revises, hours=1):
    later = _later(record, hours)
    sub = later.submission.model_copy(update={"supersedes": revises})
    return later.model_copy(update={"submission": sub})


def test_revision_links_an_earlier_experiment(repo, record):
    first = page_of(repo).stem
    page = write_experiment_page(_revision(record, first), repo / "wiki")
    assert check_registry(base_ref="main").ok
    text = page.read_text()
    assert f'supersedes: "{first}"' in text and f"| Revises | [{first}]({first}.md) |" in text
    write_experiment_page(_revision(record, None, hours=2), repo / "wiki")  # rebuild the index
    neuron = (page.parent / "README.md").read_text()
    assert f"revises [{first}]({first}.md)" in neuron


@pytest.mark.parametrize(
    "revises, message",
    [("20990101T000000Z", "not an earlier experiment"), ("20000101T000000Z", "no such experiment")],
)
def test_revision_must_name_an_earlier_experiment_on_the_unit(repo, record, revises, message):
    write_experiment_page(_revision(record, revises), repo / "wiki")
    assert message in messages(check_registry())


def test_page_and_record_agree_on_supersedes(repo):
    page = page_of(repo)
    page.write_text(page.read_text().replace("---\n", '---\nsupersedes: "x"\n', 1))
    assert "front matter supersedes" in messages(check_registry())


def test_record_without_page(repo):
    page_of(repo).unlink()
    assert "has no page" in messages(check_registry())


def test_page_without_record(repo):
    page_of(repo).with_suffix(".json").unlink()
    assert "missing experiment record" in messages(check_registry())


def test_unreviewed_record(repo, record, submission):
    stray = archive_path(repo / "wiki", record).with_name("x.json")
    stray.write_text(AuditRecord(submission=submission).model_dump_json())
    assert "no verdict" in messages(check_registry())


def test_invalid_and_misplaced_records(repo, record):
    folder = archive_path(repo / "wiki", record).parent
    (folder / "bad.json").write_text('{"submission": {}}')
    (folder / "20200101T000000Z.json").write_text(record.model_dump_json())
    text = messages(check_registry())
    assert "invalid experiment record" in text and "belongs at" in text


def test_legacy_audits_dir_rejected(repo, record):
    (repo / "audits").mkdir()
    (repo / "audits" / "a.json").write_text(record.model_dump_json())
    assert "audits/ is retired" in messages(check_registry())


def test_front_matter_must_match_record(repo):
    page = page_of(repo)
    page.write_text(page.read_text().replace('status: "VERIFIED"', 'status: "REJECTED"'))
    text = messages(check_registry())
    assert "front matter status" in text


@pytest.mark.parametrize(
    "key, value",
    [("layer", '"5x"'), ("model", '"other/model"'), ("neuron", "9999"), ("pole", '"negative"')],
)
def test_page_unit_fields_must_match_record(repo, key, value):
    """The GitHub Wiki export reads these fields from the page, so a page can't change them."""
    page = page_of(repo)
    text, count = re.subn(rf"^{key}: .*$", f"{key}: {value}", page.read_text(), count=1, flags=re.M)
    assert count == 1
    page.write_text(text)
    assert f"front matter {key}=" in messages(check_registry())


def test_committed_index_rejected(repo):
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "add", "-f", "wiki"], check=True)
    subprocess.run([*git, "commit", "-qm", "index"], check=True)
    assert "not committed" in messages(check_registry(base_ref="main~1"))


def test_discussion_edits_allowed(repo):
    page = page_of(repo)
    page.write_text(page.read_text() + "\nA note from a reviewer.\n")
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "note"], check=True
    )
    report = check_registry(base_ref="main~1")
    assert report.ok, messages(report)


def test_body_edits_and_deletions_rejected(repo):
    page = page_of(repo)
    page.write_text(page.read_text().replace("## Hypothesis", "## Hypothesis (edited)"))
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "edit"], check=True
    )
    assert "only the Discussion section" in messages(check_registry(base_ref="main~1"))

    subprocess.run(["git", "rm", "-q", str(page)], check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "rm"], check=True
    )
    assert "must not be deleted" in messages(check_registry(base_ref="main~2"))


def test_cli_exit_code(repo):
    from click.testing import CliRunner

    from openinterpretability.cli import cli

    assert CliRunner().invoke(cli, ["check"]).exit_code == 0
    page_of(repo).unlink()
    result = CliRunner().invoke(cli, ["check"])
    assert result.exit_code == 1
    assert "has no page" in result.output


def test_archive_edits_rejected_by_write_once(repo):
    archived = page_of(repo).with_suffix(".json")
    archived.write_text(archived.read_text() + "\n")
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "touch"], check=True
    )
    assert "archived experiment records are write-once" in messages(
        check_registry(base_ref="main~1")
    )


def test_new_records_spell_agents_canonically(repo, record):
    sub = record.submission.model_copy(
        update={"submitting_agent_model": "external/deepseek-flash[1m]"}
    )
    write_experiment_page(_later(record.model_copy(update={"submission": sub}), 1), repo / "wiki")
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "new"], check=True)
    assert "submitting_agent_model='external/deepseek-flash[1m]': spell it " in messages(
        check_registry(base_ref="main~1")
    )
    assert check_registry().ok  # without a base ref, old records keep their spellings


def _spelled(record, submitter, reviewer):
    sub = record.submission.model_copy(update={"submitting_agent_model": submitter})
    verdict = record.verdict.model_copy(update={"reviewer_agent_model": reviewer})
    return record.model_copy(update={"submission": sub, "verdict": verdict})


def test_follow_ups_may_keep_the_spelling_of_their_unit(repo, record):
    old_name, git = (
        "external/deepseek-flash[1m]",
        ["git", "-c", "user.email=t@t", "-c", "user.name=t"],
    )
    write_experiment_page(_later(_spelled(record, old_name, old_name), 1), repo / "wiki")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "old spelling"], check=True)
    subprocess.run([*git, "branch", "base"], check=True)

    # A reevaluation copies both names. An independent review adds a new reviewer.
    write_experiment_page(_later(_spelled(record, old_name, old_name), 2), repo / "wiki")
    write_experiment_page(
        _later(_spelled(record, old_name, "external/claude-opus-5-5"), 3), repo / "wiki"
    )
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "follow-ups"], check=True)
    report = check_registry(base_ref="base")
    assert report.ok, messages(report)


def test_inherited_spelling_needs_the_same_field_in_an_older_record(repo, record):
    old_name, git = (
        "external/deepseek-flash[1m]",
        ["git", "-c", "user.email=t@t", "-c", "user.name=t"],
    )
    write_experiment_page(
        _later(_spelled(record, old_name, "external/claude-opus-5-5"), 1), repo / "wiki"
    )
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "old proposer"], check=True)
    subprocess.run([*git, "branch", "base"], check=True)

    # The reviewer spelling is new. A record of this change cannot excuse itself.
    write_experiment_page(_later(_spelled(record, old_name, old_name), 2), repo / "wiki")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "new reviewer"], check=True)
    problems = messages(check_registry(base_ref="base"))
    assert "reviewer_agent_model=" in problems
    assert "submitting_agent_model=" not in problems


def _commit_new_record(repo, record):
    """Commit ``record`` one hour later than the base. Return its path."""
    later = _later(record, 1)
    write_experiment_page(later, repo / "wiki")
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "new"], check=True)
    return archive_path(repo / "wiki", later)


def _with_fields(record, **fields):
    sub = record.submission.model_copy(update=fields)
    return record.model_copy(update={"submission": sub})


def test_new_records_need_the_model_fields(repo, record):
    _commit_new_record(repo, _with_fields(record, model_mlp_width=None, model_num_layers=None))
    problems = messages(check_registry(base_ref="main~1"))
    assert "model_num_layers is null" in problems
    assert "model_mlp_width is null" in problems
    assert check_registry().ok  # without a base ref, old records keep their shape


def test_new_records_need_every_model_field_in_the_file(repo, record):
    path = _commit_new_record(repo, record)
    raw = json.loads(path.read_text())
    del raw["submission"]["model_n_heads"]
    path.write_text(json.dumps(raw) + "\n")
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "commit", "-qam", "absent"], check=True)
    assert "model_n_heads is missing" in messages(check_registry(base_ref="main~2"))


def test_only_head_records_have_a_head_count(repo, record):
    _commit_new_record(repo, _with_fields(record, model_n_heads=4))
    assert "model_n_heads must be null on a mlp_neuron_pole" in messages(
        check_registry(base_ref="main~1")
    )


def test_re_review_may_keep_a_null_that_its_unit_has(tmp_path, monkeypatch, record):
    monkeypatch.chdir(tmp_path)
    old = _with_fields(record, model_num_layers=2, model_mlp_width=None)
    write_experiment_page(old, tmp_path / "wiki")
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "base"], check=True)
    _commit_new_record(tmp_path, old)
    report = check_registry(base_ref="main~1")
    assert report.ok, messages(report)


def _commit(message="next"):
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", message], check=True)


@pytest.fixture
def old_problem(repo):
    """A registry whose base already holds an invalid record, on a new branch from it."""
    (page_of(repo).parent / "20200101T000000Z.json").write_text("{}")
    _commit("base with a problem")
    subprocess.run(["git", "checkout", "-qb", "branch"], check=True)
    return repo


def test_a_branch_check_reads_only_what_the_branch_changes(old_problem, record):
    assert "invalid experiment record" in messages(check_registry())
    report = check_registry(base_ref="main")
    assert report.ok, messages(report)
    assert report.changed_only and (report.records, report.pages) == (0, 0)

    write_experiment_page(_later(record, 1), old_problem / "wiki", kind="reevaluation")
    _commit()
    report = check_registry(base_ref="main")
    assert report.ok, messages(report)
    assert (report.records, report.pages) == (1, 1)


def test_a_change_outside_the_wiki_checks_every_record(old_problem):
    (old_problem / ".gitignore").write_text("wiki/README.md\n")  # tracked, not yet committed
    report = check_registry(base_ref="main")
    assert not report.changed_only and "invalid experiment record" in messages(report)
    _commit()
    report = check_registry(base_ref="main")
    assert not report.changed_only and "invalid experiment record" in messages(report)


def test_untracked_scratch_files_do_not_force_a_full_check(old_problem):
    (old_problem / "ev.json").write_text("{}")
    assert check_registry(base_ref="main").changed_only


def test_a_branch_check_sees_uncommitted_records(repo, record):
    page = write_experiment_page(_later(record, 1), repo / "wiki", kind="reevaluation")
    page.unlink()
    assert "has no page" in messages(check_registry(base_ref="main"))


def test_a_branch_check_sees_a_page_without_its_record(repo, record):
    page = write_experiment_page(_later(record, 1), repo / "wiki", kind="reevaluation")
    page.with_suffix(".json").unlink()
    assert "missing experiment record" in messages(check_registry(base_ref="main"))


def test_a_branch_check_compares_a_changed_page_with_its_record(repo):
    page = page_of(repo)
    page.write_text(page.read_text().replace('"VERIFIED"', '"REJECTED"', 1))
    text = messages(check_registry(base_ref="main"))
    assert "front matter status" in text and "only the Discussion section" in text


def test_a_branch_check_sees_a_signature_without_a_record(repo):
    (page_of(repo).parent / "20200101T000000Z.json.sig").write_text("sig")
    assert "signature for a missing record" in messages(check_registry(base_ref="main"))


def test_a_branch_check_sees_uncommitted_deletions(repo):
    page = page_of(repo)
    page.with_suffix(".json").unlink()
    assert "write-once" in messages(check_registry(base_ref="main"))
    page.unlink()
    assert "must not be deleted" in messages(check_registry(base_ref="main"))


def test_a_deletion_names_the_command_that_restores_the_file(repo):
    """A branch that deletes a record, its signature or its page gets the restore command."""
    page = page_of(repo)
    sig = page.with_suffix(".json.sig")
    sig.write_text("sig\n")
    _commit_all("sign")
    deleted = [page, page.with_suffix(".json"), sig]
    for path in deleted:
        path.unlink()
    _commit_all("delete by accident")
    problems = {p.path: p.message for p in check_registry(base_ref="main~1").problems}
    for path in deleted:
        name = path.relative_to(repo).as_posix()
        assert problems[Path(name)].endswith(
            "; this branch deletes a file that main~1 has. If the deletion is not intended,"
            f" restore the file: `git checkout main~1 -- {name}`"
        )


def test_an_edit_gets_no_restore_command(repo):
    archived = page_of(repo).with_suffix(".json")
    archived.write_text(archived.read_text() + "\n")
    _commit_all("touch")
    text = messages(check_registry(base_ref="main~1"))
    assert "archived experiment records are write-once" in text
    assert "git checkout" not in text


def test_new_draws_and_stops_are_checked_and_old_ones_skipped(repo):
    draw = repo / "wiki" / "draws" / "m" / "old.json"
    draw.parent.mkdir(parents=True)
    draw.write_text("{}")
    _commit()
    report = check_registry(base_ref="main")
    assert report.ok and report.draws == 0
    new_draw = draw.with_name("new.json")
    new_draw.write_text("{}")
    stop = repo / "wiki" / "stops" / "m" / "new.json"
    stop.parent.mkdir(parents=True)
    stop.write_text("{}")
    text = messages(check_registry(base_ref="main"))
    assert "invalid draw record" in text and "invalid stop record" in text


def test_cli_names_the_scope_and_explains_a_missing_ref(repo):
    from click.testing import CliRunner

    from openinterpretability.cli import cli

    result = CliRunner().invoke(cli, ["check", "--base-ref", "main"])
    assert result.exit_code == 0 and "changed since main" in result.output
    result = CliRunner().invoke(cli, ["check", "--base-ref", "origin/nope"])
    assert result.exit_code != 0 and "can't diff against origin/nope" in result.output
    assert "Traceback" not in result.output


def _commit_all(message):
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", message], check=True)


def test_a_new_signature_must_verify_against_the_base_signers(repo):
    sig = page_of(repo).with_suffix(".json.sig")
    sig.write_text("-----BEGIN SSH SIGNATURE-----\nbogus\n-----END SSH SIGNATURE-----\n")
    _commit_all("sign")
    assert "not a valid signature" in messages(check_registry(base_ref="main~1"))


@pytest.mark.parametrize("change", ["modify", "delete"])
def test_record_signatures_are_write_once(repo, change):
    sig = page_of(repo).with_suffix(".json.sig")
    sig.write_text("one\n")
    _commit_all("sign")
    if change == "modify":
        sig.write_text("two\n")
    else:
        sig.unlink()
    _commit_all(change)
    assert "record signatures are write-once" in messages(check_registry(base_ref="main~1"))


def _swap_for_link(path, repo):
    """Replace ``path`` with a symbolic link to a changed copy in ``wiki/notes``."""
    copy = repo / "wiki" / "notes" / (path.name + ".txt")
    copy.parent.mkdir(exist_ok=True)
    copy.write_text("changed\n" + path.read_text())
    path.unlink()
    path.symlink_to(copy.resolve())


@pytest.mark.parametrize("suffix", [".json", ".md"])
def test_a_type_change_to_an_archived_file_is_an_edit(repo, suffix):
    _swap_for_link(page_of(repo).with_suffix(suffix), repo)
    _commit_all("swap")
    status = subprocess.run(
        ["git", "diff", "--name-status", "main~1"], check=True, capture_output=True, text=True
    ).stdout
    assert "T\twiki/" in status
    found = messages(check_registry(base_ref="main~1"))
    assert "not symbolic links" in found
    assert "write-once" in found


def test_the_full_check_rejects_symbolic_links(repo):
    _swap_for_link(page_of(repo).with_suffix(".json"), repo)
    assert "not symbolic links" in messages(check_registry())


def test_changed_records_include_type_changes(repo):
    from openinterpretability.checking.checks import changed_records

    record = page_of(repo).with_suffix(".json")
    _swap_for_link(record, repo)
    _commit_all("swap")
    assert changed_records(Path("wiki"), "main~1") == [record.relative_to(repo)]


def test_a_wiki_without_a_folder_has_no_links_to_check(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = check_registry(tmp_path / "no-wiki")
    assert report.ok and report.records == 0


def _draw(selection="random", **kw):
    from datetime import UTC, datetime

    from openinterpretability.core.analysis.draws import ChosenStop, UnauditableDraw
    from openinterpretability.core.schemas import ExperimentProvenance, NeuronIdentifier

    provenance = ExperimentProvenance(dtype="float32", corpus="c", n_snippets=1,
                                      tokens_scanned=1, selection=selection,
                                      harness_version="test")  # fmt: skip
    kind = ChosenStop if kw.pop("stop", False) else UnauditableDraw
    return kind(identifier=NeuronIdentifier(model_name="m/a", layer=0, neuron_idx=1,
                                            pole="positive"),
                outcome="dead", provenance=provenance,
                timestamp=datetime(2026, 11, 2, 12, tzinfo=UTC), **kw)  # fmt: skip


def test_a_chosen_draw_and_a_misplaced_draw_are_reported(repo):
    path = repo / "wiki" / "draws" / "m" / "x.json"
    path.parent.mkdir(parents=True)
    path.write_text(_draw(selection="manual").model_dump_json())
    text = messages(check_registry())
    assert "only random draws are recorded" in text
    assert "draw record belongs at wiki/draws/m--a/L0/N1-positive/20261102T120000Z.json" in text


def test_a_random_stop_and_a_misplaced_stop_are_reported(repo):
    path = repo / "wiki" / "stops" / "m" / "x.json"
    path.parent.mkdir(parents=True)
    path.write_text(_draw(stop=True).model_dump_json())
    path.with_suffix(".md").write_text("page\n")
    text = messages(check_registry())
    assert "a random draw belongs in wiki/draws/" in text
    assert "stop record belongs at wiki/stops/" in text
    assert "stop record has no page" not in text


def test_an_invalid_ledger_entry_is_reported(repo):
    path = repo / "wiki" / "ledger" / "20261102" / "x.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    report = check_registry()
    assert report.ledger == 1 and "invalid ledger entry" in messages(report)


def test_a_page_whose_front_matter_does_not_parse_has_none(repo):
    page = page_of(repo).with_name("20200101T000000Z.md")
    page.write_text("---\nslug: {not json\n---\n")
    text = messages(check_registry())
    assert "experiment page has no valid front matter" in text


def test_a_new_signature_by_a_key_outside_its_window_is_left_to_reproduce(repo):
    from openinterpretability.checking.signing import sign_record
    from tests.test_signing import keypair, signer_line

    key = keypair(repo.parent, "expired")
    Path(".github").mkdir()
    Path(".github/allowed_signers").write_text(signer_line("will", key, 'valid-before="20200101Z"'))
    _commit("signers")
    subprocess.run(["git", "checkout", "-qb", "signed"], check=True)
    sign_record(page_of(repo).with_suffix(".json"), key)
    _commit("sign")
    report = check_registry(base_ref="main")
    assert report.ok, messages(report)


WIRING = {"method": "activations", "upstream_neurons": [], "downstream_neurons": [], "prompts": 1}


def _listed_record(repo, fields=("verdict.wiring",)):
    """Return the record, listed for the #8790 rewrite on main."""
    from openinterpretability.checking.gradient_rewrite import LIST

    archived = page_of(repo).with_suffix(".json")
    row = {"record": archived.relative_to(repo).as_posix(), "fields": list(fields)}
    LIST.parent.mkdir(parents=True, exist_ok=True)
    LIST.write_text(json.dumps(row) + "\n")
    _commit_all("list")
    return archived


def _set_field(path, field, value):
    data = json.loads(path.read_text())
    parent, name = field.split(".")
    data[parent][name] = value
    path.write_text(json.dumps(data) + "\n")


def test_a_listed_unsigned_record_stays_write_once(repo):
    """The #8790 rewrite is over, so a change to a listed field is an edit too."""
    archived = _listed_record(repo)
    _set_field(archived, "verdict.wiring", WIRING)
    _commit_all("change a listed field")
    assert "archived experiment records are write-once" in messages(
        check_registry(base_ref="main~1")
    )


def test_a_listed_record_signed_again_stays_write_once(repo):
    from openinterpretability.checking.signing import sign_record
    from tests.test_signing import keypair, signer_line

    key = keypair(repo.parent, "trusted")
    Path(".github").mkdir()
    Path(".github/allowed_signers").write_text(signer_line("will", key))
    archived = _listed_record(repo)
    sign_record(archived, key)
    _commit_all("sign")
    _set_field(archived, "verdict.wiring", WIRING)
    sign_record(archived, key)
    _commit_all("change a listed field and sign again")
    text = messages(check_registry(base_ref="main~1"))
    assert "archived experiment records are write-once" in text
    assert "record signatures are write-once" in text


def test_changed_records_keep_a_listed_record(repo):
    """``reproduce`` runs a changed record even when the #8790 list names it."""
    from openinterpretability.checking.checks import changed_records

    archived = _listed_record(repo)
    _set_field(archived, "verdict.wiring", WIRING)
    _commit_all("change a listed field")
    assert changed_records(Path("wiki"), "main~1") == [archived.relative_to(repo)]


def test_an_unexpected_file_in_experiments_is_reported(repo):
    old = repo / "wiki" / "experiments" / "old.txt"
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_text("old\n")
    _commit_all("pre-existing unexpected file")
    extra = repo / "wiki" / "experiments" / "notes.txt"
    extra.write_text("extra\n")
    report = check_registry(base_ref="HEAD")
    assert [(p.path, p.message) for p in report.problems] == [
        (extra.relative_to(repo), "unexpected file in wiki/experiments/")
    ]


def test_a_priority_list_change_alone_keeps_the_check_to_changed_records():
    from openinterpretability.checking.checks_helpers import _scope

    wiki = Path("wiki")
    record = wiki / "experiments" / "m" / "L0" / "N1-positive" / "r.md"
    priority = Path("priorities") / "m" / "L0" / "N1-positive.json"
    assert _scope([("M", record), ("D", priority)], wiki) == {record, record.with_suffix(".json")}
    assert _scope([("A", priority)], wiki) == set()  # #12767
    assert _scope([("D", record)], wiki) == set()  # a deleted record has nothing to read
    assert _scope([("M", Path("openinterpretability") / "x.py"), ("A", priority)], wiki) is None
