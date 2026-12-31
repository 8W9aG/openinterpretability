"""Signed records skip reproduction, but only for keys trusted on the base branch."""

import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest
from click.testing import CliRunner

from openinterpretability.checking.signing import (
    SignatureError,
    SignatureOutsideWindow,
    landing_times,
    needs_reproduction,
    sign_record,
    signature_path,
    verify_record,
    without_windows,
)
from openinterpretability.cli import cli


def keypair(tmp_path: Path, name: str) -> Path:
    key = tmp_path / name
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", str(key)], check=True
    )
    return key


def signer_line(principal: str, key: Path, window: str = "") -> str:
    options = (
        f'{window},namespaces="openinterp-record"' if window else 'namespaces="openinterp-record"'
    )
    return f"{principal} {options} {key.with_suffix('.pub').read_text()}"


@pytest.fixture
def keys(tmp_path):
    return keypair(tmp_path, "maintainer"), keypair(tmp_path, "stranger")


def test_sign_and_verify(tmp_path, keys):
    maintainer, stranger = keys
    record = tmp_path / "r.json"
    record.write_text('{"x": 1}')
    assert verify_record(record, signer_line("will", maintainer)) is None  # unsigned

    assert sign_record(record, maintainer) == signature_path(record)
    assert verify_record(record, signer_line("will", maintainer)) == "will"
    with pytest.raises(SignatureError, match="not in the allowed signers"):
        verify_record(record, signer_line("other", stranger))

    record.write_text('{"x": 2}')  # edited after signing
    with pytest.raises(SignatureError, match="not a valid signature"):
        verify_record(record, signer_line("will", maintainer))


def test_a_key_vouches_only_inside_its_validity_window(tmp_path, keys):
    maintainer, _ = keys
    record = tmp_path / "r.json"
    record.write_text('{"x": 1}')
    sign_record(record, maintainer)
    window = 'valid-after="20261001Z",valid-before="20261105120000Z"'
    signers = signer_line("will", maintainer, window)
    inside = datetime(2026, 11, 5, 11, 59, tzinfo=UTC)
    assert verify_record(record, signers, inside) == "will"
    for outside in (datetime(2026, 9, 30, tzinfo=UTC), datetime(2026, 11, 5, 12, 1, tzinfo=UTC)):
        with pytest.raises(SignatureOutsideWindow, match="signed by will"):
            verify_record(record, signers, outside)
    with pytest.raises(SignatureOutsideWindow, match="not valid now"):
        verify_record(record, signers)  # the window closed before today

    record.write_text('{"x": 2}')  # a bad signature is not excused by the window
    with pytest.raises(SignatureError, match="not a valid signature"):
        verify_record(record, signers, datetime(2026, 12, 1, tzinfo=UTC))


def test_without_windows_keeps_every_other_option():
    options = 'valid-after="20261001Z",namespaces="openinterp-record",valid-before=20261105Z'
    line = f"will {options} ssh-ed25519 AAAA c"
    assert without_windows(line) == 'will namespaces="openinterp-record" ssh-ed25519 AAAA c\n'


def test_reproduce_skips_signed_records_without_loading(tmp_path, monkeypatch, keys):
    maintainer, _ = keys
    monkeypatch.setattr(
        "openinterpretability.cli._load_runner", lambda *a, **k: pytest.fail("loaded")
    )
    signers = tmp_path / "allowed_signers"
    signers.write_text(signer_line("will", maintainer))
    record = tmp_path / "r.json"
    record.write_text("{}")  # not even a valid record: the signature vouches for it
    sign_record(record, maintainer)
    result = CliRunner().invoke(cli, ["reproduce", str(record), "--allowed-signers", str(signers)])
    assert result.exit_code == 0, result.output
    assert "SIGNED by will (reproduction skipped)" in result.output
    assert "1 signed (reproduction skipped). 0/0 record(s) reproduced." in result.output


def test_branch_cannot_trust_its_own_key(tmp_path, monkeypatch, keys):
    maintainer, stranger = keys

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "openinterpretability.cli._load_runner", lambda *a, **k: pytest.fail("loaded")
    )
    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    signers = Path(".github/allowed_signers")
    signers.parent.mkdir()
    signers.write_text(signer_line("will", maintainer))
    git("add", ".github")
    git("commit", "-q", "-m", "base")
    git("switch", "-q", "-c", "pr")
    record = Path("wiki/experiments/m/r.json")
    record.parent.mkdir(parents=True)
    record.write_text("{}")
    sign_record(record, stranger)
    signers.write_text(signers.read_text() + signer_line("mallory", stranger))
    git("add", "-A")
    git("commit", "-q", "-m", "self-signed")

    result = CliRunner().invoke(cli, ["reproduce", "--base-ref", "main"])
    assert result.exit_code == 1 and "not in the allowed signers" in result.output
    # Without --base-ref the branch's own file would trust it; CI always passes one.
    assert CliRunner().invoke(cli, ["reproduce", str(record)]).exit_code == 0


def git_repo(path: Path):
    def git(*args, when="2026-11-01T00:00:00Z"):
        env = {"GIT_COMMITTER_DATE": when, "GIT_AUTHOR_DATE": when, "PATH": os.environ["PATH"]}
        subprocess.run(["git", *args], cwd=path, check=True, capture_output=True, env=env)

    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    return git


def test_signatures_are_checked_when_they_landed(tmp_path, monkeypatch, keys):
    maintainer, _ = keys
    monkeypatch.chdir(tmp_path)
    git = git_repo(tmp_path)
    window = 'valid-before="20261105Z"'  # revoked: exposed from 5 November
    signers = Path("allowed_signers")
    signers.write_text(signer_line("will", maintainer, window))
    old, late, unmerged = (Path(f"wiki/experiments/m/{n}.json") for n in ("old", "late", "new"))
    old.parent.mkdir(parents=True)
    for path in (old, late, unmerged):
        path.write_text(f'{{"r": "{path.stem}"}}')
    sign_record(old, maintainer)
    git("add", "allowed_signers", "wiki/experiments/m/old.json", "wiki/experiments/m/old.json.sig")
    git("commit", "-q", "-m", "old")
    late.unlink()  # the record lands first, its signature only after the key leaked
    git("commit", "-q", "--allow-empty", "-m", "nothing")
    late.write_text('{"r": "late"}')
    git("add", "wiki/experiments/m/late.json")
    git("commit", "-q", "-m", "late record", when="2026-11-02T00:00:00Z")
    sign_record(late, maintainer)
    git("add", "wiki/experiments/m/late.json.sig")
    git("commit", "-q", "-m", "late signature", when="2026-11-06T00:00:00Z")
    sign_record(unmerged, maintainer)

    landed = landing_times()
    assert landed[old.resolve()] == datetime(2026, 11, 1, tzinfo=UTC)
    assert landed[late.resolve()] == datetime(2026, 11, 6, tzinfo=UTC)  # its .sig's time
    assert unmerged.resolve() not in landed

    args = ["signatures", "--allowed-signers", str(signers), "--wiki-dir", "wiki"]
    result = CliRunner().invoke(cli, [*args, "--paths-only"])
    assert result.exit_code == 0, result.output
    assert result.output.split() == [str(late), str(unmerged)]
    result = CliRunner().invoke(cli, args)
    assert "landed 2026-11-06 00:00Z" in result.output and "not landed" in result.output
    assert "2 of 3 signed record(s) not trusted." in result.output


def test_sign_command_explains_how_to_trust_a_new_key(tmp_path, keys):
    maintainer, _ = keys
    record = tmp_path / "wiki" / "experiments" / "m" / "r.json"
    record.parent.mkdir(parents=True)
    record.write_text("{}")
    signers = tmp_path / "allowed_signers"
    signers.write_text("# empty\n")
    args = ["sign", str(record), "--key", str(maintainer), "--allowed-signers", str(signers)]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 1
    assert f'namespaces=\\"openinterp-record\\" $(cat {maintainer}.pub)' in result.output

    signers.write_text(signer_line("will", maintainer))
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0 and "Signed" in result.output and "as will" in result.output


@pytest.fixture
def auto_signing(tmp_path, monkeypatch, keys):
    maintainer, _ = keys
    monkeypatch.setenv("OPENINTERPRETABILITY_AUTO_SIGN", "1")
    monkeypatch.setenv("OPENINTERPRETABILITY_SIGNING_KEY", str(maintainer))
    monkeypatch.chdir(tmp_path)
    signers = Path(".github/allowed_signers")
    signers.parent.mkdir()
    signers.write_text(signer_line("will", maintainer))
    return signers


def test_new_experiments_are_signed_when_the_key_is_trusted(auto_signing, record, monkeypatch):
    from openinterpretability.builder.archive.wiki import archive_path
    from openinterpretability.cli import _write_wiki

    _write_wiki(record, Path("wiki"), kind="review")
    archived = archive_path(Path("wiki"), record)
    assert verify_record(archived, auto_signing.read_text()) == "will"


def test_backfilled_records_are_never_signed(auto_signing, record):
    from openinterpretability.builder.archive.wiki import archive_path
    from openinterpretability.cli import _write_wiki

    _write_wiki(record, Path("wiki"), kind="backfill")
    assert not signature_path(archive_path(Path("wiki"), record)).exists()


def test_an_expired_key_signs_nothing(auto_signing, keys, tmp_path):
    from openinterpretability.checking.signing import auto_sign

    auto_signing.write_text(signer_line("will", keys[0], 'valid-before="20200101Z"'))
    record = tmp_path / "r.json"
    record.write_text("{}")
    with pytest.raises(SignatureOutsideWindow):
        auto_sign(record)
    assert not signature_path(record).exists()


def test_an_old_ssh_keygen_is_named_not_mistaken_for_an_expired_key(
    auto_signing, tmp_path, monkeypatch
):
    """OpenSSH 8.9 cannot read times that end in "Z". Say so, and keep no signature."""
    import shutil

    from openinterpretability.checking.signing import auto_sign

    auto_signing.write_text(
        auto_signing.read_text().replace("will ", 'will valid-after="20200101Z",', 1)
    )
    real = shutil.which("ssh-keygen")
    old = tmp_path / "old-openssh" / "ssh-keygen"
    old.parent.mkdir()
    old.write_text(
        "#!/bin/sh\n"
        f'if [ "$2" = sign ]; then exec "{real}" "$@"; fi\n'
        """echo 'allowed_signers:1: bad options: invalid "valid-after" time' >&2\n"""
        "exit 255\n"
    )
    old.chmod(0o755)
    monkeypatch.setenv("PATH", f"{old.parent}{os.pathsep}{os.environ['PATH']}")
    record = tmp_path / "r.json"
    record.write_text("{}")
    with pytest.raises(SignatureError, match="too old") as raised:
        auto_sign(record)
    assert not isinstance(raised.value, SignatureOutsideWindow)
    assert not signature_path(record).exists()


@pytest.mark.parametrize("setting", ["untrusted", "disabled", "no key"])
def test_auto_sign_does_nothing_otherwise(auto_signing, keys, monkeypatch, setting, tmp_path):
    from openinterpretability.checking.signing import auto_sign

    record = tmp_path / "r.json"
    record.write_text("{}")
    if setting == "untrusted":
        monkeypatch.setenv("OPENINTERPRETABILITY_SIGNING_KEY", str(keys[1]))
    elif setting == "disabled":
        monkeypatch.setenv("OPENINTERPRETABILITY_AUTO_SIGN", "0")
    else:
        monkeypatch.setenv("OPENINTERPRETABILITY_SIGNING_KEY", str(tmp_path / "missing"))
    assert auto_sign(record) is None
    assert not signature_path(record).exists()


_ROOT = Path(__file__).parents[1]
_CHECKOUT = _ROOT.parent if _ROOT.name == "mutants" else _ROOT
GATE = _CHECKOUT / "openinterpretability" / "checking" / "signing.py"


def gate_records(tmp_path, monkeypatch, keys):
    """Experiment records: signed, unsigned, edited after signing, and signed by a stranger."""
    maintainer, stranger = keys
    monkeypatch.chdir(tmp_path)
    folder = Path("wiki/experiments/m")
    folder.mkdir(parents=True)
    paths = {n: folder / f"{n}.json" for n in ("signed", "unsigned", "edited", "stranger")}
    for name, path in paths.items():
        path.write_text(f'{{"r": "{name}"}}')
    for name in ("signed", "edited"):
        sign_record(paths[name], maintainer)
    sign_record(paths["stranger"], stranger)
    paths["edited"].write_text('{"r": "changed"}')
    return {n: str(p) for n, p in paths.items()}, signer_line("will", maintainer)


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["signed"], False),  # every record vouched for: the job is skipped
        (["unsigned"], True),
        (["edited"], True),  # a bad signature: reproduce reports FAILED
        (["stranger"], True),  # a key that the base branch doesn't list
        (["signed", "unsigned"], True),  # one record still needs a run
    ],
)
def test_the_ci_gate_skips_only_valid_signatures(tmp_path, monkeypatch, keys, names, expected):
    paths, signers = gate_records(tmp_path, monkeypatch, keys)
    assert needs_reproduction([paths[n] for n in names], signers, {}) is expected


def test_the_ci_gate_reproduces_outside_the_window_and_other_kinds(tmp_path, monkeypatch, keys):
    maintainer, _ = keys
    paths, _ = gate_records(tmp_path, monkeypatch, keys)
    closed = signer_line("will", maintainer, 'valid-before="20261105Z"')
    after = {Path(paths["signed"]).resolve(): datetime(2026, 11, 6, tzinfo=UTC)}
    assert needs_reproduction([paths["signed"]], closed, after)  # landed after revocation
    fix = Path("wiki/fixes/m/a/f.json")
    fix.parent.mkdir(parents=True)
    fix.write_text("{}")
    sign_record(fix, maintainer)
    signers = signer_line("will", maintainer)
    assert needs_reproduction([str(fix)], signers, {})  # only experiments and explanations skip


def test_the_ci_gate_fails_toward_reproducing(tmp_path, monkeypatch, keys):
    paths, signers = gate_records(tmp_path, monkeypatch, keys)

    def broken(*args):
        raise OSError("ssh-keygen not found")

    monkeypatch.setattr("openinterpretability.checking.signing.verify_record", broken)
    assert needs_reproduction([paths["signed"]], signers, {})


def test_the_ci_gate_runs_alone_from_the_base_branch(tmp_path, monkeypatch, keys):
    """``python3 -I signing.py gate`` needs no install and reads the base's signers."""
    maintainer, _ = keys
    paths, signers = gate_records(tmp_path, monkeypatch, keys)
    git = git_repo(tmp_path)
    Path(".github").mkdir()
    Path(".github/allowed_signers").write_text(signers)
    git("add", ".github/allowed_signers")
    git("commit", "-q", "-m", "base")

    def gate(*records):
        args = ["python3", "-I", str(GATE), "gate", "--base-ref", "main", *records]
        return subprocess.run(args, capture_output=True, text=True, cwd=tmp_path)

    assert gate(paths["signed"]).stdout.strip() == "false"
    assert gate(paths["signed"], paths["unsigned"]).stdout.strip() == "true"
    assert gate().returncode == 0  # no records: nothing to reproduce
    assert subprocess.run(["python3", "-I", str(GATE)], capture_output=True).returncode == 2


def test_the_default_key_is_the_new_name_without_an_old_key(tmp_path, monkeypatch):
    from openinterpretability.checking.signing import default_key, signing_key

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("OPENINTERPRETABILITY_SIGNING_KEY", raising=False)
    assert default_key() == Path("~/.ssh/openinterpretability_signing")
    assert signing_key() == tmp_path / ".ssh" / "openinterpretability_signing"


def test_the_gate_prints_whether_records_need_a_reproduction(tmp_path, monkeypatch, keys, capsys):
    from openinterpretability.checking.signing import _gate

    paths, signers = gate_records(tmp_path, monkeypatch, keys)
    git = git_repo(tmp_path)
    Path(".github").mkdir()
    Path(".github/allowed_signers").write_text(signers)
    git("add", ".github/allowed_signers")
    git("commit", "-q", "-m", "base")
    assert _gate(["gate", "--base-ref", "main", paths["signed"]]) == 0
    assert capsys.readouterr().out.strip() == "false"
    assert _gate(["gate", "--base-ref", "main", paths["unsigned"]]) == 0
    assert capsys.readouterr().out.strip() == "true"
    assert _gate(["verify"]) == 2
    assert "usage: signing.py gate" in capsys.readouterr().err


def test_the_gate_run_as_a_script_exits_with_its_code(monkeypatch, capsys):
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", ["signing.py"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(GATE), run_name="__main__")
    assert exit_info.value.code == 2
    assert "usage: signing.py gate" in capsys.readouterr().err


def test_signing_with_a_missing_key_names_the_failed_step(tmp_path):
    record = tmp_path / "r.json"
    record.write_text("{}")
    with pytest.raises(SignatureError, match="ssh-keygen sign failed"):
        sign_record(record, tmp_path / "no-such-key")
    assert not signature_path(record).exists()


def test_configure_git_signing_signs_commits_and_tags_in_a_worktree(tmp_path, monkeypatch, keys):
    from openinterpretability.checking.signing import ALLOWED_TAG_SIGNERS, configure_git_signing

    maintainer, _ = keys
    main = tmp_path / "main"
    main.mkdir()

    def git(cwd: Path, *args: str, check: bool = True):
        return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True,
                              check=check)  # fmt: skip

    git(main, "init", "-q", "-b", "main")
    git(main, "config", "user.name", "Tester")
    git(main, "config", "user.email", "tester@example.com")
    tag_signers = main / ALLOWED_TAG_SIGNERS
    tag_signers.parent.mkdir()
    pub = maintainer.with_suffix(".pub").read_text()
    tag_signers.write_text(f'will valid-after="20200101Z",namespaces="git" {pub}')
    git(main, "add", str(ALLOWED_TAG_SIGNERS))
    git(main, "commit", "-q", "-m", "init")

    worktree = tmp_path / "wt"
    git(main, "worktree", "add", "-q", "--detach", str(worktree), "main")
    monkeypatch.setenv("OPENINTERPRETABILITY_SIGNING_KEY", str(maintainer))
    monkeypatch.delenv("OPENINTERPRETABILITY_AUTO_SIGN", raising=False)

    assert configure_git_signing(worktree) == maintainer
    assert git(main, "config", "--get", "commit.gpgsign", check=False).returncode != 0
    assert git(worktree, "config", "--get", "extensions.worktreeConfig").stdout.strip() == "true"
    assert git(worktree, "config", "--get", "gpg.format").stdout.strip() == "ssh"
    assert git(worktree, "config", "--get", "user.signingkey").stdout.strip() == str(maintainer)
    assert git(worktree, "config", "--get", "commit.gpgsign").stdout.strip() == "true"
    assert git(worktree, "config", "--get", "tag.gpgsign").stdout.strip() == "true"
    expected_signers = str((worktree / ALLOWED_TAG_SIGNERS).resolve())
    assert git(worktree, "config", "--get", "gpg.ssh.allowedSignersFile").stdout.strip() == (
        expected_signers
    )
    # Canonical key spellings are written into the shared and worktree config files.
    shared_config = (main / ".git" / "config").read_text()
    assert "[extensions]" in shared_config and "worktreeConfig = true" in shared_config
    wt_git_dir = Path(git(worktree, "rev-parse", "--absolute-git-dir").stdout.strip())
    wt_config = (wt_git_dir / "config.worktree").read_text()
    for snippet in (
        "[gpg]",
        "format = ssh",
        "[user]",
        f"signingkey = {maintainer}",
        "[commit]",
        "[tag]",
        "gpgsign = true",
        f"allowedSignersFile = {expected_signers}",
    ):
        assert snippet in wt_config

    git(worktree, "commit", "-q", "--allow-empty", "-m", "signed")
    assert git(worktree, "log", "-1", "--format=%G?").stdout.strip() == "G"
    git(worktree, "tag", "-s", "v0.0.1", "-m", "release")
    verified = git(worktree, "tag", "-v", "v0.0.1")
    assert 'Good "git" signature for will' in verified.stderr


def test_auto_sign_skips_when_either_half_of_the_keypair_is_missing(tmp_path, monkeypatch, keys):
    from openinterpretability.checking.signing import auto_sign

    maintainer, _ = keys
    signers = tmp_path / "allowed_signers"
    signers.write_text(signer_line("will", maintainer))
    record = tmp_path / "r.json"
    record.write_text("{}")
    monkeypatch.delenv("OPENINTERPRETABILITY_AUTO_SIGN", raising=False)

    # Private key exists, public key missing.
    no_pub = tmp_path / "no_pub"
    no_pub.write_text("private")
    monkeypatch.setenv("OPENINTERPRETABILITY_SIGNING_KEY", str(no_pub))
    assert auto_sign(record, signers) is None

    # Public key exists, private key missing.
    no_priv = tmp_path / "no_priv"
    no_priv.with_name(no_priv.name + ".pub").write_text(maintainer.with_suffix(".pub").read_text())
    monkeypatch.setenv("OPENINTERPRETABILITY_SIGNING_KEY", str(no_priv))
    assert auto_sign(record, signers) is None

    # Matching uses the key blob (token 1), even when the comment in allowed_signers differs.
    key_type, blob = maintainer.with_suffix(".pub").read_text().split()[:2]
    signers.write_text(f'will namespaces="openinterp-record" {key_type} {blob} different-comment\n')
    monkeypatch.setenv("OPENINTERPRETABILITY_SIGNING_KEY", str(maintainer))
    assert auto_sign(record, signers) == "will"


def test_configure_git_signing_respects_disabled_missing_key_and_custom_signers(
    tmp_path, monkeypatch, keys
):
    from openinterpretability.checking.signing import configure_git_signing

    maintainer, _ = keys
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)

    monkeypatch.setenv("OPENINTERPRETABILITY_SIGNING_KEY", str(maintainer))
    for off in ("0", "false", "no", "FALSE"):
        monkeypatch.setenv("OPENINTERPRETABILITY_AUTO_SIGN", off)
        assert configure_git_signing(repo) is None
    assert (
        subprocess.run(
            ["git", "-C", str(repo), "config", "--get", "commit.gpgsign"],
            capture_output=True,
            text=True,
        ).returncode
        != 0
    )

    monkeypatch.setenv("OPENINTERPRETABILITY_AUTO_SIGN", "1")
    monkeypatch.setenv("OPENINTERPRETABILITY_SIGNING_KEY", str(tmp_path / "missing"))
    assert configure_git_signing(repo) is None
    monkeypatch.setenv("OPENINTERPRETABILITY_SIGNING_KEY", str(tmp_path))
    assert configure_git_signing(repo) is None  # a folder is not a key file

    # No allowed_tag_signers file: signing is still configured, without allowedSignersFile.
    monkeypatch.setenv("OPENINTERPRETABILITY_SIGNING_KEY", str(maintainer))
    assert configure_git_signing(repo) == maintainer
    assert (
        subprocess.run(
            ["git", "-C", str(repo), "config", "--get", "gpg.ssh.allowedSignersFile"],
            capture_output=True,
            text=True,
        ).returncode
        != 0
    )

    # An explicit relative allowed_tag_signers path is resolved to an absolute path.
    custom = tmp_path / "tags.signers"
    custom.write_text(f'will namespaces="git" {maintainer.with_suffix(".pub").read_text()}')
    monkeypatch.chdir(tmp_path)
    assert configure_git_signing(repo, Path("tags.signers")) == maintainer
    saved = subprocess.run(
        ["git", "-C", str(repo), "config", "--get", "gpg.ssh.allowedSignersFile"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert saved == str(custom.resolve())

    # A folder that is not a git repository fails loudly instead of silently returning the key.
    not_a_repo = tmp_path / "plain"
    not_a_repo.mkdir()
    with pytest.raises(subprocess.CalledProcessError):
        configure_git_signing(not_a_repo)


def test_the_tag_signers_file_is_separate_from_record_signers_and_matches_the_release_skill():
    from openinterpretability.checking.signing import ALLOWED_SIGNERS, ALLOWED_TAG_SIGNERS

    root = Path(__file__).resolve().parents[1]
    tag_file = root / ALLOWED_TAG_SIGNERS
    record_file = root / ALLOWED_SIGNERS
    assert tag_file.is_file()
    tag_lines = [
        line
        for line in tag_file.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert tag_lines
    for line in tag_lines:
        assert 'namespaces="git"' in line
        assert "openinterp-record" not in line
    record_keys = {
        line.split()[3]
        for line in record_file.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    tag_keys = {line.split()[3] for line in tag_lines}
    assert tag_keys == record_keys
    skill = (root / ".claude/skills/release/SKILL.md").read_text()
    assert f"gpg.ssh.allowedSignersFile={ALLOWED_TAG_SIGNERS.as_posix()}" in skill
    assert "git tag -s " in skill
    assert "tag -v " in skill
