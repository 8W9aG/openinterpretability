"""Maintainer signatures on experiment records (`open-interpretability sign`).

A trusted signer can vouch for a record with their SSH key, so CI need not reproduce
it. The signature is a separate file, ``<id>.json.sig``, next to the write-once record.
``ssh-keygen -Y sign`` makes it in the ``openinterp-record`` namespace. It covers the
record's exact bytes, so editing the record invalidates it.

Signers are listed in ``.github/allowed_signers`` (OpenSSH format, one per line:
``<principal> namespaces="openinterp-record" <key type> <public key>``). CI reads that
file from the pull request's *base* branch, so a pull request can't add its own key.

Each key can have a validity window (``valid-after="YYYYMMDDZ"``, ``valid-before=...``).
A signature is checked at the time it landed on ``main`` (:func:`landing_times`), not at
the time of the check. So a key revoked with ``valid-before`` set to the start of its
exposure still vouches for what landed before that time. A signature that a listed key
made, but that landed outside the key's window, raises :class:`SignatureOutsideWindow`.
Then the record must be reproduced (``SECURITY.md``).

A signature doesn't change the verdict: the record still went through the review
protocol. It only says the signer vouches that the record is what it claims to be.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

NAMESPACE = "openinterp-record"
ALLOWED_SIGNERS = Path(".github/allowed_signers")
ALLOWED_TAG_SIGNERS = Path(".github/allowed_tag_signers")


def default_key() -> Path:
    """``~/.ssh/openinterpretability_signing``, or the old key file (:mod:`core.legacy_names`).

    Returns:
        The key's path.

    Examples:
        >>> default_key().parent.name
        '.ssh'
    """
    from openinterpretability.core.legacy_names import signing_key as fallback

    return fallback()


def signing_key() -> Path:
    """The signing key: ``$OPENINTERPRETABILITY_SIGNING_KEY``, else :func:`default_key`.

    Returns:
        The key's path.

    Examples:
        >>> getfixture("monkeypatch").setenv("OPENINTERPRETABILITY_SIGNING_KEY", "/k/key")
        >>> signing_key().as_posix()
        '/k/key'
    """
    return Path(os.environ.get("OPENINTERPRETABILITY_SIGNING_KEY") or default_key()).expanduser()


class SignatureError(Exception):
    """A signature exists but does not verify against the allowed signers."""


class SignatureOutsideWindow(SignatureError):
    """A listed key made the signature, but the check time is outside the key's window.

    The key is revoked or expired (``valid-before``), or not yet valid (``valid-after``).
    The signature then vouches for nothing, and the record must be reproduced.

    Args:
        principal: Signer principal whose key created the signature.
        at: Verification timestamp, or ``None`` for the current time.
    """

    def __init__(self, principal: str, at: datetime | None):
        self.principal = principal
        when = "now" if at is None else f"at {at:%Y-%m-%d %H:%M:%S} UTC"
        super().__init__(
            f"signed by {principal}, but that key is not valid {when} (outside its "
            "valid-after/valid-before window in the allowed signers)"
        )


def signature_path(record_path: Path) -> Path:
    """Where the signature of ``record_path`` goes: the same name plus ``.sig``.

    Args:
        record_path: Path to the signed record file.

    Returns:
        The signature's path.

    Examples:
        >>> signature_path(Path("a/r.json")).name
        'r.json.sig'
    """
    return record_path.with_name(record_path.name + ".sig")


def sign_record(record_path: Path, key: Path) -> Path:
    """Sign ``record_path`` with the private SSH ``key`` and return the signature's path.

    Args:
        record_path: Path to the record file to sign.
        key: Path to the private SSH signing key.

    Returns:
        The signature's path.
    """
    sig = signature_path(record_path)
    sig.unlink(missing_ok=True)  # ssh-keygen refuses to overwrite
    _ssh_keygen("-Y", "sign", "-f", str(key), "-n", NAMESPACE, str(record_path))
    return sig


def _auto_sign_disabled() -> bool:
    """Return whether ``OPENINTERPRETABILITY_AUTO_SIGN`` turns automatic signing off."""
    value = os.environ.get("OPENINTERPRETABILITY_AUTO_SIGN")
    return value is not None and value.lower() in {"0", "false", "no"}


def auto_sign(record_path: Path, allowed_signers: Path = ALLOWED_SIGNERS) -> str | None:
    """Sign a newly archived record if this machine holds a trusted signing key.

    It signs nothing when signing is off (``OPENINTERPRETABILITY_AUTO_SIGN=0``), when there is
    no key, or when the key isn't in ``allowed_signers``. CI would fail on that signature.

    Args:
        record_path: Path to the archived record file to sign.
        allowed_signers: Path to the OpenSSH allowed-signers file.

    Returns:
        The signer's principal, or ``None`` when it signed nothing.

    Examples:
        >>> getfixture("monkeypatch").setenv("OPENINTERPRETABILITY_AUTO_SIGN", "0")
        >>> auto_sign(getfixture("tmp_path") / "r.json") is None
        True
    """
    if _auto_sign_disabled():
        return None
    key = signing_key()
    public = key.with_name(key.name + ".pub")
    if not key.exists() or not public.exists() or not allowed_signers.exists():
        return None
    signers = allowed_signers.read_text(encoding="utf-8")  # pragma: no mutate, equivalent: utf-8
    pub_text = public.read_text(encoding="utf-8")  # pragma: no mutate, equivalent: utf-8
    if pub_text.split()[1] not in signers.split():
        return None
    sign_record(record_path, key)
    try:
        return verify_record(record_path, signers)
    except SignatureError:
        signature_path(record_path).unlink()  # for example an expired key: CI would not trust it
        raise


def sign_written(record_path: Path, say=None) -> str | None:
    """Auto-sign a record that this run wrote, and say what happened (#13618).

    It is :func:`auto_sign` for the records that are not experiments: explanation, fix
    and patch records. A failed signature is removed and reported, not raised. With no
    trusted key, it says how to sign the record later.

    Args:
        record_path: Path to the record file that this run wrote.
        say: Callable that prints one line. Default: ``click.echo`` to stderr.

    Returns:
        The signer's principal, or ``None`` when the record stays unsigned.

    Examples:
        >>> import os, tempfile
        >>> from unittest import mock
        >>> off = {"OPENINTERPRETABILITY_AUTO_SIGN": "0"}
        >>> with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, off):
        ...     sign_written(Path(d) / "r.json", say=print) is None
        Not signed: r.json. Sign it with `open-interpretability sign` and a trusted key.
        True
    """
    if say is None:
        import click

        def say(line: str) -> None:
            click.echo(line, err=True)

    try:
        signer = auto_sign(record_path)
    except SignatureError as exc:
        say(f"warning: could not sign {record_path}: {exc}")
        return None
    if signer is None:
        say(f"Not signed: {record_path.name}. Sign it with `open-interpretability sign` and "
            "a trusted key.")  # fmt: skip
        return None
    say(f"Signed as {signer}: {signature_path(record_path)}")
    return signer


def configure_git_signing(worktree: Path, allowed_tag_signers: Path | None = None) -> Path | None:
    """Configure SSH commit and tag signing for ``worktree`` when a signing key exists.

    Settings go in the worktree config (``--worktree``) so the main checkout stays
    unchanged.

    Args:
        worktree: The git worktree to configure.
        allowed_tag_signers: Allowed-signers file for verifying release tags. Defaults
            to ``worktree / ALLOWED_TAG_SIGNERS``.

    Returns:
        The configured signing key, or ``None`` when automatic signing is off
        (``OPENINTERPRETABILITY_AUTO_SIGN=0``) or the key file does not exist.


    """
    if _auto_sign_disabled():
        return None
    key = signing_key()
    if not key.is_file():
        return None
    signers = allowed_tag_signers or (worktree / ALLOWED_TAG_SIGNERS)
    settings = [
        ("gpg.format", "ssh"),
        ("user.signingkey", str(key)),
        ("commit.gpgsign", "true"),
        ("tag.gpgsign", "true"),
    ]
    if signers.is_file():
        settings.append(("gpg.ssh.allowedSignersFile", str(signers.resolve())))
    # Worktree-scoped settings require extensions.worktreeConfig in the shared git config.
    commands = [
        ["config", "extensions.worktreeConfig", "true"],
        *(["config", "--worktree", option, value] for option, value in settings),
    ]
    for command in commands:
        subprocess.run(["git", "-C", str(worktree), *command], check=True)
    return key


def verify_record(
    record_path: Path, allowed_signers: str, at: datetime | None = None
) -> str | None:
    """The principal who signed ``record_path``, or ``None`` if it has no signature.

    ``allowed_signers`` is the *content* of an allowed-signers file. ``at`` is the time to
    check each key's validity window at (default: now).

    Args:
        record_path: Path to the record file to verify.
        allowed_signers: Content of the OpenSSH allowed-signers file.
        at: Timestamp for checking key validity windows, or ``None`` for now.

    Returns:
        The principal, or ``None``.

    Raises:
        SignatureOutsideWindow: A listed key made the signature, but is not valid at ``at``.
        SignatureError: No allowed signer made the signature over these exact bytes.

    Examples:
        >>> verify_record(getfixture("tmp_path") / "r.json", allowed_signers="") is None
        True
    """
    sig = signature_path(record_path)
    if not sig.exists():
        return None
    principal, _ = _signed_by(record_path, allowed_signers, at)
    if principal:
        return principal
    principal, listed = _signed_by(record_path, without_windows(allowed_signers), None)
    if principal:
        raise SignatureOutsideWindow(principal, at)
    raise SignatureError(
        f"{sig.name} is not a valid signature of this record by an allowed signer"
        + ("" if listed else " (its key is not in the allowed signers)")
    )


def without_windows(allowed_signers: str) -> str:
    """``allowed_signers`` with every ``valid-after`` and ``valid-before`` option removed.

    Args:
        allowed_signers: Content of an OpenSSH allowed-signers file.

    Returns:
        The same lines without those options.

    Examples:
        >>> without_windows('me namespaces="n",valid-before="20260101Z" ssh-ed25519 AAAA')
        'me namespaces="n" ssh-ed25519 AAAA\\n'
    """
    window = re.compile(r'\bvalid-(?:after|before)=(?:"[^"]*"|[^,\s]*),?')
    lines = (window.sub("", line) for line in allowed_signers.splitlines())
    return "\n".join(re.sub(r",(?=\s)", "", line) for line in lines) + "\n"


# An older ssh-keygen writes this when it cannot read a time that ends in "Z" (UTC).
# OpenSSH 8.9 (Ubuntu 22.04) cannot read these times. OpenSSH 9.6 and 9.9 can.
_UNREADABLE_TIME = re.compile(r'invalid "(?:valid-after|valid-before|verify-time)"', re.I)


def _check_times_readable(stderr: str) -> None:
    """Raise :class:`SignatureError` if ``ssh-keygen`` could not read a validity time.

    If ``ssh-keygen`` cannot read a time, it ignores the signer line. Then a good
    signature looks like a signature from a key outside its window. This error says
    the true cause: the ``ssh-keygen`` on ``PATH`` is too old.

    Args:
        stderr: Standard error text from an ``ssh-keygen`` command.
    """
    match = _UNREADABLE_TIME.search(stderr)
    if match:
        raise SignatureError(
            f"ssh-keygen cannot read the times in the allowed signers ({match.group(0)} "
            'time). This ssh-keygen is too old to read times that end in "Z". '
            "OpenSSH 8.9 cannot read them. OpenSSH 9.6 and 9.9 can. Put a newer "
            "ssh-keygen first on PATH."
        )


def _signed_by(record_path: Path, allowed_signers: str, at: datetime | None):
    """(principal who signed at ``at`` or ``None``, whether any listed key matched).

    Args:
        record_path: Path to the record file to check.
        allowed_signers: Content of the OpenSSH allowed-signers file.
        at: Timestamp for checking key validity windows, or ``None`` for now.
    """
    sig = signature_path(record_path)
    when = [] if at is None else [f"-Overify-time={at.astimezone(UTC):%Y%m%d%H%M%S}Z"]
    with tempfile.NamedTemporaryFile("w", suffix=".allowed_signers", delete=False) as fh:
        fh.write(allowed_signers)
        signers = fh.name
    try:
        found = _ssh_keygen(
            "-Y", "find-principals", "-s", str(sig), "-f", signers, *when, check=False
        )
        _check_times_readable(found.stderr)
        principals = found.stdout.split()
        for principal in principals:
            with record_path.open("rb") as data:
                result = subprocess.run(
                    ["ssh-keygen", "-Y", "verify", "-f", signers, "-I", principal,
                     "-n", NAMESPACE, "-s", str(sig), *when],
                    stdin=data, capture_output=True, text=True,
                )  # fmt: skip
            _check_times_readable(result.stderr)
            if result.returncode == 0:
                return principal, True
    finally:
        Path(signers).unlink(missing_ok=True)
    return None, bool(principals)


def landing_times(ref: str = "HEAD") -> dict[Path, datetime]:
    """When each record's signature landed on ``ref``, by resolved path of the record.

    It also covers the errata file (``wiki/errata.jsonl``), which is signed the same way.

    Each time is a committer date. It comes from the newest commit on ``ref``'s first-parent
    history that added or changed the record or its ``.sig`` file. On ``main`` that is the merge
    time GitHub sets, which a pull request's author can't choose. A record not on ``ref``
    (e.g., one a pull request adds) is absent. It is checked at the current time. In a
    shallow clone the history is incomplete, so this returns nothing.

    Args:
        ref: Git ref whose first-parent history sets each record's landing time.

    Returns:
        Each record's landing time, keyed by its resolved path.
    """

    def git(*args: str) -> str:
        """Run a git command and return stripped standard output.

        Args:
            *args: Arguments for ``git``.
        """
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    root = git("rev-parse", "--show-toplevel")
    if not root or git("rev-parse", "--is-shallow-repository") != "false":
        return {}
    log = git(
        "-C", root, "log", "--first-parent", "--diff-filter=AMT", "--name-only",
        "--format=@%ct", ref, "--", "wiki",
    )  # fmt: skip
    times: dict[Path, datetime] = {}
    when = None
    for line in log.splitlines():
        if line.startswith("@"):
            when = datetime.fromtimestamp(int(line[1:]), UTC)
        elif line.endswith((".json", ".json.sig", ".jsonl", ".jsonl.sig")) and when is not None:
            record = (Path(root) / line.removesuffix(".sig")).resolve()
            times.setdefault(record, when)  # the log is newest first
    return times


def allowed_signers_text(path: Path = ALLOWED_SIGNERS, base_ref: str | None = None) -> str:
    """The allowed-signers file's content: from ``base_ref`` if given, else from disk.

    CI gives the pull request's base branch, so a pull request can't trust its own key.

    Args:
        path: Path to the allowed-signers file relative to the repository or disk.
        base_ref: Git ref to read the file from, or ``None`` to read from disk.

    Returns:
        The content. A missing file gives an empty string, which trusts no key.

    Examples:
        >>> allowed_signers_text(getfixture("tmp_path") / "missing")
        ''
    """
    if base_ref:
        shown = subprocess.run(
            ["git", "show", f"{base_ref}:{path.as_posix()}"], capture_output=True, text=True
        )
        return shown.stdout if shown.returncode == 0 else ""
    return path.read_text(encoding="utf-8") if path.exists() else ""


# The records whose valid signature lets ``reproduce`` skip them: experiment records, and
# explanation records since #13618. Other kinds are re-measured even when they are signed.
SKIPPABLE = ("wiki/experiments/", "wiki/explanations/")


def needs_reproduction(paths: list[str], allowed_signers: str, landed: dict) -> bool:
    """Whether CI must run the reproduce job for the changed records ``paths`` (#4669).

    It is False only when each record is an experiment or explanation record whose
    signature verifies at the time it landed (``landed``, from :func:`landing_times`). A
    missing, bad or out-of-window signature, another record kind or any error gives True.

    Args:
        paths: Changed file paths to check against signature rules.
        allowed_signers: Content of the OpenSSH allowed-signers file.
        landed: Map from resolved record paths to their landing timestamps.

    Returns:
        Whether at least one record must run again.

    Examples:
        >>> needs_reproduction(["wiki/fixes/r.json"], allowed_signers="", landed={})
        True
    """
    try:
        for name in paths:
            path = Path(name)
            if not path.as_posix().startswith(SKIPPABLE):
                return True
            if not verify_record(path, allowed_signers, landed.get(path.resolve())):
                return True
    except Exception:  # noqa: BLE001  # fail toward reproducing
        return True
    return False


def _gate(argv: list[str]) -> int:
    """``signing.py gate --base-ref REF FILE...``: print whether the records need a reproduction.

    CI runs this file from the base branch with ``python3 -I``. It imports only the standard
    library, so the job needs no install, and a pull request can't change its own gate.

    Args:
        argv: Command-line arguments after the script name.
    """
    if len(argv) < 3 or argv[:2] != ["gate", "--base-ref"]:
        print("usage: signing.py gate --base-ref REF FILE...", file=sys.stderr)
        return 2
    base_ref, paths = argv[2], argv[3:]
    signers = allowed_signers_text(ALLOWED_SIGNERS, base_ref)
    print(str(needs_reproduction(paths, signers, landing_times(base_ref))).lower())
    return 0


def _ssh_keygen(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run ``ssh-keygen`` with ``args`` and return the completed process.

    Args:
        *args: Arguments for ``ssh-keygen``.
        check: Raise :class:`SignatureError` on a non-zero exit code when true.
    """
    result = subprocess.run(["ssh-keygen", *args], capture_output=True, text=True)
    if check and result.returncode != 0:
        raise SignatureError(f"ssh-keygen {args[1]} failed: {result.stderr.strip()}")
    return result


if __name__ == "__main__":
    sys.exit(_gate(sys.argv[1:]))
