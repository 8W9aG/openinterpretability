"""`make install`'s dsh step and its list of loop harnesses (#15866)."""

import hashlib
import os
import re
import subprocess
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NPM = """#!/bin/bash
[[ $1 == install && $2 == --prefix ]] || exit 9
mkdir -p "$3/node_modules/.bin"
printf '#!/bin/bash\\necho "dsh $*, node: $(command -v node)"\\n' >"$3/node_modules/.bin/dsh"
chmod +x "$3/node_modules/.bin/dsh"
"""


def _executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def machine(tmp_path):
    """A folder with a fake Node download, and a path that has no npm, node or dsh."""
    node = tmp_path / "src" / "node-v24"
    _executable(node / "bin/npm", NPM)
    _executable(node / "bin/node", "#!/bin/bash\n")
    archive = tmp_path / "node.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(node, arcname="node-v24")
    fake = tmp_path / "bin"
    # The arguments end with: -o <file> <url>.
    curl = f'#!/bin/bash\necho "${{@: -1}}" >>"{tmp_path}/urls"\ncp "{archive}" "${{@: -2:1}}"\n'
    _executable(fake / "curl", curl)
    _executable(fake / "uname", '#!/bin/bash\n[[ $1 == -s ]] && echo "$OS" || echo "$ARCH"\n')
    script = (ROOT / "scripts/install-dsh.sh").read_text()
    real_sum = hashlib.sha256(archive.read_bytes()).hexdigest()
    script, count = re.subn(r"sum=[0-9a-f]{64}", f"sum={real_sum}", script)
    assert count == 4
    (tmp_path / "install.sh").write_text(script)
    return tmp_path


def _run(machine: Path, script: Path | None = None, **env: str) -> subprocess.CompletedProcess:
    base = {"PATH": f"{machine / 'bin'}:/usr/bin:/bin", "OS": "Linux", "ARCH": "x86_64"}
    return subprocess.run(
        ["/bin/bash", str(script or machine / "install.sh")],
        cwd=machine,
        env={**base, **env},
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("system", "arch", "platform"),
    [
        ("Linux", "x86_64", "linux-x64"),
        ("Linux", "aarch64", "linux-arm64"),
        ("Darwin", "x86_64", "darwin-x64"),
        ("Darwin", "arm64", "darwin-arm64"),
    ],
)
def test_installs_without_npm(machine, system, arch, platform):
    out = _run(machine, OS=system, ARCH=arch)
    assert out.returncode == 0, out.stderr
    url = f"https://nodejs.org/dist/v24.24.0/node-v24.24.0-{platform}.tar.gz"
    assert (machine / "urls").read_text().split() == [url]
    dsh = machine / ".venv/dsh/dsh"
    ran = subprocess.run([dsh, "headless"], capture_output=True, text=True, check=True).stdout
    assert ran == f"dsh headless, node: {machine}/.venv/dsh/node/bin/node\n"
    assert not (machine / ".venv/dsh/node.tar.gz").exists()
    # A second run finds the installed dsh and downloads nothing.
    assert _run(machine).returncode == 0
    assert len((machine / "urls").read_text().split()) == 1


def test_a_wrong_checksum_installs_nothing(machine):
    out = _run(machine, ROOT / "scripts/install-dsh.sh")  # the real sums, a fake archive
    assert out.returncode == 1
    assert "does not match its checksum" in out.stderr
    assert not list((machine / ".venv/dsh/node").iterdir())
    assert not (machine / ".venv/dsh/node.tar.gz").exists()
    assert not (machine / ".venv/dsh/dsh").exists()


def test_an_unknown_platform_is_an_error(machine):
    out = _run(machine, OS="FreeBSD")
    assert out.returncode == 1
    assert "No Node v24.24.0 download for FreeBSD x86_64" in out.stderr
    assert not (machine / "urls").exists()


@pytest.mark.parametrize("env", [{"INSTALL_DSH": "0"}, {"DSH_BIN": "/bin/bash"}])
def test_skips_the_download(machine, env):
    assert _run(machine, **env).returncode == 0
    assert not (machine / "urls").exists()
    assert not (machine / ".venv").exists()


def test_lists_installed_and_missing_harnesses(machine):
    script = ROOT / "scripts/list-harnesses.sh"
    _executable(machine / "bin/agy", "#!/bin/bash\n")
    missing = {"CODEX_BIN": "/missing/codex", "CLAUDE_BIN": "/missing/claude"}
    out = _run(machine, script, **missing)
    assert out.returncode == 0, out.stderr
    rows = {line.split()[0]: line for line in out.stdout.splitlines() if line.startswith("  ")}
    assert list(rows) == ["dsh", "agy", "codex", "claude"]
    assert "missing.   Run: make install" in rows["dsh"]
    assert f"installed: {machine}/bin/agy" in rows["agy"]
    assert "https://chatgpt.com/codex/install.sh" in rows["codex"]
    assert "https://claude.ai/install.sh" in rows["claude"]
    _executable(machine / ".venv/dsh/dsh", "#!/bin/bash\n")
    assert f"installed: {machine}/.venv/dsh/dsh" in _run(machine, script, **missing).stdout
    chosen = _run(machine, script, DSH_BIN="/bin/bash", **missing).stdout
    assert "dsh     installed: /bin/bash" in chosen


def test_make_install_syncs_before_dsh():
    """`uv sync` refuses a .venv that holds only dsh, so the sync comes first."""
    env = {k: v for k, v in os.environ.items() if k not in ("MAKEFLAGS", "MAKELEVEL")}
    out = subprocess.run(
        ["make", "-n", "install"], cwd=ROOT, env=env, capture_output=True, text=True, check=True
    ).stdout
    steps = [
        out.index(s) for s in ("uv sync", "scripts/install-dsh.sh", "scripts/list-harnesses.sh")
    ]
    assert steps == sorted(steps)
