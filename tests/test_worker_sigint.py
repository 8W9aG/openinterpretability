"""An xdist worker's cleanup is not stopped by execnet's SIGINT (#14218).

The controller closes a worker's gateway. Then execnet waits 5 s for the worker's code to
end. After that, it sends the worker a SIGINT. A slow cleanup got a ``KeyboardInterrupt``.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# A conftest with the suite's own pytest_sessionfinish, and a cleanup that takes 7 s. The
# cleanup writes "finished" when it ends, or "interrupted" when a KeyboardInterrupt stops it.
CONFTEST = """\
import os, time
from tests.conftest import pytest_sessionfinish

def pytest_unconfigure(config):
    if not hasattr(config, "workerinput"):
        return
    start = time.monotonic()
    try:
        while time.monotonic() - start < 7:
            time.sleep(0.05)
    except KeyboardInterrupt:
        open({out!r}, "w").write("interrupted")
        raise
    open({out!r}, "w").write("finished")
"""


def test_a_slow_worker_cleanup_finishes_after_the_controller_closes_it(tmp_path):
    out = tmp_path / "cleanup.txt"
    run = tmp_path / "run"
    run.mkdir()
    (run / "conftest.py").write_text(CONFTEST.format(out=str(out)))
    (run / "test_one.py").write_text("def test_one():\n    pass\n")
    (run / "pytest.ini").write_text("[pytest]\n")
    drop = ("LABINACAN_TEMP_CHECK", "PYTEST_ADDOPTS")  # the outer run's own settings
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env["PYTHONPATH"] = str(ROOT)
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-n", "1", "-q", "-p", "no:cacheprovider", "test_one.py"],
        cwd=run, env=env, capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    assert out.read_text() == "finished", done.stdout + done.stderr
    assert "KeyboardInterrupt" not in done.stdout + done.stderr
