"""A rate-limited evidence download waits, and a missing blob is a clear problem (#14877)."""

import http.server
import json
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest
import yaml
from click.testing import CliRunner

from openinterpretability.builder.archive.wiki import archive_record
from openinterpretability.checking import checks_helpers
from openinterpretability.checking.checks import CheckReport, check_registry
from openinterpretability.cli import cli
from openinterpretability.core.records import evidence
from openinterpretability.core.runtime import hub_download
from openinterpretability.core.schemas import AuditRecord
from openinterpretability.patches import tensors

DATA = b"[1]"
SHA = evidence.sha256(DATA)
CI = Path(__file__).parents[1] / ".github" / "workflows" / "ci.yml"


def _refused():
    """The error that ``hf_hub_download`` raises for a 429: the response is on its cause."""
    cause = OSError("429 Client Error")
    cause.response = SimpleNamespace(status_code=429)
    error = FileNotFoundError("An error happened while trying to locate the file on the Hub")
    error.__cause__ = cause
    return error


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A stand-in dataset that refuses the first ``refusals`` downloads, with no real wait."""
    blob = tmp_path / "blob"
    blob.write_bytes(DATA)
    state = SimpleNamespace(refusals=0, asked=[], waits=[])

    def download(repo, name, repo_type):
        state.asked.append(name)
        if len(state.asked) <= state.refusals:
            raise _refused()
        return str(blob)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(hub_download.time, "sleep", state.waits.append)
    monkeypatch.setattr(hub_download, "PATIENCE", 600.0)
    monkeypatch.setattr(hub_download, "_WAITED", {"seconds": 0.0})
    return state


def test_a_rate_limit_of_a_few_minutes_is_waited_out(hub, tmp_path, capsys):
    hub.refusals = 5
    assert evidence.get(SHA, tmp_path / "store") == DATA
    assert hub.waits == [60.0] * 5
    assert hub.asked == [evidence.blob_name(SHA)] * 6
    line = f"Hugging Face rate limit: trying {evidence.blob_name(SHA)} again in 60 s\n"
    assert capsys.readouterr().err == line * 5


def test_a_download_that_works_restores_the_patience(hub):
    hub.refusals = 10  # exactly PATIENCE of waits
    assert hub_download.download("a") == DATA
    assert hub_download._WAITED == {"seconds": 0.0}
    hub.refusals = len(hub.asked) + 10
    assert hub_download.download("b") == DATA


def test_a_limit_that_does_not_end_costs_the_wait_once(hub, tmp_path):
    hub.refusals = 10**6
    with pytest.raises(evidence.EvidenceRateLimited) as caught:
        evidence.get(SHA, tmp_path / "store")
    assert str(caught.value) == (
        f"Hugging Face still refuses {evidence.blob_name(SHA)} of {evidence.EVIDENCE_REPO} with"
        " HTTP 429 (too many requests) after 600 s of waits: run the command again later, or"
        " set HF_TOKEN for a higher limit"
    )
    assert hub.waits == [60.0] * 10
    with pytest.raises(evidence.EvidenceRateLimited):
        evidence.get(SHA, tmp_path / "store")
    assert len(hub.waits) == 10  # the second blob fails with no wait


def test_a_rate_limited_blob_can_still_come_from_a_branch(hub, tmp_path, monkeypatch):
    hub.refusals = 10**6
    monkeypatch.setattr(evidence, "_from_branches", lambda sha, root: DATA)
    assert evidence.get(SHA, tmp_path / "store") == DATA


def test_another_error_is_not_waited_for(hub, monkeypatch):
    def absent(*args, **kwargs):
        error = OSError("404 Client Error")
        error.response = SimpleNamespace(status_code=404)
        raise error

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", absent)
    with pytest.raises(OSError, match="404"):
        hub_download.download("a")
    assert evidence._fetch(SHA) is None
    assert hub.waits == []


def test_a_patch_tensor_waits_too(hub):
    hub.refusals = 2
    assert tensors._remote(SHA) == DATA
    assert hub.waits == [60.0, 60.0]


def test_the_hub_library_hides_a_429_where_the_code_looks(tmp_path, monkeypatch):
    # The real hf_hub_download against a local server, so that a new huggingface_hub that
    # reports a 429 in another way fails here.
    class Busy(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):  # noqa: N802, the name that http.server calls
            self.send_response(429)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Busy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(hub_download.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)
    try:
        with pytest.raises(Exception) as caught:
            huggingface_hub.hf_hub_download(
                "a/b", "c.json", repo_type="dataset", cache_dir=tmp_path,
                endpoint=f"http://127.0.0.1:{server.server_port}",
            )  # fmt: skip
    finally:
        server.shutdown()
        server.server_close()
    assert hub_download.is_rate_limited(caught.value)


@pytest.fixture
def slim_wiki(tmp_path, monkeypatch, record):
    """A registry with one slim record whose blobs are gone from the local store."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(evidence.OFFLOAD_ENV, "1")
    path = archive_record(record, Path("wiki"))
    assert evidence.REF_KEY in json.loads(path.read_text())["submission"]["top_examples"]
    shutil.rmtree(evidence.store_dir())
    return path


def test_check_names_the_record_whose_blob_is_missing(slim_wiki, monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setattr(evidence, "_fetch", lambda sha: None)
    result = CliRunner().invoke(cli, ["check"])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert f"error: {slim_wiki}: evidence blob " in result.output
    assert evidence.RECOVER in result.output
    assert "invalid experiment record" not in result.output


def test_check_stops_with_a_message_when_the_rate_limit_does_not_end(slim_wiki, hub):
    hub.refusals = 10**6
    with pytest.raises(evidence.EvidenceRateLimited):
        check_registry()
    result = CliRunner().invoke(cli, ["check"])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert "Error: the check did not finish. Hugging Face still refuses" in result.output


def test_a_bad_record_does_not_hide_the_problems_of_the_next(tmp_path, monkeypatch, record):
    monkeypatch.setattr(checks_helpers, "verdict_drift", lambda record: "the verdict drifted")
    wiki = tmp_path / "wiki"
    path = archive_record(record, wiki)
    path.with_suffix(".md").unlink(missing_ok=True)
    root = checks_helpers.experiments_dir(wiki)
    invalid, unjudged = root / "0.json", root / "1.json"  # both sort before the good record
    invalid.write_text("{}")
    unjudged.write_text(AuditRecord(submission=record.submission).model_dump_json())
    report = CheckReport()
    checks_helpers._check_records(wiki, report)
    assert report.records == 3
    assert [(p.path, p.message) for p in report.problems] == [
        (invalid, "invalid experiment record"),
        (unjudged, "experiment record has no verdict; run `open-interpretability verify` first"),
        (path, "the verdict drifted"),
        (path, "experiment record has no page; run `open-interpretability wiki`"),
    ]


def test_the_records_job_restores_the_published_blobs_before_the_check():
    steps = yaml.safe_load(CI.read_text())["jobs"]["experiments"]["steps"]
    uses = [str(step.get("uses", "")) for step in steps]
    restore = next(i for i, name in enumerate(uses) if name.startswith("actions/cache/restore@"))
    assert steps[restore]["with"]["restore-keys"] == "deploy-cache-"
    runs = [i for i, s in enumerate(steps) if "open-interpretability" in str(s.get("run"))]
    assert restore < min(runs)
    # The job runs the pull request's code, so it never saves a cache or holds a token.
    assert not any(name.startswith(("actions/cache@", "actions/cache/save@")) for name in uses)
    assert "secrets." not in str(steps)
