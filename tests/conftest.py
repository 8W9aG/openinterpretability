from __future__ import annotations

import faulthandler
import os
import re
import shutil
import signal
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from tests._toy_model import ToyModel

from openinterpretability.core.schemas import (
    ActivatingExample,
    AdversarialTestResult,
    AuditRecord,
    CausalMetrics,
    CounterfactualPair,
    Histogram,
    LookaheadProfile,
    NeuronAuditSubmission,
    NeuronIdentifier,
    VerificationVerdict,
)

# The tests never touch the machine's GPU unless asked (#8326). On a machine with a GPU,
# torch's optimizers create a CUDA context even for tensors on the CPU. (Adam.step asks for
# the current stream.) So each xdist worker took GPU memory. When other jobs had filled the
# GPU, tests failed with "CUDA error: out of memory". This runs before any test calls CUDA.
# A loop line's UTC stamp (openinterpretability/core/runtime/session_lines.py, TIME_FORMAT; #8850).
STAMP = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ ")


def unstamped(lines: list[str]) -> list[str]:
    """``lines`` with the stamp of each removed. Each line must have one stamp."""
    assert all(STAMP.match(line) for line in lines), lines
    return [STAMP.sub("", line) for line in lines]


TEST_GPU_ENV = "OPENINTERPRETABILITY_TEST_GPU"
if not os.environ.get(TEST_GPU_ENV):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

# A `uv run` in a test's subprocess never syncs the environment that the tests run in (#8556).
# CI installs CPU-only torch (scripts/ci-install.sh). A sync put back the locked torch while
# other xdist workers imported from the same .venv, and a worker crashed.
os.environ["UV_NO_SYNC"] = "1"

# Where each xdist worker writes faulthandler's stack dump (#6561). A worker's stderr is
# lost when it dies, so a crash that killed one left no trace. CI prints these on failure.
CRASH_LOGS = Path(__file__).parents[1] / "logs"


@pytest.hookimpl(trylast=True)  # after pytest's own faulthandler, which writes to stderr
def pytest_configure(config):
    """In an xdist worker, send faulthandler's dump to ``logs/faulthandler-<worker>.log``."""
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker:
        CRASH_LOGS.mkdir(exist_ok=True)
        # Append: xdist gives a replacement worker the dead one's name, so "w" erased its dump.
        config.crash_log = (CRASH_LOGS / f"faulthandler-{worker}.log").open("a")
        config.crash_log.write(f"== worker {worker}, pid {os.getpid()}\n")
        config.crash_log.flush()
        faulthandler.enable(file=config.crash_log, all_threads=True)


# The evidence blobs of the records in tests/fixtures, in the store's layout (#15510).
FIXTURE_EVIDENCE = Path(__file__).parent / "fixtures" / "evidence"

# `make test` sets this, with TMPDIR at a fresh private folder (labinacan.mk, #7550). The
# check needs that folder: a shared /tmp holds other processes' files.
TEMP_CHECK = "LABINACAN_TEMP_CHECK"


# What tools keep in the temporary folder by design, and no test's leak. These are
# pytest's base folders, torch's compile cache, uv's lock files, and a session marker that
# a tool on the machine writes.
TOOL_STATE = ("pytest-of-", "torchinductor_", "uv-", ".ses")


def temp_leftovers(folder: Path) -> list[str]:
    """The entries that a test run left in ``folder``, except tools' own (:data:`TOOL_STATE`).

    Args:
        folder: The run's temporary folder.

    Returns:
        Their names, sorted.
    """
    return sorted(p.name for p in folder.iterdir() if not p.name.startswith(TOOL_STATE))


def pytest_sessionfinish(session, exitstatus):  # noqa: ARG001 (pytest's hook signature)
    """Fail ``make test`` when the tests left a folder or file in the temporary folder.

    A test or doctest that calls ``tempfile.mkdtemp`` and never removes the folder filled a
    disk once (#7550). Use ``tmp_path`` (``getfixture("tmp_path")`` in a doctest) instead.
    Only the controller checks, after every xdist worker has finished.

    An xdist worker ignores SIGINT from here on (#14218). This hook runs before the worker
    tells the controller that it finished. Then the controller closes the worker's gateway,
    and execnet sends the worker a SIGINT if the worker's code still runs 5 s later. The
    worker's cleanup can take that long: pytest runs ``gc.collect()`` at unconfigure. The
    SIGINT then stopped the cleanup with a ``KeyboardInterrupt``. execnet still ends a worker
    that hangs, with ``os._exit()`` 10 s after the SIGINT.

    Args:
        session: The pytest session.
        exitstatus: Its status so far.
    """
    if hasattr(session.config, "workerinput"):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        return
    if os.environ.get(TEMP_CHECK) != "1":
        return
    left = temp_leftovers(Path(tempfile.gettempdir()))
    if left:
        session.config.temp_left = left
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


# How xdist reports a test whose worker process ended (``DSession.handle_crashitem``).
WORKER_CRASH = re.compile(r"worker '(\w+)' crashed while running ")


def crash_hint(test: str, report: str, logs: Path) -> str | None:
    """Say why a worker ended, from the stack dump that it left (#15395).

    pytest-timeout ends a worker with ``os._exit``, and xdist calls that a crash. So a slow
    test looked like a memory fault.

    Args:
        test: The failed test's node ID.
        report: The text of its report.
        logs: The folder of the workers' crash logs.

    Returns:
        One line that names the log, or None when the report is not a worker crash.
    """
    found = WORKER_CRASH.search(report)
    if found is None:
        return None
    worker = found[1]
    log = logs / f"faulthandler-{worker}.log"
    text = log.read_text(errors="replace") if log.is_file() else ""
    # The log keeps earlier runs, so read only what follows the test's last start.
    _, started, dump = text.rpartition(f"-- {test}\n")
    if started and dump.startswith("Timeout ("):
        return f"{test}: pytest-timeout ended {worker}, it did not crash. Stacks: {log}"
    return f"{test}: {worker} ended with no timeout. Look for a stack in {log}"


def pytest_terminal_summary(terminalreporter, config):
    """Name the entries that failed the run, near its last line (#9983), and explain crashes.

    The last line counts only tests, so it says "passed" when a leftover fails the run.
    pytest calls this after :func:`pytest_sessionfinish`.

    Args:
        terminalreporter: pytest's reporter, which writes the summary.
        config: The session's config, with ``temp_left`` when the tests left entries.
    """
    failed = terminalreporter.stats.get("failed", [])
    hints = [h for r in failed if (h := crash_hint(r.nodeid, str(r.longrepr), CRASH_LOGS))]
    if hints:
        terminalreporter.section("xdist workers that ended", red=True)
        for hint in hints:
            terminalreporter.write_line(hint)
    left = getattr(config, "temp_left", None)
    if left:
        terminalreporter.section("files left in the temporary folder", red=True)
        terminalreporter.write_line(
            f"FAILED: the tests left {len(left)} entries in {tempfile.gettempdir()} (#7550): "
            + ", ".join(left[:20])
        )


def timeout_of(node, config) -> float | None:
    """The seconds pytest-timeout gives ``node``: its own ``timeout`` marker, else the ini value.

    A test that sets its own limit must not get the dump at the ini's limit (#8956).
    """
    marker = node.get_closest_marker("timeout")
    if marker and marker.args:
        return float(marker.args[0])
    limit = config.getini("timeout")
    return float(limit) if limit else None


# Tests that run a child process on Apple's GPU (MPS) or Neural Engine (#13515). The test
# process only waits for the child. At a load of about 400, the child's cold import of torch
# and transformers took more than the ini timeout of 180 s. pytest-timeout then ended the
# xdist worker ("worker crashed", with no traceback). So these tests get their own pytest
# timeout, and the parent waits for the child 60 s less than that (#8956).
CHILD_TEST_SECONDS = 600
CHILD_SECONDS = CHILD_TEST_SECONDS - 60
# The xdist group of these tests. With `--dist loadgroup` (pyproject.toml), one worker runs
# all of them, one at a time. So two of them never share the GPU or the ANE.
ACCELERATOR_GROUP = "apple-accelerator"


def on_apple_accelerator(test):
    """Mark a test whose child runs on Apple's GPU or ANE: give it time, and run it alone.

    Args:
        test: The test function.

    Returns:
        The test, with a ``timeout`` of :data:`CHILD_TEST_SECONDS` and the
        :data:`ACCELERATOR_GROUP` xdist group.
    """
    return pytest.mark.xdist_group(ACCELERATOR_GROUP)(pytest.mark.timeout(CHILD_TEST_SECONDS)(test))


def child_env(tmp_path: Path) -> dict[str, str]:
    """The environment for a test's child process, with its temporary folder in ``tmp_path``.

    A child that is killed, or that ends itself with faulthandler's ``exit=True``, never runs
    its cleanup. coremltools' temporary ``.mlpackage`` then stayed in the run's temporary
    folder, and failed the run (#7550, #13515). In ``tmp_path``, pytest removes it.

    Args:
        tmp_path: The test's ``tmp_path``.

    Returns:
        A copy of ``os.environ``, with ``TMPDIR`` at a new folder in ``tmp_path``.
    """
    folder = tmp_path / "child-tmp"
    folder.mkdir(exist_ok=True)
    return {**os.environ, "TMPDIR": str(folder)}


@pytest.fixture(autouse=True)
def _dump_before_timeout(request):
    """Dump every stack to the worker's crash log 5 s before pytest-timeout ends the worker.

    pytest-timeout's thread method writes its dump to stderr, which a worker loses, and then
    exits the process. So a test that runs too long would leave no trace (#6561).
    """
    log = getattr(request.config, "crash_log", None)
    limit = timeout_of(request.node, request.config)
    if log is None or not limit:
        yield
        return
    log.write(f"-- {request.node.nodeid}\n")
    log.flush()
    faulthandler.dump_traceback_later(float(limit) - 5, file=log)
    yield
    faulthandler.cancel_dump_traceback_later()


VOCAB, D_MODEL, D_MLP, N_LAYERS = 16, 8, 12, 3
_LAZY_TORCH_EXPORTS = frozenset({"ToyMLP", "ToyBlock", "ToyModel"})


def __getattr__(name: str):
    """Import torch-backed toy models only when a test asks for them (#8092)."""
    if name in _LAZY_TORCH_EXPORTS:
        from tests import _toy_model

        return getattr(_toy_model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@pytest.fixture
def toy_model() -> ToyModel:
    import torch

    from tests._toy_model import ToyModel

    torch.manual_seed(0)
    return ToyModel().eval()


@pytest.fixture
def tiny_gpt2():
    """A randomly initialised GPT-2 built from config: real HF architecture, no download."""
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.set_num_threads(1)
    torch.manual_seed(0)
    config = GPT2Config(n_layer=2, n_embd=32, n_head=2, n_positions=64, vocab_size=VOCAB)
    return GPT2LMHeadModel(config).eval()


@pytest.fixture
def identifier() -> NeuronIdentifier:
    return NeuronIdentifier(
        model_name="Qwen/Qwen2.5-0.5B", layer=3, neuron_idx=117, pole="positive"
    )


@pytest.fixture
def submission(identifier) -> NeuronAuditSubmission:
    return NeuronAuditSubmission(
        identifier=identifier,
        natural_language_explanation="Fires on the closing quote of reported speech.",
        activating_tokens=['"', "'"],
        counterfactuals=[
            CounterfactualPair(
                base_prompt='"Hello," she said.',
                counterfactual_prompt="Hello, she said.",
                expected_delta=0.8,
                observed_delta=0.71,
            )
        ],
        lookahead=LookaheadProfile(
            is_lookahead=False, target_upcoming_tokens=[], kl_divergence=0.002
        ),
        submitting_agent_model="openai/gpt-test",
        max_activation=2.5,
        top_examples=[
            ActivatingExample(
                text='"Hi," he said.',
                tokens=['"', "Hi", ",", '"', " he", " said", "."],
                activations=[0.1, 0.0, 0.2, 2.5, 0.3, 0.0, 0.0],
                max_activation=2.5,
                max_token_index=3,
            )
        ],
        activation_histogram=Histogram(bin_edges=[0.0, 1.0, 2.0, 3.0], counts=[90, 8, 2]),
        model_num_layers=24,
    )


@pytest.fixture
def verdict() -> VerificationVerdict:
    return VerificationVerdict(
        status="VERIFIED",
        confidence_score=0.86,
        adversarial_test_results=[
            AdversarialTestResult(
                kind="hard_negative",
                prompt="The quotation marks were missing.",
                passed=True,
                expected_active=False,
                activation=0.05,
            )
        ],
        reviewer_agent_model="anthropic/claude-test",
        timestamp=datetime(2026, 10, 1, 12, 0, tzinfo=UTC),
        causal_metrics=CausalMetrics(
            sufficiency_score=0.6, necessity_score=0.4, hydra_mitigated=True
        ),
    )


@pytest.fixture
def record(submission, verdict) -> AuditRecord:
    return AuditRecord(submission=submission, verdict=verdict)


class FakeTokenizer:
    """Character-level tokenizer over the toy vocabulary, with right padding."""

    pad_token = eos_token = "\0"

    def _id(self, ch: str) -> int:
        return 1 + ord(ch) % (VOCAB - 1)

    def __call__(self, texts, return_tensors="pt", padding=True, return_offsets_mapping=False):
        if isinstance(texts, str):  # one text, as lists, with each token's character span
            ids = self.encode(texts)
            spans = [(i, i + 1) for i in range(len(ids))]
            return {"input_ids": ids, "attention_mask": [1] * len(ids), "offset_mapping": spans}
        ids = [[self._id(c) for c in t] or [0] for t in texts]
        width = max(map(len, ids))
        import torch

        torch.set_num_threads(1)
        return {
            "input_ids": torch.tensor([row + [0] * (width - len(row)) for row in ids]),
            "attention_mask": torch.tensor(
                [[1] * len(row) + [0] * (width - len(row)) for row in ids]
            ),
        }

    def encode(self, text, add_special_tokens=True):
        return [self._id(c) for c in text]

    def decode(self, ids):
        return "".join(chr(96 + i) for i in ids)


@pytest.fixture
def toy_runner(toy_model):
    from openinterpretability.harness.hooks import NeuronHookRunner

    return NeuronHookRunner(toy_model, FakeTokenizer())


@pytest.fixture(autouse=True)
def _any_review_policy(monkeypatch):
    """Toy records are reviewed under small policies, so reproduction accepts any (#4750).

    ``tests/test_reproduce.py`` turns the check back on to test it.
    """
    monkeypatch.setattr("openinterpretability.reproduction.reproduce_policy.REVIEW_POLICY", None)


@pytest.fixture(autouse=True)
def _no_head_wait(monkeypatch):
    """Mark PRs ready at once: a fake ``gh`` never shows the pushed head (#11406).

    Without this, each test that lands a PR waits a minute. The tests of ``mark_ready``
    set their own wait.
    """
    monkeypatch.setattr("openinterpretability.loops.experiment_loop_helpers.HEAD_WAIT_SECONDS", 0)


@pytest.fixture(autouse=True)
def _no_rate_limit_wait(monkeypatch):
    """A rate-limited evidence download fails at once: the real wait is 10 minutes (#14877).

    The tests of the wait set their own patience and a fake sleep.
    """
    monkeypatch.setattr("openinterpretability.core.runtime.hub_download.PATIENCE", 0.0)


@pytest.fixture(autouse=True)
def _no_fetch_pause(monkeypatch):
    """A failed fetch of the evidence branches is tried again with no pause (#14767)."""
    monkeypatch.setattr("openinterpretability.scans.evidence_branch.FETCH_PAUSE", 0.0)


@pytest.fixture(autouse=True)
def _no_unit_rest(monkeypatch):
    """Record a failed unit's lock instead of pushing it to origin (#12273).

    ``rest_unit`` pushes a lock branch. A test that fails a draw must not push one. The
    tests of ``rest_unit`` call the function that they saved before this fixture ran. A test
    that asks for this fixture gets the list of the keys and errors that were locked.
    """
    rested: list[tuple[str, BaseException]] = []
    rest = lambda key, exc: rested.append((key, exc))  # noqa: E731
    monkeypatch.setattr("openinterpretability.loops.experiment_loop_helpers.rest_unit", rest)
    monkeypatch.setattr("openinterpretability.loops.experiment_loop.rest_unit", rest)
    return rested


@pytest.fixture(autouse=True)
def _outside_claude_code(monkeypatch):
    """Run every test as outside Claude Code, which sets CLAUDECODE=1 for its shells (#5831).

    Inside it, `explain` picks an external narrator, so a test's result would depend on
    where it runs. A test that wants it sets it.
    """
    monkeypatch.delenv("CLAUDECODE", raising=False)


@pytest.fixture(autouse=True)
def _not_quiet(monkeypatch):
    """Run every test with the progress and stage lines on (#7230).

    ``explain --json`` sets the quiet variable, and the experiments it starts inherit it.
    Their ``make test`` would then see no progress lines. A test that wants quiet sets it.
    """
    from labinacan.progress import QUIET_ENV

    monkeypatch.delenv(QUIET_ENV, raising=False)


@pytest.fixture(autouse=True)
def no_name_model(monkeypatch):
    """Scans in tests find no names: the real model is a 460 MB download."""
    monkeypatch.setattr("openinterpretability.corpora.names.person_matches", lambda text: ())
    monkeypatch.setattr("openinterpretability.corpora.names.pos_matches", lambda text: ())


@pytest.fixture(autouse=True)
def no_toxicity_models(monkeypatch):
    """Scans in tests find no toxic text: the real models are 500 MB downloads."""
    monkeypatch.setattr("openinterpretability.corpora.toxicity.toxicity_matches", lambda text: ())
    monkeypatch.setattr("openinterpretability.corpora.toxicity.hate_matches", lambda text: ())


@pytest.fixture(autouse=True)
def _no_real_browser(monkeypatch):
    """No test starts the real Chrome: `build` prints each paper's PDF with it by default.

    Under load, printing every paper in papers/ took over the 60 s timeout and hung a full
    run (#4376). The PDF tests set their own fake browser in the same variable.
    """
    from labinacan.site.paper_pdf import CHROME_ENV

    monkeypatch.setenv(CHROME_ENV, "/nonexistent/chrome-for-tests")


@pytest.fixture(autouse=True)
def _one_build_job(monkeypatch):
    """A build in a test runs in its own process: no fork of a process that runs torch's threads.

    A forked child of a multithreaded process can crash, which once killed an xdist worker
    (#6507). A test of the parallel build passes its own job count.
    """
    from labinacan.site.parallel import JOBS_ENV

    monkeypatch.setenv(JOBS_ENV, "1")


# A build test that needs real reference pages marks itself with this (#8064, #6579, #16018).
# Name only the sections it checks. With no arguments, it keeps every real section.
REAL_REFERENCE = "real_reference_pages"
REAL_REFERENCE_SECTIONS = frozenset({"changelog", "literature", "papers"})
REPO = Path(__file__).resolve().parents[1]


def real_reference_sections(marker: pytest.Mark | None) -> frozenset[str]:
    """Return the real site sections that ``marker`` keeps unstubbed (#8064, #16018).

    With no marker, every real section is stubbed. With ``real_reference_pages`` and no
    arguments, every real section is kept. With named arguments, only those sections are
    kept, so a changelog or papers test does not compile every literature review.

    Args:
        marker: The test's ``real_reference_pages`` marker, or None.

    Returns:
        The subset of :data:`REAL_REFERENCE_SECTIONS` to keep real.

    Raises:
        ValueError: An argument is not in :data:`REAL_REFERENCE_SECTIONS`.
    """
    if marker is None:
        return frozenset()
    if not marker.args:
        return REAL_REFERENCE_SECTIONS
    requested = frozenset(marker.args)
    unknown = sorted(requested - REAL_REFERENCE_SECTIONS)
    if unknown:
        allowed = ", ".join(sorted(REAL_REFERENCE_SECTIONS))
        names = ", ".join(unknown)
        raise ValueError(f"Unknown {REAL_REFERENCE} section(s): {names} (allowed: {allowed})")
    return requested


def use_literature_folder(monkeypatch, folder: Path) -> None:
    """Point a test site build's literature section at ``folder`` instead of the real repo.

    Args:
        monkeypatch: pytest's monkeypatch fixture.
        folder: A small test literature directory with ``README.md`` and review files.
    """
    import labinacan.site.literature_pages as lp
    import labinacan.site.sections as sections

    monkeypatch.setattr(
        sections, "load_reviews", lambda repo_url: lp.load_reviews(repo_url, folder)
    )
    monkeypatch.setattr(
        sections,
        "render_reviews",
        lambda render, reviews: lp.render_reviews(render, reviews, folder),
    )
    monkeypatch.setattr(sections, "LITERATURE", folder)


def review_headers(folder: Path) -> list:
    """Load each review's name and plain title from ``folder`` without body HTML or PII.

    Matches :func:`labinacan.site.literature_pages._review`'s level-1 heading rule (#16018).
    Map and feed tests then check every file in ``docs/literature/`` without body Markdown
    or Presidio.

    Args:
        folder: Directory of review Markdown files.

    Returns:
        ``Review`` records with empty bodies, ``README.md`` first then sorted by name.
    """
    from labinacan.site.literature_pages import Review
    from labinacan.site.research import _MARKDOWN, _plain

    if not folder.is_dir():
        return []
    files = sorted(folder.glob("*.md"), key=lambda p: (p.name != "README.md", p.name))
    out = []
    for path in files:
        first = next((ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()), "")
        title = _plain(_MARKDOWN.parse(first)[1]) if first.startswith("# ") else path.stem
        out.append(Review(path.stem, title, ""))
    return out


@pytest.fixture(autouse=True)
def _no_real_reference_pages(request, monkeypatch):
    """A site build in a test reads no real changelog, reviews, papers or posts (#8064, #6579).

    labinacan's ``render_sections`` loads the repo's ``CHANGELOG.md`` and every page of
    ``docs/literature/``, and renders them, the map and the feeds. That took about three
    quarters of each site build, in tests that check other pages. It made each builder
    mutant run for minutes, until it timed out. ``open-interpretability build`` also reads
    the repo's ``papers/`` and ``posts/`` by default, which took about 2 s more of each
    build. A folder of papers that a test makes itself is still read. A test marked
    ``real_reference_pages`` keeps the real sections it names, or all of them with no
    arguments (#16018).
    """
    keep = real_reference_sections(request.node.get_closest_marker(REAL_REFERENCE))
    if keep == REAL_REFERENCE_SECTIONS:
        return
    import labinacan.site.sections as sections

    if "changelog" not in keep:
        monkeypatch.setattr(sections, "load_versions", lambda repo_url: [])
    if "literature" not in keep:
        monkeypatch.setattr(sections, "load_reviews", lambda repo_url: [])
    if "papers" not in keep:
        real_load = sections.load_papers
        real_folders = {REPO / "papers", REPO / "posts"}

        def load_papers(papers_dir, repo_url, source="papers"):
            if papers_dir is not None and Path(papers_dir).resolve() in real_folders:
                return []
            return real_load(papers_dir, repo_url, source)

        monkeypatch.setattr(sections, "load_papers", load_papers)


@pytest.fixture(autouse=True)
def _fixed_memory_budget(monkeypatch):
    """Plan for 64 GB free, whatever the machine has free now (tests opt into less).

    Streaming, batch sizes and worker counts follow free memory
    (``harness/memory.available_bytes``). With the real figure, a test's result depended
    on what else the machine ran, and some failed only in a full run (#4003).
    """
    from openinterpretability.harness.memory import MEMORY_ENV

    monkeypatch.setenv(MEMORY_ENV, "64")


@pytest.fixture(autouse=True)
def _no_prior_art(monkeypatch):
    """Keep audits in tests off Neuronpedia's API (tests opt back in)."""
    monkeypatch.setenv("OPENINTERPRETABILITY_PRIOR_ART", "0")


@pytest.fixture(autouse=True)
def _no_auto_sign(monkeypatch):
    """Never sign test records with the developer's real key (tests opt back in)."""
    monkeypatch.setenv("OPENINTERPRETABILITY_AUTO_SIGN", "0")


@pytest.fixture(autouse=True)
def _no_github(monkeypatch, tmp_path_factory):
    """Builds read PR authors from GitHub (registry/users.py); tests stay offline."""

    def offline(url):
        raise OSError("no network in tests")

    monkeypatch.setattr("openinterpretability.builder.registry.users._get", offline)
    cache = tmp_path_factory.mktemp("pr-authors")
    monkeypatch.setenv("OPENINTERPRETABILITY_PR_AUTHORS_CACHE", str(cache))


@pytest.fixture(autouse=True)
def _no_costs_ledger(monkeypatch):
    """Keep test commands out of a loop's real costs ledger (tests opt back in)."""
    from openinterpretability.core.costs import LEDGER_ENV

    monkeypatch.delenv(LEDGER_ENV, raising=False)


@pytest.fixture(autouse=True)
def _no_wordnet(monkeypatch):
    """Keep WordNet out of agent prompts, so tests never download it (tests opt back in)."""
    from openinterpretability.corpora import wordnet

    monkeypatch.setattr(wordnet, "lexicon", lambda: None)


@pytest.fixture(autouse=True)
def _idle_devices(tmp_path_factory, monkeypatch):
    """The device planner sees no other jobs and an idle GPU, and keeps leases in tmp."""
    from openinterpretability.harness import devices

    monkeypatch.setenv(devices.LEASES_ENV, str(tmp_path_factory.mktemp("leases")))
    monkeypatch.delenv(devices.FORCE_ENV, raising=False)
    monkeypatch.setattr(devices, "gpu_utilization", lambda *a, **k: 0.0)
    monkeypatch.setattr(devices, "mps_stuck", lambda: None)  # a fresh MPS start for each test
    monkeypatch.setattr(
        "openinterpretability.harness.cuda_devices.utilization", lambda *a, **k: None
    )
    devices.forget()
    yield
    devices.forget()


@pytest.fixture(autouse=True)
def _no_pause(tmp_path_factory, monkeypatch):
    """Keep tests away from a real pause of new experiments (``open-interpretability pause``)."""
    from openinterpretability.core.pause import ENV

    monkeypatch.setenv(ENV, str(tmp_path_factory.mktemp("pause") / "pause"))


@pytest.fixture(autouse=True)
def _letter_embedder(tmp_path_factory, monkeypatch):
    """Near misses embed a text as its letter counts: the real encoder is a download (#9208)."""
    import torch

    from openinterpretability.scans import near_misses

    def embed(model_name, texts):
        counts = [[float(t.lower().count(chr(97 + i))) for i in range(26)] for t in texts]
        return torch.nn.functional.normalize(torch.tensor(counts) + 1e-3, dim=-1)

    monkeypatch.setattr(near_misses, "embed", embed)
    monkeypatch.setenv(near_misses.ENV, str(tmp_path_factory.mktemp("embeddings")))


@pytest.fixture(autouse=True)
def _scan_cache(tmp_path_factory, monkeypatch):
    """Cache layer scans and first positions in a temporary directory, never the real cache."""
    from openinterpretability.harness import first_position
    from openinterpretability.harness.layer_cache import ENV

    monkeypatch.setenv(ENV, str(tmp_path_factory.mktemp("scan-cache")))
    monkeypatch.setenv(first_position.ENV, str(tmp_path_factory.mktemp("first-position")))


@pytest.fixture(autouse=True)
def _whole_records(monkeypatch, tmp_path, tmp_path_factory):
    """Write whole records, and keep any evidence blob out of the developer's store.

    Slim records are the default (openinterpretability/core/records/evidence.py, issue
    #3254). Tests opt in.
    The store starts with the blobs of the fixture records (``tests/fixtures/evidence``).
    A test that loads a fixture then never downloads a blob (#15510).
    """
    # Outside ``tmp_path``: a test that globs its own folder must not find the blobs.
    store = tmp_path_factory.mktemp("evidence-store") / "store"
    shutil.copytree(FIXTURE_EVIDENCE, store)
    monkeypatch.setenv("OPENINTERPRETABILITY_OFFLOAD_EVIDENCE", "0")
    monkeypatch.setenv("OPENINTERPRETABILITY_EVIDENCE_DIR", str(store))
    monkeypatch.setenv("OPENINTERPRETABILITY_EVIDENCE_BRANCHES", "0")  # no git fetch (#4530)
    monkeypatch.setenv("OPENINTERPRETABILITY_ROTATION_CACHE", str(tmp_path / "rotations"))  # #3646
    monkeypatch.setenv("OPENINTERPRETABILITY_SLIM_CACHE", "0")  # keep test rows out of ~/.cache
    monkeypatch.setenv("OPENINTERPRETABILITY_PAGE_CACHE", "0")  # each build renders (#13791)
    monkeypatch.setenv("OPENINTERPRETABILITY_ROW_CACHE", "0")  # each export loads records (#14151)
    monkeypatch.setenv("OPENINTERPRETABILITY_PDF_CACHE", "0")  # each build prints (#14053)


@pytest.fixture(autouse=True)
def _no_real_dotenv(monkeypatch):
    """Keep tests off the developer's own ``.env`` (#8421).

    Provider keys are read from ``.env`` in the current folder and in the main checkout.
    A test run from a checkout with real keys would find them, and pass or fail by
    machine. A test that needs ``.env`` points ``providers.dotenv_paths`` at its own file.
    """
    from openinterpretability.sessions import providers

    monkeypatch.setattr(providers, "dotenv_paths", lambda: [])
