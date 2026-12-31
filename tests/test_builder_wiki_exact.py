"""Exact unit tests for openinterpretability.builder.archive.wiki."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from jinja2 import StrictUndefined

from openinterpretability.builder.archive import wiki
from openinterpretability.core.analysis.draws import ChosenStop, UnauditableDraw, stop_path
from openinterpretability.core.identifiers import (
    FeatureIdentifier,
    HeadIdentifier,
    NeuronIdentifier,
    SuperpositionIdentifier,
)
from openinterpretability.core.paths import experiments_dir
from openinterpretability.core.profiles import (
    DictionaryProfile,
    HeadProfile,
    SuperpositionMember,
    SuperpositionProfile,
)
from openinterpretability.core.records.evidence import EvidenceMissing
from openinterpretability.core.schemas import (
    ActivatingExample,
    AdversarialTestResult,
    AuditRecord,
    CounterfactualPair,
    ExperimentProvenance,
    LookaheadProfile,
    NeuronAuditSubmission,
    ReviewMetrics,
    ReviewPolicy,
    VerificationVerdict,
)


def _provenance() -> ExperimentProvenance:
    return ExperimentProvenance(
        selection="random",
        dtype="float32",
        corpus="demo",
        n_snippets=10,
        tokens_scanned=100,
        harness_version="1.0.0",
    )


def _record(
    *,
    ident=None,
    ts: datetime | None = None,
    status: str = "VERIFIED",
    reviewed: bool = True,
    contributor: str | None = None,
    reviewer_contributor: str | None = None,
    supersedes: str | None = None,
    sister_of: str | None = None,
    policy: ReviewPolicy | None = None,
    metrics: ReviewMetrics | None = None,
    probes: list[AdversarialTestResult] | None = None,
    top_examples: list[ActivatingExample] | None = None,
    submitting_agent: str = "agent-a",
    reviewer_agent: str = "agent-b",
) -> AuditRecord:
    if ident is None:
        ident = NeuronIdentifier(model_name="org/m", layer=3, neuron_idx=7, pole="positive")
    extra: dict = {}
    if ident.kind == "attn_head":
        extra["head_profile"] = HeadProfile(
            mean_output=[0.1, 0.2],
            mean_tokens=10,
            previous_token_score=0.1,
            duplicate_token_score=0.1,
            induction_score=0.1,
            pattern_sequences=2,
            pattern_length=4,
            pattern_seed=0,
        )
    elif ident.kind == "dictionary_feature":
        extra["dictionary_profile"] = DictionaryProfile(
            kind="transcoder",
            repo="org/dict",
            path="layer.safetensors",
            input_site="mlp_in",
            activation="relu",
            n_features=64,
            density=0.05,
            tokens=100,
        )
    elif ident.kind == "superposition":
        extra["superposition_profile"] = SuperpositionProfile(
            members=[
                SuperpositionMember(neuron_idx=1, weight=0.6),
                SuperpositionMember(neuron_idx=2, weight=0.8),
            ],
            method="pca",
            source="scan",
        )
    submission = NeuronAuditSubmission(
        identifier=ident,
        natural_language_explanation="fires on x",
        activating_tokens=["x"],
        counterfactuals=[
            CounterfactualPair(base_prompt="a", counterfactual_prompt="b", expected_delta=0.5)
        ],
        lookahead=LookaheadProfile(is_lookahead=False, kl_divergence=0.0),
        submitting_agent_model=submitting_agent,
        contributor=contributor,
        supersedes=supersedes,
        sister_of=sister_of,
        top_examples=top_examples or [],
        provenance=_provenance(),
        **extra,
    )
    verdict = None
    if reviewed:
        verdict = VerificationVerdict(
            status=status,
            confidence_score=0.85,
            reviewer_agent_model=reviewer_agent,
            contributor=reviewer_contributor,
            timestamp=ts or datetime(2026, 6, 1, 12, 34, 56, tzinfo=UTC),
            adversarial_test_results=probes or [],
            policy=policy,
            metrics=metrics,
        )
    return AuditRecord(submission=submission, verdict=verdict)


def _draw(
    *,
    ident=None,
    ts: datetime | None = None,
    outcome: str = "dead",
    active_share: float | None = None,
) -> UnauditableDraw:
    return UnauditableDraw(
        identifier=ident
        or NeuronIdentifier(model_name="org/m", layer=3, neuron_idx=7, pole="positive"),
        outcome=outcome,  # type: ignore[arg-type]
        active_share=active_share,
        provenance=_provenance(),
        timestamp=ts or datetime(2026, 6, 2, 1, 2, 3, tzinfo=UTC),
    )


def test_labels_links_environment_cell_context_and_front_matter(tmp_path: Path) -> None:
    assert set(wiki.GATE_ADVICE) == {
        "enough_hard_negatives",
        "enough_holdouts",
        "specificity",
        "sensitivity",
        "counterfactual_reproduction",
        "lookahead_consistent",
        "independent_review",
        "beats_confound_baseline",
        "not_default_on",
    }
    assert "{min_hard_negatives}" in wiki.GATE_ADVICE["enough_hard_negatives"]
    assert "{min_holdouts}" in wiki.GATE_ADVICE["enough_holdouts"]

    rec = _record(ts=datetime(2026, 6, 1, 9, 8, 7, tzinfo=UTC))
    assert wiki.experiment_id(rec) == "20260601T090807Z"
    assert (
        wiki.neuron_dir(tmp_path, rec) == experiments_dir(tmp_path) / rec.submission.identifier.slug
    )
    assert wiki.archive_path(tmp_path, rec) == (
        experiments_dir(tmp_path) / rec.submission.identifier.slug / "20260601T090807Z.json"
    )

    assert wiki.unit_label({"layer": 5, "head": 1}) == "L5/H1"
    assert wiki.unit_label({"layer": 8, "feature": 40, "dictionary": "d1"}) == "L8/F40 (d1)"
    assert wiki.unit_label({"layer": 2, "superposition": "0123456789ab"}) == "L2/S0123456789ab"
    assert wiki.unit_label({"layer": 3, "neuron": 7, "pole": "positive"}) == "L3/N7+"
    assert wiki.unit_label({"layer": 3, "neuron": 7, "pole": "negative"}) == "L3/N7\u2212"

    assert wiki.home_link("org--m/L3/N7-positive") == "../../../../README.md"
    assert wiki.home_link("org--m/L3/d/F7") == "../../../../../README.md"

    env = wiki._environment()
    assert env is wiki._environment()
    assert (env.loader.package_name, env.loader.package_path) == (
        "openinterpretability.builder",
        "templates/wiki",
    )
    assert env.undefined is StrictUndefined
    assert env.trim_blocks is True
    assert env.lstrip_blocks is True
    assert env.keep_trailing_newline is True
    assert env.auto_reload is False
    assert env.filters["cell"] is wiki._cell
    assert env.filters["num"](None) == "—"
    assert env.filters["num"](1.23456) == "1.235"
    assert env.filters["num"](1.23456, 1) == "1.2"
    assert env.filters["pct"](None) == "—"
    assert env.filters["pct"](0.256) == "26%"

    assert wiki._cell(42) == "42"
    assert wiki._cell("a\\b|c\nd") == "a\\\\b\\|c ⏎ d"

    tokens = [f"t{i}" for i in range(25)]
    tokens[14] = "a```b"
    tokens[15] = "x\ny"
    ex = ActivatingExample(
        text="demo", tokens=tokens, activations=[0.0] * 25, max_activation=1.0, max_token_index=15
    )
    ctx = wiki._context(ex)
    expected_before = "".join(f"t{i}" for i in range(3, 14)) + "aʼʼʼb"
    expected_after = "".join(f"t{i}" for i in range(16, 20))
    assert ctx == f"{expected_before}⟦x⏎y⟧{expected_after}"
    # Early index clamps at 0 (no negative wraparound)
    ex_early = ActivatingExample(
        text="early",
        tokens=["a", "b", "c", "d", "e"],
        activations=[0.0] * 5,
        max_activation=1.0,
        max_token_index=1,
    )
    assert wiki._context(ex_early, before=12, after=2) == "a⟦b⟧cd"

    fm = wiki._front_matter({"a": 1, "b": "x: y"})
    assert fm == '---\na: 1\nb: "x: y"\n---\n'
    p_empty = tmp_path / "empty.md"
    p_empty.write_text("")
    assert wiki._read_front_matter(p_empty) == {}
    p_plain = tmp_path / "plain.md"
    p_plain.write_text("hello: 1\n")
    assert wiki._read_front_matter(p_plain) == {}
    p_full = tmp_path / "full.md"
    p_full.write_bytes((fm + "\nbody: ignored\n").encode())
    assert wiki._read_front_matter(p_full) == {"a": 1, "b": "x: y"}


def test_unit_meta_page_meta_and_page_body(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    n_id = NeuronIdentifier(model_name="org/m", layer=3, neuron_idx=7, pole="negative")
    h_id = HeadIdentifier(model_name="org/m", layer=4, head_idx=2)
    f_id = FeatureIdentifier(model_name="org/m", layer=5, dictionary="d1", feature_idx=9)
    s_id = SuperpositionIdentifier(model_name="org/m", layer=6, superposition_id="0123456789ab")

    assert wiki._unit_meta(n_id) == {"neuron": 7, "pole": "negative"}
    assert wiki._unit_meta(h_id) == {"head": 2}
    assert wiki._unit_meta(f_id) == {"dictionary": "d1", "feature": 9}
    assert wiki._unit_meta(s_id) == {"superposition": "0123456789ab"}

    rec_min = _record(ident=n_id, policy=None)
    meta_min = wiki._page_meta(rec_min, "review")
    assert meta_min == {
        "experiment_id": "20260601T123456Z",
        "kind": "review",
        "slug": n_id.slug,
        "model": "org/m",
        "layer": 3,
        "neuron": 7,
        "pole": "negative",
        "status": "VERIFIED",
        "balanced_accuracy": 0.85,
        "protocol_version": None,
        "timestamp": "2026-06-01T12:34:56+00:00",
        "hypothesis": "fires on x",
        "proposer": "agent-a",
        "reviewer": "agent-b",
    }

    policy = ReviewPolicy(min_hard_negatives=12, min_holdouts=6)
    rec_full = _record(
        ident=h_id,
        contributor="alice",
        reviewer_contributor="bob",
        supersedes="20260501T000000Z",
        sister_of="org--m/L4/N1-positive/20260501T000000Z",
        policy=policy,
        metrics=ReviewMetrics(
            specificity=0.5,
            sensitivity=0.8,
            balanced_accuracy=0.65,
            counterfactual_reproduction=1.0,
            lookahead_consistent=True,
            independent_review=True,
            gates={
                "enough_hard_negatives": False,
                "enough_holdouts": True,
                "specificity": False,
            },
        ),
        probes=[
            AdversarialTestResult(kind="hard_negative", prompt="p1", passed=False, measured=True),
            AdversarialTestResult(
                kind="positive_holdout", prompt="p2", passed=False, measured=True
            ),
            AdversarialTestResult(kind="hard_negative", prompt="p3", passed=True, measured=True),
            AdversarialTestResult(kind="hard_negative", prompt="p4", passed=False, measured=False),
            AdversarialTestResult(kind="counterfactual", prompt="p5", passed=False, measured=True),
        ],
        top_examples=[
            ActivatingExample(
                text=f"e{i}",
                tokens=[f"t{i}"],
                activations=[float(i)],
                max_activation=float(i),
                max_token_index=0,
            )
            for i in range(12)
        ],
    )
    meta_full = wiki._page_meta(rec_full, "reevaluation")
    assert meta_full["protocol_version"] == policy.protocol_version
    assert meta_full["proposer_contributor"] == "alice"
    assert meta_full["reviewer_contributor"] == "bob"
    assert meta_full["supersedes"] == "20260501T000000Z"
    assert meta_full["sister_of"] == "org--m/L4/N1-positive/20260501T000000Z"

    captured: dict = {}

    class FakeTemplate:
        def render(self, **kw):
            captured.update(kw)
            return "rendered-body"

    class FakeEnv:
        def get_template(self, name):
            assert name == "experiment.md"
            return FakeTemplate()

    monkeypatch.setattr(wiki, "_environment", lambda: FakeEnv())
    body = wiki._page_body(rec_full, tmp_path, meta_full, "reevaluation", "NEEDS_REVISION")
    assert body == "rendered-body"
    assert captured["meta"] is meta_full
    assert captured["label"] == "L4/H2"
    assert captured["sub"] is rec_full.submission
    assert captured["verdict"] is rec_full.verdict
    assert captured["metrics"] is rec_full.verdict.metrics
    assert captured["policy"] is policy
    assert captured["failed"] == ["enough_hard_negatives", "specificity"]
    assert captured["advice"] == [
        wiki.GATE_ADVICE["enough_hard_negatives"].format(**policy.model_dump()),
        wiki.GATE_ADVICE["specificity"].format(**policy.model_dump()),
    ]
    assert [p.prompt for p in captured["failed_probes"]] == ["p1", "p2"]
    assert captured["examples"] == [(float(i), f"⟦t{i}⟧") for i in range(10)]
    assert captured["kind"] == "reevaluation"
    assert captured["previous_status"] == "NEEDS_REVISION"
    assert captured["record_link"] == "20260601T123456Z.json"
    assert captured["self_reviewed"] is False
    assert captured["home"] == "../../../../README.md"

    # Also test metrics=None and (metrics with failed gate, policy=None)
    captured.clear()
    wiki._page_body(rec_min, tmp_path, meta_min, "review", None)
    assert captured["failed"] == []
    assert captured["advice"] == []

    rec_no_pol = _record(
        ident=n_id,
        policy=None,
        metrics=ReviewMetrics(
            specificity=0.5,
            sensitivity=0.8,
            balanced_accuracy=0.65,
            counterfactual_reproduction=1.0,
            lookahead_consistent=True,
            independent_review=True,
            gates={"specificity": False},
        ),
    )
    captured.clear()
    wiki._page_body(rec_no_pol, tmp_path, meta_min, "review", None)
    assert captured["failed"] == ["specificity"]
    assert captured["advice"] == [wiki.GATE_ADVICE["specificity"]]


def test_write_experiment_archive_newest_and_backfill(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    unreviewed = _record(reviewed=False)
    assert wiki.write_experiment_page(unreviewed, tmp_path) is None
    assert not list(tmp_path.rglob("*"))

    t1 = datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 1, 11, 0, 0, tzinfo=UTC)
    r1 = _record(ts=t1)
    r2 = _record(ts=t2)
    assert wiki.newest_record(tmp_path, r1.submission.identifier) is None

    # archive_record with offload disabled vs enabled and write-once
    from openinterpretability.core.records import evidence

    monkeypatch.setattr(evidence, "offload_enabled", lambda: False)
    p_arch = wiki.archive_record(r1, tmp_path)
    assert p_arch.read_bytes() == (r1.model_dump_json() + "\n").encode()
    p_arch.write_text("sentinel")
    assert wiki.archive_record(r1, tmp_path) == p_arch
    assert p_arch.read_text() == "sentinel"  # write-once
    p_arch.unlink()

    monkeypatch.setattr(evidence, "offload_enabled", lambda: True)
    monkeypatch.setattr(evidence, "split", lambda d: {"split": d["verdict"]["status"]})
    p_arch2 = wiki.archive_record(r1, tmp_path)
    assert p_arch2.read_bytes() == (json.dumps({"split": "VERIFIED"}) + "\n").encode()
    p_arch2.unlink()
    monkeypatch.setattr(evidence, "offload_enabled", lambda: False)

    # write_experiment_page creates archive, page, and indexes; second call is write-once (None)
    page1 = wiki.write_experiment_page(r1, tmp_path)
    assert page1 is not None and page1.exists()
    assert wiki._read_front_matter(page1)["kind"] == "review"
    assert "---\n\n#" in page1.read_text()
    assert wiki.newest_record(tmp_path, r1.submission.identifier) == "20260601T100000Z"
    assert (tmp_path / "README.md").exists()
    orig = page1.read_bytes()
    assert wiki.write_experiment_page(r1, tmp_path) is None
    assert page1.read_bytes() == orig

    # write_experiment_page forwards kind and previous_status to _page_body
    body_args: list[tuple] = []
    real_page_body = wiki._page_body

    def spy_page_body(rec, wdir, meta, kind, prev):
        body_args.append((kind, prev))
        return real_page_body(rec, wdir, meta, kind, prev)

    monkeypatch.setattr(wiki, "_page_body", spy_page_body)
    r_reeval = _record(ts=datetime(2026, 6, 1, 10, 30, 0, tzinfo=UTC))
    page_re = wiki.write_experiment_page(
        r_reeval, tmp_path, kind="reevaluation", previous_status="NEEDS_REVISION"
    )
    assert page_re is not None
    assert body_args == [("reevaluation", "NEEDS_REVISION")]
    monkeypatch.setattr(wiki, "_page_body", real_page_body)

    # backfill writes only new records with kind="backfill" and rebuilds indexes even when empty
    written = wiki.backfill([r1, r2], tmp_path)
    assert [p.name for p in written] == ["20260601T110000Z.md"]
    assert wiki._read_front_matter(written[0])["kind"] == "backfill"
    assert wiki.newest_record(tmp_path, r1.submission.identifier) == "20260601T110000Z"
    assert wiki.backfill([], tmp_path) == []
    # Empty backfill still calls rebuild_indexes
    called = []
    monkeypatch.setattr(wiki, "rebuild_indexes", lambda d: called.append(d))
    assert wiki.backfill([], tmp_path) == []
    assert called == [tmp_path]


def test_stop_pages_and_rebuild_indexes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ident_indexed = NeuronIdentifier(model_name="org/m", layer=3, neuron_idx=7, pole="positive")
    ident_unindexed = NeuronIdentifier(model_name="org/m", layer=3, neuron_idx=8, pole="negative")
    t1 = datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 2, 10, 0, 0, tzinfo=UTC)
    t3 = datetime(2026, 6, 3, 10, 0, 0, tzinfo=UTC)

    r1 = _record(ident=ident_indexed, ts=t1, status="VERIFIED")
    r2 = _record(ident=ident_indexed, ts=t2, status="VERIFIED")
    wiki.write_experiment_page(r1, tmp_path)
    wiki.write_experiment_page(r2, tmp_path)

    d_indexed = _draw(ident=ident_indexed, ts=t2, outcome="default_on", active_share=0.75)
    d_un1 = _draw(ident=ident_unindexed, ts=t1, outcome="dead")
    d_un2 = _draw(ident=ident_unindexed, ts=t3, outcome="dead")

    real_env = wiki._environment()
    seen_templates: list[str] = []

    class SpyEnv:
        def get_template(self, name: str):
            seen_templates.append(name)
            return real_env.get_template(name)

    monkeypatch.setattr(wiki, "_environment", lambda: SpyEnv())
    page_idx = wiki.write_stop_page(d_indexed, tmp_path)
    assert seen_templates[0] == "stop.md"
    assert page_idx.exists()
    stop_text = page_idx.read_text()
    assert "---\n\n#" in stop_text
    assert "L3/N7+" in stop_text
    assert "../../../../" in stop_text
    assert "../../../../README.mdexperiments" not in stop_text
    assert "None" not in stop_text.split("---\n\n", 1)[1]
    stop_json = page_idx.with_suffix(".json")
    assert stop_json.read_bytes().endswith(b"\n")
    loaded_stop = ChosenStop.model_validate_json(stop_json.read_bytes())
    assert loaded_stop.latest_record == "20260602T100000Z"
    assert wiki.stop_page(str(tmp_path), loaded_stop) == page_idx
    assert wiki.stop_label(loaded_stop) == "L3/N7+"
    assert wiki._read_front_matter(page_idx) == {
        "slug": ident_indexed.slug,
        "model": "org/m",
        "layer": 3,
        "neuron": 7,
        "pole": "positive",
        "outcome": "default_on",
        "active_share": 0.75,
        "protocol_version": loaded_stop.protocol_version,
        "timestamp": "2026-06-02T10:00:00+00:00",
        "latest_record": "20260602T100000Z",
    }

    # Write-once on existing stop page
    page_idx.write_text("keep-me")
    assert wiki.write_stop_page(d_indexed, tmp_path) == page_idx
    assert page_idx.read_text() == "keep-me"

    wiki.write_stop_page(d_un1, tmp_path)
    wiki.write_stop_page(d_un2, tmp_path)

    # Extra .md without front matter AND README.md WITH front matter are ignored by load_entries
    unit_dir = experiments_dir(tmp_path) / ident_indexed.slug
    (unit_dir / "notes.md").write_text("plain note\n")
    (unit_dir / "README.md").write_text(
        '---\ntimestamp: "2026-06-09T00:00:00+00:00"\nexperiment_id: "ignored"\n---\n'
    )
    entries = wiki.load_entries(tmp_path)
    assert [e.meta["experiment_id"] for e in entries] == [
        "20260602T100000Z",
        "20260601T100000Z",
    ]

    # Direct _neuron_index contract
    ni_seen: dict = {}

    class FakeNIEnv:
        def get_template(self, name: str):
            ni_seen["name"] = name
            return NS(render=lambda **kw: (ni_seen.update(kw), "ni-out")[1])

    assert (
        wiki._neuron_index(FakeNIEnv(), ident_indexed.slug, entries, [loaded_stop]) == "ni-out"  # type: ignore[arg-type]
    )
    assert ni_seen == {
        "name": "neuron.md",
        "slug": ident_indexed.slug,
        "latest": entries[0].meta,
        "label": "L3/N7+",
        "history": entries,
        "stops": [loaded_stop],
        "home": "../../../../README.md",
    }

    # Second indexed neuron with REJECTED status and NO stops
    ident_no_stops = NeuronIdentifier(model_name="org/m", layer=3, neuron_idx=9, pole="positive")
    wiki.write_experiment_page(_record(ident=ident_no_stops, ts=t1, status="REJECTED"), tmp_path)

    # rebuild_indexes accepts str, creates nested dirs, and writes exact README.md case and kwargs
    empty_wiki = tmp_path / "nested" / "fresh-wiki"
    wiki.rebuild_indexes(str(empty_wiki))  # type: ignore[arg-type]
    assert "README.md" in [p.name for p in empty_wiki.iterdir()]

    rendered_templates: list[tuple[str, dict]] = []

    class CaptureEnv:
        def get_template(self, name: str):
            real_t = real_env.get_template(name)
            return NS(
                render=lambda **kw: (
                    rendered_templates.append((name, kw)),
                    real_t.render(**kw),
                )[1]
            )

    monkeypatch.setattr(wiki, "_environment", lambda: CaptureEnv())
    # Remove existing READMEs first so APFS records the exact new filename case
    (tmp_path / "README.md").unlink()
    (unit_dir / "README.md").unlink()
    unit_no_stops_dir = experiments_dir(tmp_path) / ident_no_stops.slug
    (unit_no_stops_dir / "README.md").unlink()

    wiki.rebuild_indexes(tmp_path)
    assert "README.md" in [p.name for p in tmp_path.iterdir()]
    assert "README.md" in [p.name for p in unit_dir.iterdir()]
    assert "README.md" in [p.name for p in unit_no_stops_dir.iterdir()]

    neuron_calls = {kw["slug"]: kw for name, kw in rendered_templates if name == "neuron.md"}
    assert len(neuron_calls[ident_indexed.slug]["stops"]) == 1
    assert neuron_calls[ident_no_stops.slug]["stops"] == []

    index_calls = [(name, kw) for name, kw in rendered_templates if name == "index.md"]
    assert len(index_calls) == 1
    _, idx_kw = index_calls[0]
    assert idx_kw["counts"] == {"VERIFIED": 2, "REJECTED": 1}
    assert idx_kw["neurons"] == 2

    home = (tmp_path / "README.md").read_text()
    assert "L3/N7+" in home
    assert "L3/N8\u2212" in home
    assert "experiments/org--m/L3/N7-positive/README.md" in home
    assert "experiments/org--m/L3/N7-positive/20260602T100000Z.md" in home
    # Unindexed stops are ordered newest first
    stops_map = {
        ident_indexed.slug: [loaded_stop],
        ident_unindexed.slug: [
            ChosenStop(**dict(d_un1), latest_record=None),
            ChosenStop(**dict(d_un2), latest_record=None),
        ],
    }
    unindexed = wiki._unindexed_stops(stops_map, {ident_indexed.slug})
    assert [u["stop"].timestamp for u in unindexed] == [t3, t1]
    assert unindexed[0]["label"] == "L3/N8\u2212"
    assert (
        unindexed[0]["link"]
        == stop_path(Path("."), unindexed[0]["stop"]).with_suffix(".md").as_posix()
    )


def test_file_stamp_load_archive_paths_cache_and_skip_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "no-such-file.json"
    assert wiki.file_stamp(missing) is None

    t1 = datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 1, 11, 0, 0, tzinfo=UTC)
    id_a = NeuronIdentifier(model_name="org/a", layer=0, neuron_idx=1, pole="positive")
    id_b = NeuronIdentifier(model_name="org/b", layer=0, neuron_idx=1, pole="positive")
    ra = _record(ident=id_a, ts=t2)
    rb_same_ts = _record(ident=id_b, ts=t2)
    rb_early = _record(ident=id_b, ts=t1)
    pa = wiki.archive_record(ra, tmp_path)
    pb_same = wiki.archive_record(rb_same_ts, tmp_path)
    pb_early = wiki.archive_record(rb_early, tmp_path)

    st = pa.stat()
    assert wiki.file_stamp(pa) == (st.st_mtime_ns, st.st_size, st.st_ino)

    # Sorted by (timestamp, slug); cache=None must not call file_stamp()
    real_stamp = wiki.file_stamp
    monkeypatch.setattr(
        wiki,
        "file_stamp",
        lambda _p: (_ for _ in ()).throw(AssertionError("file_stamp called without cache")),
    )
    loaded = wiki.load_archive(tmp_path)
    monkeypatch.setattr(wiki, "file_stamp", real_stamp)
    assert [(r.verdict.timestamp, r.submission.identifier.slug) for r in loaded] == [
        (t1, id_b.slug),
        (t2, id_a.slug),
        (t2, id_b.slug),
    ]

    # Cache hit skips re-parse and keep(); stamp change re-parses; gone path evicted
    cache: dict = {tmp_path / "gone.json": ((0, 0, 0), "stale")}
    kept: list[Path] = []

    def keep(path: Path, rec: AuditRecord) -> AuditRecord:
        kept.append(path)
        return rec

    pairs1 = wiki.load_archive_paths(tmp_path, keep=keep, cache=cache)
    assert len(pairs1) == 3
    assert set(kept) == {pa, pb_same, pb_early}
    assert (tmp_path / "gone.json") not in cache

    kept.clear()
    pairs2 = wiki.load_archive_paths(tmp_path, keep=keep, cache=cache)
    assert kept == []
    assert [p for p, _ in pairs2] == [pb_early, pa, pb_same]

    # Touch pa mtime to invalidate its cache entry only
    os.utime(pa, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    pairs3 = wiki.load_archive_paths(tmp_path, keep=keep, cache=cache)
    assert kept == [pa]
    assert len(pairs3) == 3

    # EvidenceMissing raises by default, skips with stderr warning when skip_missing=True
    real_validate = AuditRecord.model_validate_json

    def failing_validate(raw):
        rec = real_validate(raw)
        if rec.submission.identifier.slug == id_a.slug:
            raise EvidenceMissing("missing blob")
        return rec

    monkeypatch.setattr(AuditRecord, "model_validate_json", staticmethod(failing_validate))
    with pytest.raises(EvidenceMissing, match="missing blob"):
        wiki.load_archive_paths(tmp_path)

    skipped = wiki.load_archive_paths(tmp_path, skip_missing=True)
    assert [p for p, _ in skipped] == [pb_early, pb_same]
    assert capsys.readouterr().err == f"warning: skipping {pa}: missing blob\n"
