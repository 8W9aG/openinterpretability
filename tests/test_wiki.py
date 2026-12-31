from datetime import timedelta

from openinterpretability.builder.archive.wiki import (
    _read_front_matter,
    backfill,
    experiment_id,
    load_entries,
    write_experiment_page,
)
from openinterpretability.builder.compiler import compile_site
from openinterpretability.core.schemas import (
    AuditRecord,
    CausalMetrics,
    CausalPairEffect,
    PatchEffect,
    ReviewMetrics,
    ReviewPolicy,
)
from tests.site_pages import unit_pages


def _failed_record(record):
    metrics = ReviewMetrics(
        specificity=1.0,
        sensitivity=0.4,
        balanced_accuracy=0.7,
        counterfactual_reproduction=0.25,
        lookahead_consistent=True,
        independent_review=False,
        gates={"specificity": True, "sensitivity": False, "independent_review": False},
    )
    verdict = record.verdict.model_copy(
        update={
            "status": "NEEDS_REVISION",
            "metrics": metrics,
            "policy": ReviewPolicy(),
            "timestamp": record.verdict.timestamp + timedelta(hours=1),
        }
    )
    return AuditRecord(submission=record.submission, verdict=verdict)


def test_writes_experiment_page_and_indexes(tmp_path, record):
    wiki = tmp_path / "wiki"

    page = write_experiment_page(record, wiki)
    assert page == wiki / "experiments" / record.submission.identifier.slug / "20261001T120000Z.md"
    text = page.read_text()
    meta = _read_front_matter(page)
    assert meta["status"] == "VERIFIED" and meta["layer"] == 3
    assert "Fires on the closing quote of reported speech." in text
    assert "⟦" in text  # peak token marked in examples
    assert "(20261001T120000Z.json)" in text  # links its own archived record
    assert "## Discussion" in text

    home = (wiki / "README.md").read_text()
    assert "L3/N117+" in home and "VERIFIED: 1" in home
    neuron = (page.parent / "README.md").read_text()
    assert "20261001T120000Z.md" in neuron


def test_pages_are_write_once(tmp_path, record):
    wiki = tmp_path / "wiki"
    page = write_experiment_page(record, wiki)
    page.write_text(page.read_text() + "\nMy notes\n")
    assert write_experiment_page(record, wiki) is None
    assert "My notes" in page.read_text()


def test_history_and_next_steps(tmp_path, record):
    wiki = tmp_path / "wiki"
    write_experiment_page(record, wiki)
    failed = _failed_record(record)
    page = write_experiment_page(failed, wiki, kind="reevaluation", previous_status="VERIFIED")

    text = page.read_text()
    assert "previous verdict VERIFIED" in text
    assert "does not generalise" in text  # sensitivity advice
    assert "different reviewer model" in text  # independence advice
    assert "too broad" not in text  # specificity passed

    entries = load_entries(wiki)
    assert [e.meta["experiment_id"] for e in entries] == [
        experiment_id(failed),
        experiment_id(record),
    ]
    neuron = (page.parent / "README.md").read_text()
    assert "**Latest status:** NEEDS_REVISION" in neuron


def test_table_cells_escaped(tmp_path, record):
    sub = record.submission.model_copy(
        update={"natural_language_explanation": "Fires on a | pipe\nand newline"}
    )
    page = write_experiment_page(AuditRecord(submission=sub, verdict=record.verdict), tmp_path)
    home = (tmp_path / "README.md").read_text()
    row = next(line for line in home.splitlines() if "N117" in line)
    assert "a \\| pipe ⏎ and newline" in row
    assert page.exists()


def test_backfill_skips_unreviewed(tmp_path, record, submission):
    written = backfill([record, AuditRecord(submission=submission)], tmp_path / "wiki")
    assert len(written) == 1
    assert backfill([record], tmp_path / "wiki") == []


def test_causal_metrics_render_by_protocol(tmp_path, record):
    causal = CausalMetrics(
        sufficiency_score=0.9,
        necessity_score=0.8,
        hydra_mitigated=True,
        target="claimed_tokens",
        target_tokens=[" Paris"],
        sufficiency_effect=0.0123,
        necessity_effect=-3.4e-06,
        null_neurons=32,
        pairs_scored=3,
    )
    new = AuditRecord(
        submission=record.submission,
        verdict=record.verdict.model_copy(update={"causal_metrics": causal}),
    )
    wiki = write_experiment_page(new, tmp_path / "wiki").read_text()
    assert "32 same-layer neurons" in wiki and "claimed_tokens ( Paris)" in wiki
    assert "-3.4e-06" in wiki
    assert "| Pair | Sufficiency" not in wiki  # no per-pair effects recorded
    effect = PatchEffect(effect=0.02, percentile=0.75, null_median=0.001, null_max=0.03)
    pairs = [CausalPairEffect(pair_index=1, sufficiency=effect, necessity=effect)]
    with_pairs = new.model_copy(
        update={
            "verdict": new.verdict.model_copy(
                update={"causal_metrics": causal.model_copy(update={"pairs": pairs})}
            )
        }
    )
    wiki = write_experiment_page(with_pairs, tmp_path / "pairs").read_text()
    assert "| 2 | 0.75 | 0.02 | 0.001 / 0.03 | 0.75 |" in wiki
    old = write_experiment_page(record, tmp_path / "old").read_text()
    assert "top-1 logit, protocol < 0.5" in old

    compile_site([new], tmp_path / "site")
    page = unit_pages(next((tmp_path / "site" / "models").rglob("N*.html")))
    assert "the claimed tokens" in page and "0.0123" in page


def test_self_review_marked(tmp_path, record):
    model = record.submission.submitting_agent_model
    record = record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"reviewer_agent_model": model})}
    )
    page = write_experiment_page(record, tmp_path / "wiki")
    assert "self-reviewed: same model as the proposer" in page.read_text()
    assert "**Self-reviewed.**" in page.read_text()
    assert "VERIFIED (self-reviewed)" in (page.parent / "README.md").read_text()
    assert "VERIFIED (self-reviewed)" in (tmp_path / "wiki" / "README.md").read_text()


def test_unmeasured_probes_are_shown_but_not_failed(tmp_path, record):
    from openinterpretability.core.schemas import AdversarialTestResult

    one_token = AdversarialTestResult(
        kind="hard_negative", prompt="Love", passed=False, expected_active=False, measured=False
    )
    failed = _failed_record(record)
    verdict = failed.verdict.model_copy(
        update={"adversarial_test_results": [*failed.verdict.adversarial_test_results, one_token]}
    )
    rec = AuditRecord(submission=failed.submission, verdict=verdict)
    text = write_experiment_page(rec, tmp_path / "wiki").read_text()
    assert "| — | hard negative | Love | inactive | unmeasured (one token) |" in text
    assert text.count("Love") == 1  # in the probe table, not among the failed probes
    compile_site([rec], tmp_path / "dist")
    pages = [p.read_text() for p in (tmp_path / "dist").rglob("*.html")]
    assert any("unmeasured: one token" in page for page in pages)
