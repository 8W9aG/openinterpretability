"""Unit tests for Batch C top-level modules."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

import click
import pytest
import torch

from openinterpretability.answers import answer_prompts
from openinterpretability.cli.archive import cli_neuronpedia
from openinterpretability.core.fence import FENCE_RULE
from openinterpretability.core.identifiers import HubIdentifier
from openinterpretability.core.records.answer_records import AnswerClaim, Counterfactual
from openinterpretability.crossmodel import hubs
from openinterpretability.harness.layer_cache import LayerCache
from openinterpretability.planning import planner_states
from openinterpretability.scans import audit_options


def test_planner_states_studied_unions_states_and_stops(tmp_path, monkeypatch):
    import openinterpretability.core.analysis.draws as draws_mod

    stop = SimpleNamespace(identifier=SimpleNamespace(slug="m/L0/N2+"))
    monkeypatch.setattr(draws_mod, "load_draws", lambda _p: [stop])
    monkeypatch.setattr(draws_mod, "load_stops", lambda _p: [])
    assert planner_states.studied({"m/L0/N1+": object()}, tmp_path) == {"m/L0/N1+", "m/L0/N2+"}


def test_cli_neuronpedia_baseline_submission_clears_lineage_fields(record):
    sub = record.submission.model_copy(
        update={
            "contributor": "alice",
            "supersedes": "exp-0",
            "sister_of": "m/L0/N1+",
            "prior_art": ["x"],
        }
    )
    rec = record.model_copy(update={"submission": sub})
    theirs = SimpleNamespace(description="desc", explainer="gpt")
    base = cli_neuronpedia.baseline_submission(rec, theirs)
    assert base.contributor is None
    assert base.supersedes is None
    assert base.sister_of is None
    assert base.prior_art is None
    assert base.natural_language_explanation == "desc"
    assert base.submitting_agent_model == "neuronpedia/gpt"


def test_cli_neuronpedia_helpers_and_command(tmp_path, record, monkeypatch, capsys):
    from datetime import UTC, datetime

    from click.testing import CliRunner

    import openinterpretability.agents.reviewer as reviewer_mod
    import openinterpretability.benchmarks.neuronpedia_review as nr_mod
    import openinterpretability.builder.archive.wiki as wiki_mod
    import openinterpretability.cli as cli_mod
    import openinterpretability.cli.auditing.cli_review as cli_review_mod
    import openinterpretability.crossmodel.crossref as crossref_mod
    import openinterpretability.reproduction.reproduce as reproduce_mod
    from openinterpretability.core.schemas import FeatureIdentifier, ReviewMetrics

    metrics = ReviewMetrics(
        specificity=0.9,
        sensitivity=0.8,
        balanced_accuracy=0.85,
        counterfactual_reproduction=1.0,
        lookahead_consistent=True,
        independent_review=True,
        gates={"specificity": True, "sensitivity": True},
    )
    feat1 = FeatureIdentifier(model_name="m", dictionary="d", layer=1, feature_idx=5)
    feat2 = FeatureIdentifier(model_name="m", dictionary="d", layer=1, feature_idx=6)
    t1 = datetime(2026, 1, 1, tzinfo=UTC)
    t2 = datetime(2026, 1, 2, tzinfo=UTC)
    r_old = record.model_copy(
        update={
            "submission": record.submission.model_copy(update={"identifier": feat1}),
            "verdict": record.verdict.model_copy(update={"timestamp": t1, "metrics": metrics}),
        }
    )
    r_new = r_old.model_copy(
        update={"verdict": r_old.verdict.model_copy(update={"timestamp": t2, "notes": "first"})}
    )
    r_same_ts = r_old.model_copy(
        update={"verdict": r_old.verdict.model_copy(update={"timestamp": t2, "notes": "later"})}
    )
    r_older_after = r_old.model_copy(
        update={"verdict": r_old.verdict.model_copy(update={"timestamp": t1})}
    )
    r_no_verdict = r_old.model_copy(update={"verdict": None})
    r_no_metrics = r_old.model_copy(
        update={"verdict": r_old.verdict.model_copy(update={"metrics": None})}
    )
    r_no_url = record.model_copy(
        update={
            "submission": record.submission.model_copy(update={"identifier": feat2}),
            "verdict": record.verdict.model_copy(update={"timestamp": t1, "metrics": metrics}),
        }
    )

    def fake_archive(w):
        assert w == tmp_path
        return [
            (Path("a"), record),
            (Path("b"), r_no_verdict),
            (Path("c"), r_no_metrics),
            (Path("d"), r_no_url),
            (Path("e"), r_old),
            (Path("f"), r_new),
            (Path("g"), r_same_ts),
            (Path("h"), r_older_after),
        ]

    monkeypatch.setattr(wiki_mod, "load_archive_paths", fake_archive)

    def fake_url(d, layer, idx):
        assert (d, layer) == ("d", 1)
        return f"https://np/{d}/{layer}/{idx}" if idx == 5 else None

    monkeypatch.setattr(crossref_mod, "latent_url", fake_url)
    newest = cli_neuronpedia._newest_latent_records(tmp_path)
    assert list(newest.keys()) == [feat1.slug]
    assert newest[feat1.slug].verdict.timestamp == t2
    assert newest[feat1.slug].verdict.notes == "first"

    def fake_explanations_none(d, layer, idx):
        assert (d, layer, idx) == ("d", 1, 5)
        return

    monkeypatch.setattr(crossref_mod, "latent_explanations", fake_explanations_none)
    with pytest.raises(click.ClickException) as exc:
        cli_neuronpedia._row(r_new, tmp_path / "u", "rev/m", {}, "cpu")
    assert exc.value.message == f"could not read Neuronpedia for {feat1}; try again later"

    def fake_explanations_some(d, layer, idx):
        assert (d, layer, idx) == ("d", 1, 5)
        return ["x"]

    monkeypatch.setattr(crossref_mod, "latent_explanations", fake_explanations_some)
    monkeypatch.setattr(
        crossref_mod, "machine_explanation", lambda f: None if f == ["x"] else "bad"
    )
    assert cli_neuronpedia._row(r_new, tmp_path / "u", "rev/m", {}, "cpu") is None

    theirs = SimpleNamespace(description="np desc", explainer="gpt4")

    def fake_machine(f):
        assert f == ["x"]
        return theirs

    monkeypatch.setattr(crossref_mod, "machine_explanation", fake_machine)

    def fake_exp_id(rec):
        assert rec is r_new
        return "exp-1"

    monkeypatch.setattr(wiki_mod, "experiment_id", fake_exp_id)
    row_runners: dict = {}

    def spy_verdict_none(rec, sub_arg, udir, rmod, rdict, dev):
        assert rec is r_new
        assert sub_arg.submitting_agent_model == "neuronpedia/gpt4"
        assert udir == tmp_path / "u"
        assert rmod == "rev/m"
        assert rdict is row_runners
        assert dev == "cpu"
        return

    monkeypatch.setattr(cli_neuronpedia, "_verdict", spy_verdict_none)
    row_pending = cli_neuronpedia._row(r_new, tmp_path / "u", "rev/m", row_runners, "cpu")
    assert row_pending.slug == feat1.slug
    assert row_pending.experiment_id == "exp-1"
    assert row_pending.url == "https://np/d/1/5"
    assert row_pending.agent_status == r_new.verdict.status
    assert row_pending.agent_explanation == r_new.submission.natural_language_explanation
    assert row_pending.neuronpedia_explanation == "np desc"
    assert row_pending.explainer == "gpt4"
    assert row_pending.reviewer_model is None
    assert row_pending.neuronpedia is None
    assert row_pending.agent == nr_mod.side(r_new.verdict.metrics)

    def spy_verdict_done(rec, sub_arg, udir, rmod, rdict, dev):
        assert rec is r_new and sub_arg is not None
        return r_new.verdict

    monkeypatch.setattr(cli_neuronpedia, "_verdict", spy_verdict_done)
    row_done = cli_neuronpedia._row(r_new, tmp_path / "u", "rev/m", row_runners, "cpu")
    assert row_done.reviewer_model == "rev/m"
    assert row_done.neuronpedia == nr_mod.side(r_new.verdict.metrics)

    monkeypatch.undo()
    unit_dir = tmp_path / "nested" / "unit"
    sub = cli_neuronpedia.baseline_submission(r_new, theirs)
    prompt_calls = []

    def fake_write_prompt(s, p, n, full_snippets=True):
        prompt_calls.append((s, p, n, full_snippets))
        p.write_text("prompt")

    refused = []
    monkeypatch.setattr(cli_review_mod, "refuse_unisolated", lambda p: refused.append(p))

    def fake_pinned(rec):
        assert rec is r_new
        return ("revA", "float32")

    monkeypatch.setattr(reproduce_mod, "pinned_environment", fake_pinned)
    loaded_runners = []

    def fake_load(ident, device, pinned, revision):
        loaded_runners.append((ident, device, pinned, revision))
        return "fake-runner"

    monkeypatch.setattr(cli_mod, "_load_unit_runner", fake_load)
    reviewed = []

    class FakeReviewer:
        def __init__(self, model):
            self.model = model

        def review(self, s, runner, probes=None):
            reviewed.append((self.model, s, runner, probes))
            return r_new.verdict

    monkeypatch.setattr(reviewer_mod, "ReviewerAgent", FakeReviewer)
    monkeypatch.setattr(cli_review_mod, "write_review_prompt", fake_write_prompt)
    assert cli_neuronpedia._verdict(r_new, sub, unit_dir, "rev/m", {}, "cpu") is None
    assert len(prompt_calls) == 1
    assert prompt_calls[0][0] is sub
    assert prompt_calls[0][1] == unit_dir / "review.prompt.md"
    assert prompt_calls[0][2] == cli_neuronpedia.N_PROBES
    assert prompt_calls[0][3] is False
    assert refused == []
    assert "submission.json" in [p.name for p in unit_dir.iterdir()]
    assert (unit_dir / "submission.json").read_text() == sub.model_dump_json(indent=2)

    assert cli_neuronpedia._verdict(r_new, sub, unit_dir, "rev/m", {}, "cpu") is None
    assert len(prompt_calls) == 1

    probes = [
        reviewer_mod.AdversarialProbe(text=f"p{i}", expected_active=i % 2 == 0, rationale="r")
        for i in range(10)
    ]
    probes_file = unit_dir / "review.probes.json"
    probes_file.write_text(reviewer_mod.ProbeSet(probes=probes).model_dump_json())
    runners: dict = {}
    verdict1 = cli_neuronpedia._verdict(r_new, sub, unit_dir, "rev/m", runners, "cpu")
    assert verdict1 == r_new.verdict
    assert refused == [probes_file]
    assert loaded_runners == [(sub.identifier, "cpu", "float32", "revA")]
    assert ("m", "revA", "float32") in runners
    assert reviewed == [("rev/m", sub, "fake-runner", probes)]
    assert f"Measuring the probes for {sub.identifier}…" in capsys.readouterr().err
    assert "verdict.json" in [p.name for p in unit_dir.iterdir()]
    saved_text = (unit_dir / "verdict.json").read_text()
    assert saved_text == json.dumps(json.loads(r_new.verdict.model_dump_json()), indent=2)

    cached_v = cli_neuronpedia._verdict(r_new, sub, unit_dir, "rev/m", runners, "cpu")
    assert cached_v == r_new.verdict
    assert len(reviewed) == 1

    (unit_dir / "verdict.json").unlink()
    cli_neuronpedia._verdict(r_new, sub, unit_dir, "rev/m", runners, "cpu")
    assert len(loaded_runners) == 1

    monkeypatch.setattr(
        cli_neuronpedia, "_newest_latent_records", lambda _w: {"b": r_new, "a": r_old}
    )
    row_order = []

    def fake_row(rec, udir, rmod, rdict, dev):
        row_order.append((udir.name, rmod, dev))
        return row_pending if udir.name == "a" else None

    monkeypatch.setattr(cli_neuronpedia, "_row", fake_row)
    monkeypatch.setattr(nr_mod, "report", lambda rows: f"REPORT:{len(rows)}")
    out_base = tmp_path / "sub" / "cmp"
    res = CliRunner().invoke(
        cli_mod.cli,
        [
            "neuronpedia-review",
            "--wiki-dir",
            str(tmp_path),
            "--work-dir",
            str(tmp_path / "work"),
            "--reviewer-model",
            "external/test-m",
            "--out",
            str(out_base),
        ],
    )
    assert res.exit_code == 0, res.output
    assert row_order == [("a", "external/test-m", "auto"), ("b", "external/test-m", "auto")]
    assert out_base.with_suffix(".md").read_text() == "REPORT:1"
    assert out_base.with_suffix(".jsonl").read_text() == row_pending.model_dump_json() + "\n"
    assert "REPORT:1" in res.output
    assert f"1 latents await probe sets under {tmp_path / 'work'}." in res.output
    assert f"Wrote {out_base.with_suffix('.jsonl')} and {out_base.with_suffix('.md')}" in res.output

    monkeypatch.setattr(cli_neuronpedia, "_row", lambda *_a: row_done)
    res2 = CliRunner().invoke(
        cli_mod.cli,
        [
            "neuronpedia-review",
            "--wiki-dir",
            str(tmp_path),
            "--work-dir",
            str(tmp_path / "work"),
            "--reviewer-model",
            "external/test-m",
            "--out",
            str(out_base),
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert "latents await probe sets" not in res2.output


def test_hubs_identifier_layer_norms_norm_row_and_hub_line(monkeypatch):
    head_unit = SimpleNamespace(is_head=True, model="m", layer=2, idx=3)
    ident = hubs.identifier(head_unit)
    assert ident.center == "head"
    assert ident.slug == "m/L2/H3/HUB"

    linear = torch.nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[3.0, 0.0, 1.0], [4.0, 5.0, 0.0]]))
    loaded_seen = []

    @contextlib.contextmanager
    def spy_loaded(mod):
        loaded_seen.append(mod)
        yield

    import openinterpretability.harness.memory as mem_mod

    monkeypatch.setattr(mem_mod, "loaded", spy_loaded)
    runner = SimpleNamespace(down_proj=lambda _l: linear)
    norms = hubs.layer_norms(runner, 0, "neuron")
    assert loaded_seen == [linear]
    assert torch.allclose(norms, torch.tensor([5.0, 5.0, 1.0]))

    monkeypatch.setattr(
        hubs, "layer_norms", lambda *_a: torch.tensor([1 / 3, 2 / 3, 7 / 9], dtype=torch.float64)
    )
    row = hubs.norm_row(
        None, HubIdentifier(model_name="m", layer=0, center="neuron", index=1), "2026-11-17"
    )
    assert row.norm == round(2 / 3, 6)
    assert row.layer_median == round(2 / 3, 6)
    assert row.percentile == round(1 / 3, 6)

    line_on = hubs.hub_line(
        {
            "hub": "m/L0/N1/HUB",
            "href": "models/m/hubs/L0-N1.html",
            "active_share": 0.5,
            "default_on": True,
            "norm": 12.3,
            "layer_median": 4.5,
            "percentile": 0.8,
        }
    )
    assert ": default-on, active on 50% of its scan; output norm 12.3" in line_on

    line_off = hubs.hub_line(
        {
            "hub": "m/L0/N1/HUB",
            "href": "models/m/hubs/L0-N1.html",
            "active_share": 0.25,
            "default_on": False,
        }
    )
    assert "not default-on, active on 25% of its scan." in line_off


def test_audit_options_cache_resolve_steps_scan_and_reuse():
    assert isinstance(audit_options.open_scan_cache(True), LayerCache)
    assert audit_options.open_scan_cache(False) is None

    assert audit_options.resolve_unit(None, None, None, None, 0, None) == "feature"
    assert audit_options.resolve_unit(None, None, None, None, None, "d") == "feature"
    with pytest.raises(
        click.UsageError, match=r"^--neuron and --pole are for neurons; a head has neither\.$"
    ):
        audit_options.resolve_unit("head", 0, None, None, None, None)
    with pytest.raises(
        click.UsageError, match=r"^--neuron and --pole are for neurons; a head has neither\.$"
    ):
        audit_options.resolve_unit("head", None, "positive", None, None, None)
    with pytest.raises(click.UsageError, match=r"^--head needs --unit head \(or no --unit\)\.$"):
        audit_options.resolve_unit("neuron", None, None, 0, None, None)
    with pytest.raises(
        click.UsageError,
        match=r"^--feature and --dictionary need --unit feature \(or no --unit\)\.$",
    ):
        audit_options.resolve_unit("neuron", None, None, None, 0, None)

    audit_options.check_steps(Path("e"), Path("h"), None, Path("s"), "m")
    audit_options.check_steps(None, None, Path("o"), None, None)
    with pytest.raises(click.UsageError, match=r"^--evidence and --hypothesis go together\.$"):
        audit_options.check_steps(Path("e"), None, None, None, "m")
    with pytest.raises(
        click.UsageError,
        match=r"^--supersedes goes on the step that writes the submission \(with --hypothesis\)\.$",
    ):
        audit_options.check_steps(None, None, Path("o"), Path("s"), None)
    with pytest.raises(
        click.UsageError,
        match=r"^--evidence-out scans; --evidence reuses a scan\. Pick one\.$",
    ):
        audit_options.check_steps(Path("e"), Path("h"), Path("o"), None, "m")
    with pytest.raises(
        click.UsageError,
        match=r"^--agent-model is required with --hypothesis: name the model that wrote it\.$",
    ):
        audit_options.check_steps(Path("e"), Path("h"), None, None, None)

    audit_options.check_scan(None, "m", 4, 4)
    audit_options.check_scan(Path("e"), None, None, None)
    with pytest.raises(
        click.UsageError, match=r"^--stride needs --window-tokens, and can't exceed it\.$"
    ):
        audit_options.check_scan(None, "m", 5, 4)
    with pytest.raises(
        click.UsageError, match=r"^--stride needs --window-tokens, and can't exceed it\.$"
    ):
        audit_options.check_scan(None, "m", 4, None)
    with pytest.raises(
        click.UsageError, match=r"^--model is required unless --evidence is given\.$"
    ):
        audit_options.check_scan(None, None, None, None)

    audit_options.check_reuse(None, Path("e"), True)
    audit_options.check_reuse(Path("r"), None, False)
    with pytest.raises(
        click.UsageError, match=r"^--reuse-scan replaces a scan; --evidence already skips it\.$"
    ):
        audit_options.check_reuse(Path("r"), Path("e"), False)
    with pytest.raises(
        click.UsageError, match=r"^--reuse-scan needs a chosen unit, not --random\.$"
    ):
        audit_options.check_reuse(Path("r"), None, True)


def test_answer_prompts_reviewer_prompt_exact_text():
    claim = AnswerClaim(
        model_name="Qwen/Qwen2.5-0.5B",
        prompt="The capital of France is",
        position=4,
        answer=" Paris",
        sources=["France", "capital"],
        route=["L2/H6", "L3/N7+"],
        roles={"L2/H6": "copies country"},
        explanation="The head copies the country and the neuron writes Paris.",
        corrupted="The capital of Poland is",
        counterfactuals=[
            Counterfactual(prompt="The capital of Italy is", expect="changed", why="country"),
            Counterfactual(prompt="The capital of Spain is", expect="changed", why="country"),
            Counterfactual(prompt="In France the capital is", expect="kept", why="same"),
            Counterfactual(prompt="The capital city of France is", expect="kept", why="same"),
        ],
        attempt=1,
        submitting_agent_model="test/model",
    )
    out = answer_prompts.reviewer_prompt("probes.json", claim)
    template = {
        "prompts": [{"prompt": "<a prompt>", "expect": "changed", "why": "<why>"}],
        "corrupted": ["<the prompt with the sources changed>", "<another>"],
        "separating": [
            {
                "prompt": "<one of `corrupted`>",
                "rival": "<the strongest other route, in one sentence>",
                "claim_answer": "<the claim's answer there>",
                "rival_answer": "<the rival's answer there>",
                "why": "<why each route predicts its answer>",
            }
        ],
        "reviewer_agent_model": "<your model id>",
    }
    expected_told = "\n".join(
        [
            "After this prompt, the model answers ' Paris' by this route:",
            "",
            "The capital of France is",
            "",
            "- Sources: France, capital",
            "- Route: L2/H6 → L3/N7+",
            "- L2/H6: copies country",
            "- L3/N7+: (no role given)",
            "",
            "The head copies the country and the neuron writes Paris.",
            "",
            "The proposer's own prompts (don't repeat them):",
            "- 'The capital of Italy is': changed",
            "- 'The capital of Spain is': changed",
            "- 'In France the capital is': kept",
            "- 'The capital city of France is': kept",
            "",
            "The proposer's corrupted prompt (don't repeat it):",
            "The capital of Poland is",
        ]
    )
    assert out.startswith("# Review an answer claim: Qwen/Qwen2.5-0.5B\n\n")
    assert "\nThe proposer's claim, as it wrote it:\n\n" in out
    assert expected_told in out
    assert f"\n\n{FENCE_RULE}\n\n## Your task" in out
    expected_tail = "\n".join(
        [
            "## Your task",
            "",
            "Write 10–30 prompts meant to break the claim. For each, say what the claim",
            "predicts: `kept` (the answer",
            "stays the model's top token) or `changed`. Test the claim's edges: other sources",
            "that the route should carry the same way, sources it should not carry, distractors,",
            "changed word order, and prompts where the answer is likely for another reason.",
            "You will never see the results.",
            "",
            "Also write 2–3 corrupted prompts of your own (`corrupted`). Each is the claim's",
            "prompt with its sources changed so that the answer should change, and it must have",
            "the prompt's token count: swap a source word for another word of the same form.",
            "The route must carry the answer's change from each of them, so choose ones that",
            "test the claim, not ones that make it pass. The harness checks the token counts and",
            "sends the file back if one is wrong.",
            "",
            "At least one corrupted prompt must separate the claim from a rival. First name the",
            "strongest rival route: another way to get the same answer that also fits the claim's",
            "evidence. Then change the sources so that the claim and the rival predict different",
            "answers. For example, a claim says that the route adds the numbers in `2 + 3 =`. A",
            "rival counts up from the last number and predicts ` 4` there. On `6 + 1 =`, the claim",
            "predicts ` 7` and the rival ` 2`. Choose a prompt on which you expect the model to",
            "give the claim's answer. No claim can be VERIFIED without one that the model",
            "follows, so two or three separating prompts are safer than one. List each in",
            "`corrupted`, and again in `separating` with the rival and both predicted answers.",
            "Each answer is one token, with its leading space. The harness sends back a file with",
            "no `separating` entry.",
            "",
            "Write them as JSON to `probes.json`:",
            "",
            "```json",
            json.dumps(template, indent=1),
            "```",
        ]
    )
    assert out.endswith(expected_tail)
    custom = answer_prompts.reviewer_prompt("p.json", claim, "my/model")
    assert '"reviewer_agent_model": "my/model"' in custom
