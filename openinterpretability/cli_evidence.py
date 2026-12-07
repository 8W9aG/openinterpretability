"""``open-interpretability audit`` and its helpers: scan caching and prompt/answer files.

Corpus loading and the scan itself are in :mod:`openinterpretability.evidence`.
"""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.audit_options import (  # noqa: F401  (re-exported)
    check_reuse,
    check_scan,
    check_steps,
    inverse_option,
    inverse_preamble,
    mock_review_options,
    open_scan_cache,
    read_superposition,
    resolve_unit,
    reuse_scan_option,
    scan_cache_option,
    selection_option,
    top_k_option,
)
from openinterpretability.cli import (
    cli,
    contributor_option,
    recorded_model_option,
    wiki_dir_option,
    with_model_options,
)
from openinterpretability.corpus import DEFAULT_SAMPLE_SEED, DEFAULT_SAMPLE_TOKENS
from openinterpretability.evidence import (  # noqa: F401  (re-exported)
    ScanRequest,
    Unauditable,
    read_corpus,
    scan_evidence,
    sha256,
)

REGISTRY_CORPUS = Path("corpus.jsonl")


def load_superseded(path: Path):
    """The archived, reviewed record that ``audit --supersedes`` names."""
    from openinterpretability.core.schemas import AuditRecord

    try:
        record = AuditRecord.model_validate_json(path.read_text())
    except ValueError as exc:
        raise click.BadParameter(f"not an audit record: {exc}", param_hint="--supersedes") from exc
    if record.verdict is None:
        raise click.BadParameter("that record has no verdict yet", param_hint="--supersedes")
    return record


def answer_path(prompt_path: Path, suffix: str) -> Path:
    """``review.prompt.md`` or ``review.md`` -> ``review<suffix>``."""
    name = prompt_path.name.removesuffix(".md").removesuffix(".prompt")
    return prompt_path.with_name(name + suffix)


def with_costs(provenance, *parts):
    """``provenance`` with ``parts`` merged into its costs; unchanged if it is ``None``."""
    from openinterpretability.core.costs import merge

    if provenance is None:
        return None
    return provenance.model_copy(update={"costs": merge(provenance.costs, *parts)})


def record_draw(exc: Unauditable, random_pick: bool, wiki_dir: Path) -> None:
    """Keep a unit the scan stopped on, so that the registry shows the attempt.

    Random-selection statistics count a random draw. A chosen unit gets a stop record and a
    page instead, which those statistics do not read.
    """
    from openinterpretability.builder.wiki import write_stop_page
    from openinterpretability.cli import _skip_wiki
    from openinterpretability.core.draws import write_draw

    if exc.draw is None or _skip_wiki(wiki_dir):
        return
    outcome = exc.draw.outcome.replace("_", "-")
    if random_pick:
        click.echo(f"Recorded the {outcome} draw: {write_draw(exc.draw, wiki_dir)}", err=True)
    else:
        click.echo(f"Recorded the {outcome} stop: {write_stop_page(exc.draw, wiki_dir)}", err=True)


def proposer_context(evidence, wiki_dir: Path, sisters: bool, sister_file=None, superseded=None):
    """Return what other research links to the unit, for the proposer.

    Its partners (#3240), studied sisters, and the earlier attempts on it: from the
    superseded record, or from the wiki when no record is superseded (#8912). A sister
    study: its brief.
    """
    from openinterpretability.cli_review import partners_text, sisters_text
    from openinterpretability.revision import previous_attempt, unit_history
    from openinterpretability.sisters import sister_brief

    if sister_file:
        return sister_brief(load_sister(sister_file, evidence.identifier))
    related = sisters_text(evidence.identifier, wiki_dir, "proposer") if sisters else ""
    if superseded:
        tail = previous_attempt(superseded, wiki_dir)  # #4485: earlier turns
    else:
        tail = unit_history(evidence.identifier.slug, wiki_dir)
    return partners_text(evidence, wiki_dir) + related + tail


def load_sister(path: Path, unit):
    """The record ``audit --sister-of`` names, checked against the audited ``unit``."""
    from openinterpretability.sisters import load_sister_source

    try:
        return load_sister_source(path, unit)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--sister-of") from exc


def write_evidence(evidence, path: Path, full_snippets: bool = False, related: str = "") -> None:
    """Write ``evidence`` to ``path`` with this run's costs, and the proposer prompt beside it."""
    from openinterpretability.agents.proposer import HypothesisDraft, ProposerAgent
    from openinterpretability.core import costs

    evidence = evidence.model_copy(
        update={"provenance": with_costs(evidence.provenance, costs.measured())}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(evidence.model_dump_json(indent=2))
    prompt_path = path.with_suffix(".prompt.md")
    answer_path = path.with_suffix(".hypothesis.json")
    task = inverse_preamble(evidence) + ProposerAgent.proposal_prompt(
        evidence.identifier,
        evidence.top_examples,
        evidence.vocabulary_lens,
        evidence.confounds,
        evidence.correlated_neurons,
        evidence.head_profile,
        evidence.input_attribution,
        evidence.dictionary_profile,
        bool(evidence.first_token_floor),
        full_snippets,
        related,
        superposition_profile=evidence.superposition_profile,
        manifold=evidence.manifold,
        histogram=evidence.activation_histogram,
        weak_sample=evidence.weak_band_examples,
    )
    prompt_path.write_text(ProposerAgent.render_prompt(HypothesisDraft, task, answer_path))
    click.echo(f"Unit: {evidence.identifier}")
    click.echo(f"Wrote {path}")
    click.echo(f"Proposer prompt: {prompt_path} (answer in {answer_path})")


@cli.command()
@click.option(
    "--model",
    "model_name",
    help="Hugging Face repo, e.g. Qwen/Qwen2.5-0.5B. Required unless --evidence.",
)
@click.option("--layer", type=int, help="Required unless --random.")
@click.option("--neuron", type=int, help="Required unless --random or --head.")
@click.option("--pole", type=click.Choice(["positive", "negative"]), help="Default: positive.")
@click.option(
    "--head",
    type=int,
    help="Audit this attention head of --layer instead of a neuron (implies --unit head).",
)
@click.option(
    "--feature",
    type=int,
    help="Audit this latent of --dictionary on --layer instead of a neuron (implies --unit "
    "feature).",
)
@click.option(
    "--dictionary",
    help="Sparse dictionary (transcoder or SAE) whose latent to audit, e.g. "
    "gpt2-small-transcoders or gemma-scope-2b-mlp-saes; it implies --model. See "
    "openinterpretability/harness/dictionaries.py.",
)
@click.option(
    "--superposition",
    "superposition_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Audit the superposition that this JSON file defines: {model, layer, members: "
    "[{neuron_idx, weight}], method, source}. It implies --model and --layer.",
)
@click.option(
    "--unit",
    type=click.Choice(["neuron", "head", "feature"]),
    help="What --random samples: an MLP neuron pole (default), an attention head, or a "
    "latent of --dictionary (the learned-basis baseline).",
)
@click.option(
    "--random",
    "random_pick",
    is_flag=True,
    help="Sample unspecified layer/neuron/pole (or head) uniformly: the unbiased selection.",
)
@click.option("--seed", type=int, help="Seed for --random (recorded in provenance).")
@click.option(
    "--corpus",
    type=click.Path(exists=True, path_type=Path),
    help="Text file (one snippet per line) or .jsonl with a 'text' field. "
    "Default: ./corpus.jsonl, the registry's scan corpus (see the README).",
)
@click.option(
    "--max-tokens",
    default=DEFAULT_SAMPLE_TOKENS,
    show_default=True,
    type=click.IntRange(0),
    help="Scan a seeded sample of whole documents with at most this many tokens, so the "
    "scan's cost and scale don't grow with the corpus (recorded in provenance). "
    "0 scans every document.",
)
@click.option(
    "--sample-seed",
    default=DEFAULT_SAMPLE_SEED,
    show_default=True,
    type=int,
    help="Seed for the --max-tokens sample. Keep the default so audits of one corpus read "
    "the same documents.",
)
@top_k_option
@click.option(
    "--full-snippets",
    is_flag=True,
    help="Show the proposer whole scanned documents, without windowing or dropping "
    "near-duplicates: the prompt before trimming, for A/B comparison.",
)
@click.option(
    "--window-tokens",
    type=click.IntRange(2),
    help="Scan each document as overlapping windows of this many tokens (≥ 512 recommended) "
    "instead of whole. Top examples are then windows. Default: whole documents.",
)
@click.option(
    "--stride",
    type=click.IntRange(1),
    help="Tokens between window starts (default: half of --window-tokens). Each token counts "
    "once, with at least --window-tokens minus --stride tokens of context.",
)
@scan_cache_option
@click.option(
    "--agent-model",
    default=None,
    callback=recorded_model_option,
    help="Proposer. LiteLLM model string, or external/<name> to answer a prompt file. "
    "With --hypothesis, the name recorded for whoever wrote it (e.g. external/claude-opus-5-5).",
)
@contributor_option("proposer")
@click.option(
    "--evidence-out",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Scan only: write the evidence to this JSON file and the proposer's prompt next to "
    "it (<name>.prompt.md), then exit. Answer the prompt, then run with --evidence.",
)
@click.option(
    "--evidence",
    "evidence_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Evidence from --evidence-out; skips the scan. Requires --hypothesis.",
)
@click.option(
    "--hypothesis",
    "hypothesis_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="HypothesisDraft JSON answering the --evidence-out prompt. No LLM is called.",
)
@click.option(
    "--sister-of",
    "sister_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="A sister-neuron study: the archived VERIFIED record of a pole in another model "
    "whose explanation this pole is tested on, unchanged. Give it to both steps.",
)
@click.option(
    "--sisters/--no-sisters",
    default=True,
    show_default=True,
    help="Show the proposer the pole's sister neurons in other models that this registry "
    "has studied (`open-interpretability sisters`), with their explanations.",
)
@reuse_scan_option
@click.option(
    "--supersedes",
    "superseded_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Archived record (wiki/experiments/<slug>/<id>.json) this submission revises, e.g. a "
    "NEEDS_REVISION one. Recorded in the submission; it must be on the same unit.",
)
@click.option(
    "--out", type=click.Path(path_type=Path), help="Output JSON (default: submissions/<slug>.json)"
)
@wiki_dir_option(
    "Registry root. A --random draw the scan stops on (dead or default-on) is recorded "
    "in draws/<slug>/, as an outcome of random selection. A chosen unit is recorded in "
    "stops/<slug>/. Pass --wiki-dir '' to skip.",
)
@selection_option
@inverse_option
@mock_review_options
@with_model_options
def audit(  # long-function: a click command; ScanRequest takes one line per option
    model_name, layer, neuron, pole, head, feature, dictionary, superposition_file, unit,
    random_pick, seed, corpus, max_tokens, sample_seed, top_k, full_snippets, window_tokens,
    stride, use_scan_cache, selection, inverse, agent_model, contributor, evidence_out,
    evidence_file, hypothesis_file, sister_file, sisters, reuse_file, superseded_file, out,
    wiki_dir, mock_probes, mock_reviewer_model, device, dtype,
):  # fmt: skip
    """Scan a unit, get a hypothesis, and write a submission.

    The unit is a neuron pole, an attention head, a dictionary feature or a superposition.

    \b
    In one step, the proposer is an LLM (or external/<name>, answered through exchange/).
    In two steps, any agent can propose without an API key or a waiting process:
        open-interpretability audit --model M --random --evidence-out ev.json
        (answer ev.prompt.md by writing ev.hypothesis.json)
        open-interpretability audit --evidence ev.json --hypothesis ev.hypothesis.json \\
          --agent-model external/<model that wrote it>
    """
    unit = resolve_unit(unit, neuron, pole, head, feature, dictionary)
    superposition = None
    if superposition_file is not None:
        unit, model_name, layer, superposition = read_superposition(superposition_file, unit)
    if unit == "feature" and evidence_file is None:
        model_name = check_dictionary(dictionary, model_name, window_tokens)
    check_steps(
        evidence_file, hypothesis_file, evidence_out, superseded_file, agent_model,
        mock_probes, mock_reviewer_model,
    )  # fmt: skip
    check_reuse(reuse_file, evidence_file, random_pick)
    check_scan(evidence_file, model_name, stride, window_tokens)
    superseded = superseded_file and load_superseded(superseded_file)
    if evidence_file is not None:
        evidence, draft, runner, agent = load_answer(
            evidence_file, hypothesis_file, agent_model, device, dtype,
            mock_probes=mock_probes, mock_reviewer_model=mock_reviewer_model,
        )  # fmt: skip
    else:
        request = ScanRequest(
            model_name=model_name,
            unit=unit,
            layer=layer,
            neuron=neuron,
            pole=pole,
            head=head,
            feature=feature,
            dictionary=dictionary,
            superposition=superposition,
            random_pick=random_pick,
            seed=seed,
            corpus=scan_corpus(corpus),
            top_k=top_k,
            dtype=dtype,
            window_tokens=window_tokens,
            stride=stride,
            max_tokens=max_tokens,
            sample_seed=sample_seed,
            selection=selection,
            inverse=inverse,
        )
        runner, evidence = scan_or_record(request, use_scan_cache, wiki_dir, device, reuse_file)
        related = proposer_context(evidence, wiki_dir, sisters, sister_file, superseded)
        if evidence_out is not None:
            write_evidence(evidence, evidence_out, full_snippets, related)
            return
        agent, draft = ask_proposer(agent_model, evidence, full_snippets, related, runner=runner)
    from openinterpretability.cli_submission import refuse_repeat, write_submission

    if sister_file is None:  # a sister study's explanation is the sister's, by design
        refuse_repeat(draft.explanation, evidence.identifier.slug, wiki_dir, superseded)
    write_submission(agent, draft, runner, evidence, superseded, out, contributor, sister_file)


def check_dictionary(dictionary, model_name, window_tokens) -> str:
    """The model ``--dictionary`` is for, after checking it fits the scan's windows."""
    from openinterpretability.harness.dictionaries import dictionary_spec

    if dictionary is None:
        raise click.UsageError("--unit feature needs --dictionary.")
    try:
        spec = dictionary_spec(dictionary)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--dictionary") from exc
    if model_name not in (None, spec.model_name):
        raise click.UsageError(f"{dictionary} is a dictionary for {spec.model_name}.")
    limit = spec.context_tokens
    if limit and (window_tokens is None or window_tokens > limit):
        raise click.UsageError(
            f"{dictionary} only fits contexts of up to {limit} tokens; "
            f"scan with --window-tokens {limit}."
        )
    return spec.model_name


def scan_corpus(corpus: Path | None) -> Path:
    """Return the corpus to scan: ``--corpus``, else the registry's ``corpus.jsonl``.

    Never the built-in sample, whose ~552 tokens make a scan that says little.
    """
    if corpus is not None:
        return corpus
    if REGISTRY_CORPUS.exists():
        click.echo(f"Scanning {REGISTRY_CORPUS} (no --corpus given).", err=True)
        return REGISTRY_CORPUS
    raise click.UsageError(
        f"No --corpus given and no {REGISTRY_CORPUS} here. Build the registry's scan corpus "
        "with `open-interpretability corpus` (see the README), copy it in, or pass --corpus."
    )


def load_answer(
    evidence_file,
    hypothesis_file,
    agent_model,
    device,
    dtype,
    *,
    mock_probes=(),
    mock_reviewer_model=None,
):
    """Step two: the evidence, the external proposer's draft, the model and the agent."""
    from openinterpretability.agents.proposer import HypothesisDraft, ProposerAgent
    from openinterpretability.cli import _load_runner  # looked up per call, so tests can swap it
    from openinterpretability.core import costs
    from openinterpretability.core.schemas import ScanEvidence
    from openinterpretability.harness.units import attn_implementation
    from openinterpretability.mock_review import record_mock_review_costs

    evidence = ScanEvidence.model_validate_json(evidence_file.read_text())
    draft = HypothesisDraft.model_validate_json(hypothesis_file.read_text())
    prompt_file = evidence_file.with_suffix(".prompt.md")
    costs.add_external("proposer", agent_model, prompt_file, hypothesis_file)
    record_mock_review_costs(mock_probes, mock_reviewer_model)
    attn = attn_implementation(evidence.identifier)
    runner = _load_runner(evidence.identifier.model_name, device, dtype, None, attn)
    return evidence, draft, runner, ProposerAgent(agent_model)


def scan_or_record(request, use_scan_cache: bool, wiki_dir: Path, device, reuse_file=None):
    """Load the model and scan, or reuse ``reuse_file``'s scan; keep a unit the scan stops on."""
    from openinterpretability.cli import _load_runner  # looked up per call, so tests can swap it
    from openinterpretability.scan_reuse import reuse_scan

    attn = "eager" if request.unit == "head" else None  # heads need attention patterns
    runner = _load_runner(request.model_name, device, request.dtype, None, attn)
    if reuse_file is not None and (reused := reuse_scan(reuse_file, request, runner)):
        return runner, reused
    try:
        return runner, scan_evidence(runner, request, open_scan_cache(use_scan_cache))
    except Unauditable as exc:
        record_draw(exc, request.random_pick, wiki_dir)
        raise


def ask_proposer(agent_model, evidence, full_snippets: bool, related: str = "", runner=None):
    """Ask the LLM proposer for a hypothesis about ``evidence``'s unit."""
    from openinterpretability.agents.base import DEFAULT_MODEL
    from openinterpretability.agents.proposer import ProposerAgent

    agent = ProposerAgent(agent_model or DEFAULT_MODEL)
    click.echo(f"Asking {agent.model} for a hypothesis…", err=True)
    extra = {"runner": runner} if runner is not None else {}
    draft = agent.propose(
        evidence.identifier,
        evidence.top_examples,
        evidence.vocabulary_lens,
        evidence.confounds,
        evidence.correlated_neurons,
        evidence.head_profile,
        evidence.input_attribution,
        evidence.dictionary_profile,
        bool(evidence.first_token_floor),
        full_snippets,
        related,
        superposition_profile=evidence.superposition_profile,
        manifold=evidence.manifold,
        histogram=evidence.activation_histogram,
        weak_sample=evidence.weak_band_examples,
        **extra,
    )
    return agent, draft
