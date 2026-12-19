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
    selection,
    selection_option,
    top_k_option,
)
from openinterpretability.cli import cli
from openinterpretability.cli_evidence_helpers import _audit_options
from openinterpretability.evidence import (  # noqa: F401  (re-exported)
    ScanRequest,
    Unauditable,
    read_corpus,
    scan_evidence,
    sha256,
)

REGISTRY_CORPUS = Path("corpus.jsonl")


def load_superseded(path: Path):
    """The archived, reviewed record that ``audit --supersedes`` names.

    Args:
        path: JSON file of the archived audit record to supersede.
    """
    from openinterpretability.core.schemas import AuditRecord

    try:
        record = AuditRecord.model_validate_json(path.read_text())
    except ValueError as exc:
        raise click.BadParameter(f"not an audit record: {exc}", param_hint="--supersedes") from exc
    if record.verdict is None:
        raise click.BadParameter("that record has no verdict yet", param_hint="--supersedes")
    return record


def answer_path(prompt_path: Path, suffix: str) -> Path:
    """``review.prompt.md`` or ``review.md`` -> ``review<suffix>``.

    Args:
        prompt_path: Path to the prompt file.
        suffix: New filename suffix for the answer file.
    """
    name = prompt_path.name.removesuffix(".md").removesuffix(".prompt")
    return prompt_path.with_name(name + suffix)


def with_costs(provenance, *parts):
    """Return ``provenance`` with ``parts`` merged into its costs, or ``None`` if unset.

    Args:
        provenance: Provenance object to update, or ``None``.
        *parts: Cost records to merge into ``provenance.costs``.
    """
    from openinterpretability.core.costs import merge

    if provenance is None:
        return None
    return provenance.model_copy(update={"costs": merge(provenance.costs, *parts)})


def record_draw(exc: Unauditable, random_pick: bool, wiki_dir: Path) -> None:
    """Keep a unit the scan stopped on, so that the registry shows the attempt.

    Random-selection statistics count a random draw. A chosen unit gets a stop record and a
    page instead, which those statistics do not read.

    Args:
        exc: The ``Unauditable`` error carrying the stop draw to record.
        random_pick: True when the unit was selected at random (``--random`` or
            ``--selection random``).
        wiki_dir: Registry root directory where the draw or stop page goes.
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

    Args:
        evidence: Scan evidence for the unit being audited.
        wiki_dir: Registry root directory to read partners, sisters, and history from.
        sisters: Include studied sister neurons in the proposer context.
        sister_file: Optional archived record path from ``--sister-of``.
        superseded: Optional superseded ``AuditRecord`` from ``--supersedes``.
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
    """The record ``audit --sister-of`` names, checked against the audited ``unit``.

    Args:
        path: Archived record path passed to ``--sister-of``.
        unit: Identifier of the unit currently being audited.
    """
    from openinterpretability.sisters import load_sister_source

    try:
        return load_sister_source(path, unit)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--sister-of") from exc


def write_evidence(evidence, path: Path, full_snippets: bool = False, related: str = "") -> None:
    """Write ``evidence`` to ``path`` with this run's costs, and the proposer prompt beside it.

    Args:
        evidence: Scan evidence object to serialize.
        path: Output JSON path for the evidence. The prompt writes next to it.
        full_snippets: Show the proposer whole scanned documents without trimming.
        related: Related context text from partners, sisters, and prior attempts.
    """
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
        near_misses=evidence.near_misses,
        token_change=evidence.token_change,
    )
    prompt_path.write_text(ProposerAgent.render_prompt(HypothesisDraft, task, answer_path))
    click.echo(f"Unit: {evidence.identifier}")
    click.echo(f"Wrote {path}")
    click.echo(f"Proposer prompt: {prompt_path} (answer in {answer_path})")


@cli.command()
@_audit_options
def audit(  # long-function: a click command; ScanRequest takes one line per option
    model_name, layer, neuron, pole, head, feature, dictionary, superposition_file, unit,
    random_pick, seed, corpus, max_tokens, sample_seed, top_k, full_snippets, token_change,
    window_tokens, stride, use_scan_cache, selection, inverse, agent_model, contributor,
    evidence_out, evidence_file, hypothesis_file, sister_file, sisters, reuse_file,
    superseded_file, out, wiki_dir, mock_probes, mock_reviewer_model, device, dtype,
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

    \f
    Args:
        model_name: Hugging Face model repository name.
        layer: Target layer index.
        neuron: Target MLP neuron index.
        pole: Neuron activation pole (``positive`` or ``negative``).
        head: Attention head index to audit instead of a neuron.
        feature: Sparse dictionary latent index to audit instead of a neuron.
        dictionary: Sparse dictionary name whose latent to audit.
        superposition_file: JSON file defining a neuron superposition to audit.
        unit: Unit kind to sample under ``--random`` (``neuron``, ``head``, or ``feature``).
        random_pick: Sample unspecified unit coordinates uniformly at random.
        seed: Random seed for ``--random`` unit selection.
        corpus: Path to the corpus text or JSONL file to scan.
        max_tokens: Maximum tokens to sample from the corpus, or ``0`` for all.
        sample_seed: Random seed for corpus sampling under ``--max-tokens``.
        top_k: Number of top activating examples to collect.
        full_snippets: Show the proposer full documents without windowing or deduplication.
        token_change: Show the proposer the TokenChange tokens (#7334).
        window_tokens: Window size in tokens when scanning documents as windows.
        stride: Token step between overlapping scan windows.
        use_scan_cache: Read and write cached scan activations.
        selection: Unit selection rule name for the scan.
        inverse: Run the audit on the inverse-scan objective.
        agent_model: Proposer model string or ``external/<name>``.
        contributor: Contributor identifier recorded in provenance.
        evidence_out: Output JSON path when stopping after the scan step.
        evidence_file: Precomputed evidence JSON from ``--evidence-out``.
        hypothesis_file: ``HypothesisDraft`` JSON file answering the proposer prompt.
        sister_file: Archived ``VERIFIED`` sister-neuron record from ``--sister-of``.
        sisters: Show studied sister neurons in the proposer prompt.
        reuse_file: Earlier scan evidence file whose scan activations to reuse.
        superseded_file: Archived record that this submission revises.
        out: Output path for the generated submission JSON.
        wiki_dir: Registry root directory for recording draws, stops, and history.
        mock_probes: Probe files for mock-review cost accounting.
        mock_reviewer_model: Reviewer model name for mock-review cost accounting.
        device: Torch device for loading and running the model.
        dtype: Torch dtype name for model weights.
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
            token_change=token_change,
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
    """The model ``--dictionary`` is for, after checking it fits the scan's windows.

    Args:
        dictionary: Name of the sparse dictionary from ``--dictionary``.
        model_name: Model name from ``--model``, or ``None`` to infer from the dictionary.
        window_tokens: Window length from ``--window-tokens``, checked against context limit.
    """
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

    Args:
        corpus: Corpus path from ``--corpus``, or ``None`` to use ``corpus.jsonl``.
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
    """Step two: the evidence, the external proposer's draft, the model and the agent.

    Args:
        evidence_file: Evidence JSON path from ``--evidence``.
        hypothesis_file: ``HypothesisDraft`` JSON path from ``--hypothesis``.
        agent_model: External proposer model name recorded in provenance.
        device: Torch device for loading the model runner.
        dtype: Torch dtype name for loading the model runner.
        mock_probes: Probe files for mock-review cost accounting.
        mock_reviewer_model: Reviewer model name for mock-review cost accounting.
    """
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
    """Load the model and scan, or reuse ``reuse_file``'s scan, recording any stop.

    Then mine the near misses (:mod:`openinterpretability.near_misses`), and read the
    TokenChange tokens when ``request`` asks for them.

    Args:
        request: ``ScanRequest`` describing the unit and corpus scan settings.
        use_scan_cache: Read and write cached scan activations.
        wiki_dir: Registry root directory for recording draws or stop pages.
        device: Torch device for loading and running the model.
        reuse_file: Optional earlier scan file whose activations to reuse.
    """
    from openinterpretability.cli import _load_runner  # looked up per call, so tests can swap it
    from openinterpretability.evidence_lenses import with_token_change
    from openinterpretability.near_misses import with_near_misses
    from openinterpretability.scan_reuse import reuse_scan

    attn = "eager" if request.unit == "head" else None  # heads need attention patterns
    runner = _load_runner(request.model_name, device, request.dtype, None, attn)
    if reuse_file is not None and (reused := reuse_scan(reuse_file, request, runner)):
        evidence = reused
    else:
        try:
            evidence = scan_evidence(runner, request, open_scan_cache(use_scan_cache))
        except Unauditable as exc:
            random_draw = selection(request.random_pick, request.selection) == "random"
            record_draw(exc, random_draw, wiki_dir)
            raise
    evidence = with_near_misses(runner, request, evidence)
    return runner, with_token_change(runner, request, evidence)


def ask_proposer(agent_model, evidence, full_snippets: bool, related: str = "", runner=None):
    """Ask the LLM proposer for a hypothesis about ``evidence``'s unit.

    Args:
        agent_model: LiteLLM model string or ``external/<name>`` for the proposer.
        evidence: Scan evidence for the unit to propose a hypothesis on.
        full_snippets: Show the proposer full documents without trimming.
        related: Related context text from partners, sisters, and prior attempts.
        runner: Optional loaded model runner passed to the proposer.
    """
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
        near_misses=evidence.near_misses,
        token_change=evidence.token_change,
        **extra,
    )
    return agent, draft
