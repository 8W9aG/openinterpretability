"""Private Click option helpers for :mod:`openinterpretability.cli.auditing.cli_evidence`."""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import (
    contributor_option,
    recorded_model_option,
    wiki_dir_option,
    with_model_options,
)
from openinterpretability.corpora.corpus import DEFAULT_SAMPLE_SEED, DEFAULT_SAMPLE_TOKENS
from openinterpretability.scans.audit_options import (
    inverse_option,
    mock_review_options,
    reuse_scan_option,
    scan_cache_option,
    selection_option,
    top_k_option,
)

_AUDIT_UNIT_OPTIONS = (
    (
        ("--model", "model_name"),
        {"help": "Hugging Face repo, e.g. Qwen/Qwen2.5-0.5B. Required unless --evidence."},
    ),
    (("--layer",), {"type": int, "help": "Required unless --random."}),
    (("--neuron",), {"type": int, "help": "Required unless --random or --head."}),
    (
        ("--pole",),
        {"type": click.Choice(["positive", "negative"]), "help": "Default: positive."},
    ),
    (
        ("--head",),
        {
            "type": int,
            "help": "Audit this attention head of --layer instead of a neuron "
            "(implies --unit head).",
        },
    ),
    (
        ("--feature",),
        {
            "type": int,
            "help": "Audit this latent of --dictionary on --layer instead of a neuron "
            "(implies --unit feature).",
        },
    ),
    (
        ("--dictionary",),
        {
            "help": "Sparse dictionary (transcoder or SAE) whose latent to audit, e.g. "
            "gpt2-small-transcoders or gemma-scope-2b-mlp-saes; it implies --model. See "
            "openinterpretability/harness/dictionaries.py.",
        },
    ),
    (
        ("--superposition", "superposition_file"),
        {
            "type": click.Path(exists=True, dir_okay=False, path_type=Path),
            "help": "Audit the superposition that this JSON file defines: {model, layer, "
            "members: [{neuron_idx, weight}], method, source}. It implies --model and --layer.",
        },
    ),
    (
        ("--unit",),
        {
            "type": click.Choice(["neuron", "head", "feature"]),
            "help": "What --random samples: an MLP neuron pole (default), an attention head, "
            "or a latent of --dictionary (the learned-basis baseline).",
        },
    ),
    (
        ("--random", "random_pick"),
        {
            "is_flag": True,
            "help": "Sample unspecified layer/neuron/pole (or head) uniformly: the unbiased "
            "selection.",
        },
    ),
    (("--seed",), {"type": int, "help": "Seed for --random (recorded in provenance)."}),
    (
        ("--corpus",),
        {
            "type": click.Path(exists=True, path_type=Path),
            "help": "Text file (one snippet per line) or .jsonl with a 'text' field. "
            "Default: ./corpus.jsonl, the registry's scan corpus (see the README).",
        },
    ),
    (
        ("--max-tokens",),
        {
            "default": DEFAULT_SAMPLE_TOKENS,
            "show_default": True,
            "type": click.IntRange(0),
            "help": "Scan a seeded sample of whole documents with at most this many tokens, "
            "so the scan's cost and scale don't grow with the corpus (recorded in provenance). "
            "0 scans every document.",
        },
    ),
    (
        ("--sample-seed",),
        {
            "default": DEFAULT_SAMPLE_SEED,
            "show_default": True,
            "type": int,
            "help": "Seed for the --max-tokens sample. Keep the default so audits of one corpus "
            "read the same documents.",
        },
    ),
)

_AUDIT_WINDOW_OPTIONS = (
    (
        ("--full-snippets",),
        {
            "is_flag": True,
            "help": "Show the proposer whole scanned documents, without windowing or dropping "
            "near-duplicates: the prompt before trimming, for A/B comparison.",
        },
    ),
    (
        ("--token-change",),
        {
            "is_flag": True,
            "help": "Steer the unit to a fixed next-token KL on 32 corpus prompts, and show "
            "the proposer the tokens whose mean logits rise and fall most (TokenChange, "
            "#7334). Off by default, for A/B comparison. A head gets none.",
        },
    ),
    (
        ("--window-tokens",),
        {
            "type": click.IntRange(2),
            "help": "Scan each document as overlapping windows of this many tokens "
            "(≥ 512 recommended) instead of whole. Top examples are then windows. "
            "Default: whole documents.",
        },
    ),
    (
        ("--stride",),
        {
            "type": click.IntRange(1),
            "help": "Tokens between window starts (default: half of --window-tokens). Each "
            "token counts once, with at least --window-tokens minus --stride tokens of context.",
        },
    ),
)

_AUDIT_IO_OPTIONS = (
    (
        ("--evidence-out",),
        {
            "type": click.Path(dir_okay=False, path_type=Path),
            "help": "Scan only: write the evidence to this JSON file and the proposer's prompt "
            "next to it (<name>.prompt.md), then exit. Answer the prompt, then run with "
            "--evidence.",
        },
    ),
    (
        ("--evidence", "evidence_file"),
        {
            "type": click.Path(exists=True, dir_okay=False, path_type=Path),
            "help": "Evidence from --evidence-out; skips the scan. Requires --hypothesis.",
        },
    ),
    (
        ("--hypothesis", "hypothesis_file"),
        {
            "type": click.Path(exists=True, dir_okay=False, path_type=Path),
            "help": "HypothesisDraft JSON answering the --evidence-out prompt. No LLM is called.",
        },
    ),
    (
        ("--sister-of", "sister_file"),
        {
            "type": click.Path(exists=True, dir_okay=False, path_type=Path),
            "help": "A sister-neuron study: the archived VERIFIED record of a pole in another "
            "model whose explanation this pole is tested on, unchanged. Give it to both steps.",
        },
    ),
    (
        ("--sisters/--no-sisters",),
        {
            "default": True,
            "show_default": True,
            "help": "Show the proposer the pole's sister neurons in other models that this "
            "registry has studied (`open-interpretability sisters`), with their explanations.",
        },
    ),
)

_AUDIT_OUTPUT_OPTIONS = (
    (
        ("--supersedes", "superseded_file"),
        {
            "type": click.Path(exists=True, dir_okay=False, path_type=Path),
            "help": "Archived record (wiki/experiments/<slug>/<id>.json) this submission revises, "
            "e.g. a NEEDS_REVISION one. Recorded in the submission; it must be on the same unit.",
        },
    ),
    (
        ("--out",),
        {
            "type": click.Path(path_type=Path),
            "help": "Output JSON (default: submissions/<slug>.json)",
        },
    ),
)


_AUDIT_DECORATORS = (
    *(click.option(*args, **kwargs) for args, kwargs in _AUDIT_UNIT_OPTIONS),
    top_k_option,
    *(click.option(*args, **kwargs) for args, kwargs in _AUDIT_WINDOW_OPTIONS),
    scan_cache_option,
    click.option(
        "--agent-model",
        default=None,
        callback=recorded_model_option,
        help="Proposer. LiteLLM model string, or external/<name> to answer a prompt file. "
        "With --hypothesis, the name recorded for whoever wrote it "
        "(e.g. external/claude-opus-5-5).",
    ),
    contributor_option("proposer"),
    *(click.option(*args, **kwargs) for args, kwargs in _AUDIT_IO_OPTIONS),
    reuse_scan_option,
    *(click.option(*args, **kwargs) for args, kwargs in _AUDIT_OUTPUT_OPTIONS),
    wiki_dir_option(
        "Registry root. A --random draw the scan stops on (dead or default-on) is recorded "
        "in draws/<slug>/, as an outcome of random selection. A chosen unit is recorded in "
        "stops/<slug>/. Pass --wiki-dir '' to skip."
    ),
    selection_option,
    inverse_option,
    mock_review_options,
    with_model_options,
)


def _audit_options(command):
    """Attach every ``audit`` Click option to ``command``.

    Args:
        command: Click command function to decorate.
    """
    # Apply decorators bottom-up so Click lists options in top-to-bottom order.
    for decorator in reversed(_AUDIT_DECORATORS):
        command = decorator(command)
    return command
