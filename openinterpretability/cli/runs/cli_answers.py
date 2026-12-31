"""``open-interpretability answers``: claims about how a model produces one answer (#4778).

The steps of one attempt, each run by a Claude Code agent or by hand:

1. ``answers propose-prompt`` writes the proposer's prompt from the newest explanation of
   the prompt and the earlier claims on it. The ``answer-proposer`` agent writes the claim.
2. ``answers check`` checks the claim's token counts and unit labels.
3. ``answers review-prompt`` writes the reviewer's prompt. It shows only the claim. The
   ``answer-reviewer`` agent writes the probes.
4. ``answers review`` measures the claim, decides it and writes the record to
   ``wiki/answers/``.

``answers knockout`` is a measure outside the steps (#5059). It blocks the attention from
the answer's position to each source, in a window of layers, and prints the answer's cut.
"""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import _load_runner, cli, wiki_dir_option, with_model_options
from openinterpretability.cli.runs.cli_patch import patch_options, patch_target
from openinterpretability.patches.session import patched


@cli.group(name="answers")
def answers_group() -> None:
    """Answer experiments: how a model produces one answer (docs/PROTOCOL.md §4).

    \f
    Examples:
        >>> sorted(answers_group.commands)
        ['check', 'knockout', 'propose-prompt', 'remeasure', 'review', 'review-prompt', 'space']
    """


def _read_claim(path: Path):
    """Load and validate an ``AnswerClaim`` from ``path``.

    Args:
        path: Path to the JSON claim file.
    """
    from openinterpretability.core.records.answer_records import AnswerClaim

    return AnswerClaim.model_validate_json(path.read_text(encoding="utf-8"))


@answers_group.command(name="propose-prompt")
@click.argument("prompt")
@click.option("--model", "model_name", required=True, help="Hugging Face id.")
@click.option("--position", default=-1, show_default=True)
@click.option("--answer", default=None, help="The answer token. Default: the explanation's.")
@click.option("--out-dir", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Default: answer-<prompt id> in the exchange folder.")  # fmt: skip
@wiki_dir_option()
def propose_prompt_command(prompt, model_name, position, answer, out_dir, wiki_dir) -> None:
    """Write the proposer's prompt for the next answer claim on PROMPT.

    \f
    Args:
        prompt: Input prompt text to explain.
        model_name: Hugging Face model ID.
        position: Token position index of the target answer.
        answer: Expected answer token, or None to use the newest explanation's answer.
        out_dir: Output folder for the prompt and claim files, or None for default.
        wiki_dir: Registry root directory.

    Raises:
        click.UsageError: The prompt has no answer token to use, or no attempt left.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> args = ["The sky is", "--model", "gpt2", "--answer", " blue",
        ...         "--out-dir", str(tmp / "work"), "--wiki-dir", str(tmp)]
        >>> CliRunner().invoke(propose_prompt_command, args).output.strip()
        'attempt 1: ...proposer-1.prompt.md (the claim goes to ...claim-1.json)'
    """
    from openinterpretability.answers.answer_prompts import proposer_prompt
    from openinterpretability.core.records.answer_records import (
        MAX_ATTEMPTS,
        load,
        next_attempt,
        working_dir,
    )
    from openinterpretability.core.records.explanation_records import prompt_id, prompt_records

    found = prompt_records(Path(wiki_dir), model_name, prompt, position)
    newest = max(found, key=lambda r: r.written, default=None)
    answer = answer or (newest.answer if newest is not None else None)
    if answer is None:
        raise click.UsageError("no explanation of this prompt is recorded: pass --answer")
    pid = prompt_id(model_name, position, prompt)
    earlier = load(Path(wiki_dir), model_name, pid)
    attempt = next_attempt(earlier)
    if attempt is None:
        done = "a claim is VERIFIED" if len(earlier) < MAX_ATTEMPTS else f"{MAX_ATTEMPTS} claims"
        raise click.UsageError(f"no more attempts on this prompt: {done}")
    out = out_dir or working_dir(pid)
    out.mkdir(parents=True, exist_ok=True)
    claim = out / f"claim-{attempt}.json"
    text = proposer_prompt(str(claim), model_name, prompt, position, answer, newest, earlier,
                           attempt)  # fmt: skip
    path = out / f"proposer-{attempt}.prompt.md"
    path.write_text(text + "\n", encoding="utf-8")
    click.echo(f"attempt {attempt}: {path} (the claim goes to {claim})")


@answers_group.command(name="check")
@click.option("--claim", "claim_file", required=True, type=click.Path(exists=True, path_type=Path))
def check_command(claim_file: Path) -> None:
    """Check a claim's token counts and unit labels, with the model's tokenizer only.

    \f
    Args:
        claim_file: Path to the JSON claim file to check.

    Raises:
        SystemExit: The claim has a problem. The exit code is 1.
    """
    from transformers import AutoTokenizer

    from openinterpretability.answers.answer_review import check_claim

    claim = _read_claim(claim_file)
    tokenizer = AutoTokenizer.from_pretrained(claim.model_name, revision=claim.model_revision)
    problems = check_claim(tokenizer, claim)
    for problem in problems:
        click.echo(f"problem: {problem}")
    if problems:
        raise SystemExit(1)
    click.echo("ok")


@answers_group.command(name="review-prompt")
@click.option("--claim", "claim_file", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Default: reviewer-<attempt>.prompt.md beside the claim.")  # fmt: skip
def review_prompt_command(claim_file: Path, out: Path | None) -> None:
    """Write the reviewer's prompt for a claim. It shows the claim, and no measure.

    \f
    Args:
        claim_file: Path to the JSON claim file to review.
        out: Destination file path for the prompt, or None for the default path.

    Examples:
        >>> from click.testing import CliRunner
        >>> from openinterpretability.core.records.answer_records import AnswerClaim, Counterfactual
        >>> tmp = getfixture("tmp_path")
        >>> claim = AnswerClaim(
        ...     model_name="gpt2", prompt="The sky is", answer=" blue", sources=[" sky"],
        ...     route=["L0/H1"], explanation="L0/H1 copies the subject.", corrupted="The grass is",
        ...     counterfactuals=[Counterfactual(prompt=p, expect="kept") for p in "wxyz"],
        ...     submitting_agent_model="m")
        >>> _ = (tmp / "claim-1.json").write_text(claim.model_dump_json())
        >>> args = ["--claim", str(tmp / "claim-1.json")]
        >>> CliRunner().invoke(review_prompt_command, args).output.strip()
        '...reviewer-1.prompt.md (the probes go to ...answer-1.probes.json)'
    """
    from openinterpretability.answers.answer_prompts import reviewer_prompt

    claim = _read_claim(claim_file)
    probes = claim_file.parent / f"answer-{claim.attempt}.probes.json"
    out = out or claim_file.parent / f"reviewer-{claim.attempt}.prompt.md"
    out.write_text(reviewer_prompt(str(probes), claim) + "\n", encoding="utf-8")
    click.echo(f"{out} (the probes go to {probes})")


@answers_group.command(name="review")
@click.option("--claim", "claim_file", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--probes", "probes_file", required=True,
              type=click.Path(exists=True, path_type=Path))  # fmt: skip
@click.option("--corpus", default="corpus.jsonl", show_default=True,
              type=click.Path(path_type=Path))  # fmt: skip
@click.option("--mean-tokens", default=20_000, show_default=True,
              help="Corpus tokens for each unit's mean, as explain uses (cached).")  # fmt: skip
@click.option("--seed", type=int, default=None,
              help="Seed of the matched random sets. By default the review draws one and "
              "records it, so the proposer can't tune against them (#4892).")  # fmt: skip
@patch_options
@wiki_dir_option()
@with_model_options
def review_command(claim_file, probes_file, corpus, mean_tokens, seed, patch_ref, evidence_out,
                   wiki_dir, device, dtype):  # fmt: skip
    """Measure a claim on the reviewer's probes, decide it, and write its record.

    With ``--patch``, it measures the claim on the patched model (#5229). The record then
    goes to ``--evidence-out`` as the fix's evidence, not to the registry.

    \f
    Args:
        claim_file: Path to the JSON claim file.
        probes_file: Path to the JSON probes file from the reviewer.
        corpus: Path to the JSONL corpus file used for unit means and null sets.
        mean_tokens: Number of corpus tokens used to compute each unit's mean.
        seed: Random seed for matched null sets, or None to draw a fresh seed.
        patch_ref: Optional patch reference to apply to the model before measuring.
        evidence_out: Output path for the record when measuring a patched model.
        wiki_dir: Registry root directory.
        device: Target device name or ``auto``.
        dtype: Weight precision mode such as ``float32`` or ``auto``.

    Raises:
        click.UsageError: The claim is not the next attempt, or the review can't measure it.
    """
    from openinterpretability.answers.answer_review import review
    from openinterpretability.core.records.answer_records import (
        AnswerProbes,
        load,
        next_attempt,
        record_path,
    )
    from openinterpretability.explain import unit_means
    from openinterpretability.scans.evidence import read_corpus

    claim = _read_claim(claim_file)
    probes = AnswerProbes.model_validate_json(probes_file.read_text(encoding="utf-8"))
    expected = next_attempt(load(Path(wiki_dir), claim.model_name, claim.prompt_id))
    if expected != claim.attempt:
        raise click.UsageError(f"the claim is attempt {claim.attempt}; the next is {expected}")
    target = patch_target(patch_ref, evidence_out, wiki_dir, claim.model_name)
    runner = _load_runner(claim.model_name, device, dtype, claim.model_revision)
    texts = read_corpus(corpus)[0]
    key = claim.model_name + (target.key if target else "")  # a patched model's own means
    with patched(runner.model, target):
        means = unit_means(runner, key, texts, mean_tokens)
        try:
            record = review(runner, means, claim, probes, seed=seed, texts=texts)
        except ValueError as error:
            raise click.UsageError(str(error)) from error
    path = evidence_out if target else record_path(Path(wiki_dir), record)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json() + "\n", encoding="utf-8")  # compact: it is large
    v = record.verdict
    failed = ", ".join(v.failed) or "none"
    click.echo(f"{v.status} (failed gates: {failed}) → {path}")


@answers_group.command(name="remeasure")
@click.option("--record", "record_file", required=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path))  # fmt: skip
@click.option("--corpus", default="corpus.jsonl", show_default=True,
              type=click.Path(path_type=Path))  # fmt: skip
@click.option("--mean-tokens", default=20_000, show_default=True)
@wiki_dir_option()
@with_model_options
def remeasure_command(record_file, corpus, mean_tokens, wiki_dir, device, dtype):
    """Measure an answer record's claim and probes again, as a new record (#4917).

    Records are write-once, so the new one names the old one in ``remeasures``. It holds
    the route's reading on every prompt, which records before #4917 lack. It is not an
    attempt: the claim and the probes are the same.

    \f
    Args:
        record_file: Path to the existing answer record JSON file.
        corpus: Path to the JSONL corpus file used for unit means and null sets.
        mean_tokens: Number of corpus tokens used to compute each unit's mean.
        wiki_dir: Registry root directory.
        device: Target device name or ``auto``.
        dtype: Weight precision mode such as ``float32`` or ``auto``.
    """
    from openinterpretability.answers.answer_review import review
    from openinterpretability.core.records.answer_records import AnswerRecord, record_path
    from openinterpretability.explain import unit_means
    from openinterpretability.scans.evidence import read_corpus

    old = AnswerRecord.model_validate_json(record_file.read_text(encoding="utf-8"))
    c = old.claim
    runner = _load_runner(c.model_name, device, dtype, c.model_revision)
    texts = read_corpus(corpus)[0]
    means = unit_means(runner, c.model_name, texts, mean_tokens)
    seed = old.verdict.measures.null_seed  # the same random sets; records before 1.1 used 0
    record = review(runner, means, c, old.probes, old.verdict.policy, remeasures=old.id,
                    texts=texts, seed=0 if seed is None else seed)  # fmt: skip
    path = record_path(Path(wiki_dir), record)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json() + "\n", encoding="utf-8")  # compact: it is large
    v = record.verdict
    click.echo(f"{v.status} (was {old.verdict.status}; failed gates: "
               f"{', '.join(v.failed) or 'none'}) → {path}")  # fmt: skip


@answers_group.command(name="space")
@click.option("--model", "model_name", required=True, help="Hugging Face id.")
@click.option("--corpus", default="corpus.jsonl", show_default=True,
              type=click.Path(path_type=Path))  # fmt: skip
@click.option("--points", default=1500, show_default=True, help="Corpus token positions.")
@click.option("--seed", default=0, show_default=True)
@with_model_options
def space_command(model_name, corpus, points, seed, device, dtype):
    """Fit the model's 3D embedding space on the corpus, for the answer pages (#4929).

    It writes data/embedding-space/<model slug>.json. Re-measure an answer record
    (`answers remeasure`) to place its prompts in the space.

    \f
    Args:
        model_name: Hugging Face model ID.
        corpus: Path to the JSONL corpus file to sample states from.
        points: Number of corpus token positions to project into 3D space.
        seed: Random seed for sampling corpus token positions.
        device: Target device name or ``auto``.
        dtype: Weight precision mode such as ``float32`` or ``auto``.
    """
    import hashlib

    from openinterpretability.crossmodel import embedding_space as es
    from openinterpretability.scans.evidence import read_corpus

    texts = read_corpus(corpus)[0]
    runner = _load_runner(model_name, device, dtype)
    space = es.fit(es.corpus_states(runner, texts, points, seed))
    digest = (
        hashlib.sha256(Path(corpus).read_bytes()).hexdigest() if Path(corpus).exists() else None
    )
    path = es.path_for(model_name)
    es.save(space, path, model_name, {"points": points, "seed": seed, "window": es.WINDOW,
                                      "corpus": str(corpus), "corpus_sha256": digest})  # fmt: skip
    click.echo(f"{space['cloud'].shape[1]} points × {space['cloud'].shape[0]} layers → {path}")


@answers_group.command(name="knockout")
@click.option("--claim", "claim_file", type=click.Path(exists=True, path_type=Path),
              default=None, help="Take the model, prompt, answer, position and sources from "
              "a claim.")  # fmt: skip
@click.option("--model", "model_name", default=None, help="Hugging Face id, with no claim.")
@click.option("--prompt", default=None, help="The prompt, with no claim.")
@click.option("--answer", default=None, help="The answer token, with no claim.")
@click.option("--position", type=int, default=None, help="The answer's position. Default: -1.")
@click.option(
    "--source",
    "sources",
    multiple=True,
    help="A source token, such as ' year'. Repeat it. Default: the claim's sources.",
)
@click.option("--window", default=9, show_default=True,
              help="Layers in each window: the paper's 9 for GPT-2.")  # fmt: skip
@with_model_options
def knockout_command(claim_file, model_name, prompt, answer, position, sources, window, device,
                     dtype):  # fmt: skip
    """Block the answer position's attention to each source by layer window (#5059).

    The method is from Geva et al. (2023, §5). For each source, it prints the answer's cut
    in each window, by centre layer. Then it prints the window with the largest cut.
    Every position of the prompt whose token is the source is blocked.

    \f
    Args:
        claim_file: Optional claim JSON that names the model, prompt, answer and sources.
        model_name: Hugging Face model ID, used when there is no claim.
        prompt: Prompt text, used when there is no claim.
        answer: Answer token text, used when there is no claim.
        position: Token position of the answer, or None for the claim's or -1.
        sources: Source token texts, or empty for the claim's sources.
        window: Number of layers in each window.
        device: Target device name or ``auto``.
        dtype: Weight precision mode such as ``float32`` or ``auto``.

    Raises:
        click.UsageError: A value is missing, or a source is not in the prompt.

    Examples:
        >>> from click.testing import CliRunner
        >>> result = CliRunner().invoke(knockout_command, ["--model", "gpt2"])
        >>> result.exit_code, "pass --claim" in result.output
        (2, True)
    """
    from openinterpretability.answers.answer_review import answer_token
    from openinterpretability.knockout.measure import scan, source_positions, windows

    revision = None
    # A claim gives every value. An explicit --position or --source replaces the claim's.
    if claim_file is not None:
        c = _read_claim(claim_file)
        model_name, prompt, answer, revision = c.model_name, c.prompt, c.answer, c.model_revision
        position = c.position if position is None else position
        sources = sources or tuple(c.sources)
    if not (model_name and prompt and answer and sources):
        raise click.UsageError("pass --claim, or --model, --prompt, --answer and --source")
    position = -1 if position is None else position
    # Check the window before the model loads, which takes the most time.
    try:
        windows(1, window)
    except ValueError as error:
        raise click.UsageError(str(error)) from error
    runner = _load_runner(model_name, device, dtype, revision)
    # The answer and each source must be tokens of this model's tokenizer.
    try:
        token = answer_token(runner, answer)
        found = {s: source_positions(runner, prompt, s) for s in sources}
    except ValueError as error:
        raise click.UsageError(str(error)) from error
    for source, keys in found.items():
        cuts = scan(runner, prompt, token, position, keys, window)
        top = max(range(len(cuts)), key=lambda i: cuts[i])
        line = " ".join(f"L{i}:{cut:+.3f}" for i, cut in enumerate(cuts))
        click.echo(f"{source!r} at {keys}: {line} (largest: L{top}, {cuts[top]:+.3f})")
