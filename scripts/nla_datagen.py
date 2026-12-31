"""Training data for a natural language autoencoder (NLA) of Qwen2.5-0.5B (issue #8917).

The NLA paper is by Fraser-Taliente, Kantamneni, Ong and others (2026). It trains an
activation verbalizer (AV) and an activation reconstructor (AR). Both learn from
explanations that a language model writes for text prefixes. This script ports the data
steps of the paper's code, stages 0 to 2 of ``nla/datagen``. The code is at
https://github.com/kitft/natural_language_autoencoders, under Apache-2.0.

1. ``sample`` takes documents from the paper's corpus (``openbmb/Ultra-FineWeb``, en). It
   picks up to 10 positions in each document with the paper's rule. Then it decodes the
   text up to each position. Documents go to the AV set or the AR set, never to both.
2. ``explain`` asks a language model for an explanation of each prefix, with the paper's
   prompt. It defaults to the repository's default non-Claude provider. It caps each set
   at the approved number of calls and logs the tokens and cost.

An explanation depends only on the text, so the rows hold no activations. Training reads
the residual from the model when it needs it.

    uv run python scripts/nla_datagen.py sample --docs 4400
    uv run python scripts/nla_datagen.py explain --split av --max-calls 100
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import click

from openinterpretability.agents.base import DEFAULT_REASONING_EFFORT, REASONING_EFFORT_ENV
from openinterpretability.sessions.default_agents import default_model

ROOT = Path(__file__).parents[1]
WORK = ROOT / "exchange" / "nla" / "qwen2.5-0.5b"
BASE_MODEL = "Qwen/Qwen2.5-0.5B"
CORPUS = "openbmb/Ultra-FineWeb"
CORPUS_SHARD = "data/ultrafineweb_en/ultrafineweb-en-part-{:04d}-of-2048.parquet"
TEXT_COLUMN = "content"
SPLITS = ("av", "ar")
SEED = 42  # the paper's seed
POSITIONS_PER_DOC = 10  # the paper's stage0.positions_per_doc
MIN_POSITION = 50  # the paper's _MIN_POSITION: enough left context
MAX_LENGTH = 2048  # the paper's extractor max_length
CALL_CAP = 20_000  # calls per set that the maintainer approved on #8917 (option 1)
MODEL = default_model()  # single source of truth for the default non-Claude model (#15754)
MAX_TOKENS = 450  # the paper has 300; Sonnet 5.6 ran past it on 15 of 100 calls (#8917)
TEMPERATURE = 1.0  # the paper's stage2 temperature
MIN_FEATURES = 2  # the paper's _MIN_FEATURES

# The paper's _DEFAULT_INSTRUCTION, word for word (nla/datagen/stage2_api_explain.py).
INSTRUCTION = """A language model needs to predict what text comes next after a snippet which will be presented to you shortly. Identify the 2-3 most important features it would use for this prediction.
Focus on what the language model must be "thinking about" at the point where the provided text ends. You should not need to reference the fact that the text is truncated/incomplete/a prefix: the language model is causal, so only sees the prefix to what it predicts and this is implicit.
Order features by what is most important for predicting the next tokens. Each feature should consist of a concise ~10-20 word description. Feel free to include specific textual examples inline.

Feature types to consider (as inspiration, not a rigid checklist):
- Syntactic/structural constraints: "unclosed parenthesis requires matching close"
- Immediate semantic expectations: "list promised three items but only two given"
- Stylistic/register patterns: "formal academic tone maintained throughout"
- Narrative/argumentative momentum: "thesis stated, supporting evidence now expected"
- Domain/genre signals: "medical case history following SOAP format"
- Repetition/continuation patterns: "same phrase structure repeating with variations"

The final feature must describe the very end of the presented sequence: its role, what it's part of, and immediate constraints on what follows.

Format — IMPORTANT: keep to ~80-100 words total and ALWAYS close the tag:
<analysis>
[first feature — include specific examples when relevant]
[second feature]
[final feature: the last token, its role, immediate constraints]
</analysis>

Text to analyze:

<begin_text>{text}<end_text>"""  # noqa: E501

_RESPONSE_RE = re.compile(r"<analysis>\s*(.*?)\s*</analysis>", re.DOTALL)
_LIST_PREFIX_RE = re.compile(
    r"^\s*(?:[-*•+–—]|\d+[.)]|\(\d+\)|[a-zA-Z][.)]|\([a-zA-Z]\)|[ivxIVX]+[.)])\s+"
)
_BOLD_WRAP_RE = re.compile(r"^\*\*(.+?)\*\*\s*")


def sample_positions(token_ids: list[int], special_ids: set[int], doc_id: str) -> list[int]:
    """The positions to explain in one document, by the paper's rule.

    The random generator takes its seed from the document's ID. So a document gets the
    same positions in each run, whatever slice of the corpus the run reads.

    Args:
        token_ids: The document's tokens, at most ``MAX_LENGTH``.
        special_ids: The tokenizer's special token IDs, which are never picked.
        doc_id: The document's ID.

    Returns:
        Up to ``POSITIONS_PER_DOC`` positions, each at least ``MIN_POSITION``.

    >>> sorted(sample_positions(list(range(53)), {51}, "d"))
    [50, 52]
    """
    rng = random.Random(hashlib.sha256(f"{SEED}|{doc_id}".encode()).digest())
    candidates = [i for i, t in enumerate(token_ids) if i >= MIN_POSITION and t not in special_ids]
    return rng.sample(candidates, k=min(POSITIONS_PER_DOC, len(candidates)))


def split_of(doc_id: str) -> str:
    """The set that a document goes to: ``av`` or ``ar``, from a hash of its ID.

    Args:
        doc_id: The document's ID.

    Returns:
        The set's name.

    >>> [split_of(f"{CORPUS}:en:{i}") for i in range(4)]
    ['av', 'av', 'ar', 'ar']
    """
    return SPLITS[hashlib.sha256(f"{SEED}|split|{doc_id}".encode()).digest()[0] % len(SPLITS)]


def clean(raw: str) -> str | None:
    """The explanation inside the ``<analysis>`` tags, one feature per paragraph.

    This is the paper's ``_extract_and_clean`` with its feature count. List markers and
    bold wrappers go. A reply with no closing tag gives None. A reply with fewer than
    ``MIN_FEATURES`` features also gives None.

    Args:
        raw: The model's reply.

    Returns:
        The features, separated by blank lines, or None.

    >>> clean("<analysis>\\none feature\\n</analysis>") is None
    True
    """
    match = _RESPONSE_RE.search(raw)
    if match is None:
        return None
    lines = []
    for line in match.group(1).split("\n"):
        line = _BOLD_WRAP_RE.sub(r"\1 ", _LIST_PREFIX_RE.sub("", line)).strip().strip("*_")
        if line:
            lines.append(line)
    return "\n\n".join(lines) if len(lines) >= MIN_FEATURES else None


def read_jsonl(path: Path) -> list[dict]:
    """The rows of a JSON Lines file; an empty list when the file is missing.

    Args:
        path: The file.

    Returns:
        The rows.
    """
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def key(row: dict) -> str:
    """The ID of one position: its document and its token count.

    Args:
        row: A position row.

    Returns:
        The ID.

    >>> key({"doc_id": "c:en:3", "n_tokens": 51})
    'c:en:3@51'
    """
    return f"{row['doc_id']}@{row['n_tokens']}"


def todo(positions: list[dict], done: Iterable[dict], max_calls: int) -> list[dict]:
    """The positions to ask about next, under the call cap.

    Each row in ``done`` counts as one call, explained or dropped, so a rerun never asks
    twice and never goes over ``CALL_CAP``.

    Args:
        positions: The set's positions, in order.
        done: The rows written so far.
        max_calls: The most calls to make in this run.

    Returns:
        The positions, at most ``min(max_calls, CALL_CAP - calls made)``.

    >>> rows = [{"doc_id": "d", "n_tokens": n} for n in (51, 52)]
    >>> todo(rows, [rows[0]], 5)
    [{'doc_id': 'd', 'n_tokens': 52}]
    """
    seen = {key(r) for r in done}
    room = max(0, min(max_calls, CALL_CAP - len(seen)))
    return [r for r in positions if key(r) not in seen][:room]


def progress(i: int, n: int, started: float, cost: float) -> str:
    """One progress line: calls done of the total, the cost so far and the ETA.

    Args:
        i: Calls done.
        n: Calls in this run.
        started: The run's start, from ``time.monotonic()``.
        cost: The cost so far, in US dollars.

    Returns:
        The line.
    """
    elapsed = time.monotonic() - started
    eta = elapsed / i * (n - i) if i else 0.0
    return f"{i}/{n} calls, ${cost:.2f}, {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min"


def _documents(start: int, count: int) -> Iterator[tuple[str, str]]:
    """The corpus's documents ``start`` to ``start + count``, with their IDs.

    Args:
        start: The first document's index in the corpus.
        count: How many documents.

    Yields:
        The ID and the text of each document.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    index, shard = 0, 1
    while index < start + count:
        path = hf_hub_download(CORPUS, CORPUS_SHARD.format(shard), repo_type="dataset")
        for text in pq.read_table(path, columns=[TEXT_COLUMN]).column(TEXT_COLUMN).to_pylist():
            if start <= index < start + count:
                yield f"{CORPUS}:en:{index}", text
            index += 1
            if index >= start + count:
                return
        shard += 1


@click.group()
def cli() -> None:
    """Training data for a Qwen2.5-0.5B NLA (#8917)."""


@cli.command()
@click.option("--docs", type=int, required=True, help="How many corpus documents to read.")
@click.option("--start", type=int, default=0, show_default=True, help="The first document.")
@click.option("--out", type=click.Path(path_type=Path), default=WORK, show_default=True)
def sample(docs: int, start: int, out: Path) -> None:
    """Write the positions of each set to OUT/<set>.positions.jsonl.

    Args:
        docs: How many corpus documents to read.
        start: The index of the first document.
        out: The folder for the two files.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    special = set(tokenizer.all_special_ids)
    rows: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for i, (doc_id, text) in enumerate(_documents(start, docs), 1):
        ids = tokenizer(text, truncation=True, max_length=MAX_LENGTH)["input_ids"]
        for pos in sorted(sample_positions(ids, special, doc_id)):
            rows[split_of(doc_id)].append({
                "doc_id": doc_id,
                "n_tokens": pos + 1,
                "text": tokenizer.decode(ids[: pos + 1], skip_special_tokens=True),
            })  # fmt: skip
        if i % 200 == 0 or i == docs:
            click.echo(
                f"{i}/{docs} documents, " + ", ".join(f"{s} {len(r)}" for s, r in rows.items())
            )
    out.mkdir(parents=True, exist_ok=True)
    for split, split_rows in rows.items():
        path = out / f"{split}.positions.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in split_rows))
        click.echo(f"wrote {len(split_rows)} positions to {path}")


# Claude Haiku 5.5 also enables thinking by default and spends ~435 of MAX_TOKENS on it (#8917).
_REASONING_EFFORT_DEFAULTS = {**DEFAULT_REASONING_EFFORT, "anthropic": "none"}


def completion_kwargs(model: str) -> dict[str, object]:
    """Return the LiteLLM call options for ``model``.

    DeepSeek (#8208) and Anthropic Haiku (#8917) default to thinking unless ``reasoning_effort``
    is set. Set ``$OPENINTERPRETABILITY_REASONING_EFFORT`` to override, or to ``default`` to
    omit it.

    Args:
        model: The LiteLLM model name.

    Returns:
        Keyword arguments for ``litellm.acompletion``.

    >>> completion_kwargs("deepseek/deepseek-flash")["reasoning_effort"]
    'none'
    >>> completion_kwargs("anthropic/claude-haiku-5-5")["reasoning_effort"]
    'none'
    >>> "reasoning_effort" in completion_kwargs("gemini/gemini-3.8-flash")
    False
    """
    kwargs: dict[str, object] = {
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "num_retries": 4,
    }
    provider = model.split("/", 1)[0]
    effort = os.environ.get(REASONING_EFFORT_ENV, "").strip() or _REASONING_EFFORT_DEFAULTS.get(
        provider
    )
    if effort and effort != "default":
        kwargs["reasoning_effort"] = effort
    return kwargs


def ensure_api_key(model: str) -> str | None:
    """Load the API key for ``model`` into the process environment when missing.

    Known profiles read from the environment, ``.env`` and the keychain through
    :mod:`openinterpretability.sessions.providers`. Other ``provider/model`` names fall back to
    ``<PROVIDER>_API_KEY`` in ``.env``.

    Args:
        model: The LiteLLM model name.

    Returns:
        The populated environment variable name, or None when no key exists.

    >>> ensure_api_key("bare-model") is None
    True
    """
    if "/" not in model:
        return None
    from openinterpretability.sessions import providers

    prefix = model.split("/", 1)[0]
    profile = providers.profiles().get(prefix)
    key_env = profile.key_env if profile is not None else f"{prefix.upper()}_API_KEY"
    if os.environ.get(key_env, "").strip():
        return key_env
    value = providers.key(profile) if profile is not None else providers.dotenv_value(key_env)
    if value:
        os.environ[key_env] = value
        return key_env
    return None


async def _ask(model: str, row: dict, gate: asyncio.Semaphore) -> tuple[dict, str | None, dict]:
    """One call for one prefix.

    Args:
        model: The LiteLLM model name.
        row: The position, with its prefix in ``text``.
        gate: The limit on calls in flight.

    Returns:
        The row, the reply (None when the call failed after its retries) and its usage.
    """
    import litellm

    async with gate:
        try:
            response = await litellm.acompletion(
                model=model,
                messages=[{"role": "user", "content": INSTRUCTION.format(text=row["text"])}],
                **completion_kwargs(model),
            )
        except Exception as exc:  # noqa: BLE001  LiteLLM raises many provider-specific types
            return row, None, {"error": type(exc).__name__}
    try:
        cost = litellm.completion_cost(completion_response=response)
    except Exception:  # noqa: BLE001  a model with no price in LiteLLM's table
        cost = None
    usage = response.usage
    return row, response.choices[0].message.content or "", {
        "input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens, "cost": cost,
    }  # fmt: skip


def result(row: dict, reply: str | None, usage: dict, model: str) -> dict | None:
    """The row that the explanations file stores for one call.

    A failed call gives None and is not stored, so a rerun asks again. A reply that
    :func:`clean` refuses is stored with no explanation: it counts as a call.

    Args:
        row: The position.
        reply: The model's reply, or None when the call failed.
        usage: The call's tokens and cost.
        model: The LiteLLM model name.

    Returns:
        The stored row, or None.

    >>> result({"doc_id": "d"}, None, {"error": "Timeout"}, "m") is None
    True
    """
    if reply is None:
        return None
    return {**row, "explanation": clean(reply), "model": model, **usage}


async def _explain(rows: list[dict], path: Path, model: str, concurrency: int) -> None:
    """Ask about each row and append each result to ``path`` as it comes.

    Args:
        rows: The positions to ask about.
        path: The set's explanations file.
        model: The LiteLLM model name.
        concurrency: The most calls in flight.
    """
    gate = asyncio.Semaphore(concurrency)
    started, cost, kept, failed, tokens = time.monotonic(), 0.0, 0, 0, [0, 0]
    with path.open("a") as out:
        for i, task in enumerate(asyncio.as_completed([_ask(model, r, gate) for r in rows]), 1):
            stored = result(*await task, model)
            if stored is None:
                failed += 1
            else:
                out.write(json.dumps(stored) + "\n")
                out.flush()
                kept += stored["explanation"] is not None
                cost += stored.get("cost") or 0.0
                tokens[0] += stored["input_tokens"]
                tokens[1] += stored["output_tokens"]
            if i % 50 == 0 or i == len(rows):
                line = f"{progress(i, len(rows), started, cost)}, kept {kept}, failed {failed}"
                click.echo(f"{line}, tokens in {tokens[0]} out {tokens[1]}")


@cli.command()
@click.option("--split", type=click.Choice(SPLITS), required=True)
@click.option(
    "--max-calls", type=int, required=True, help=f"Calls in this run; the set's cap is {CALL_CAP}."
)
@click.option("--model", default=MODEL, show_default=True, help="The LiteLLM model name.")
@click.option("--concurrency", type=int, default=16, show_default=True)
@click.option("--out", type=click.Path(path_type=Path), default=WORK, show_default=True)
def explain(split: str, max_calls: int, model: str, concurrency: int, out: Path) -> None:
    """Append explanations of SPLIT's positions to OUT/<set>.explained.jsonl.

    Args:
        split: The set: ``av`` or ``ar``.
        max_calls: The most calls in this run. The set never goes over ``CALL_CAP``.
        model: The LiteLLM model name.
        concurrency: The most calls in flight.
        out: The folder with the set's positions file.

    Raises:
        click.ClickException: The selected provider requires an API key that is absent.
    """
    key_env = ensure_api_key(model)
    path = out / f"{split}.explained.jsonl"
    rows = todo(read_jsonl(out / f"{split}.positions.jsonl"), read_jsonl(path), max_calls)
    click.echo(f"{split}: {len(rows)} calls with {model}")
    if rows:
        if key_env is None and "/" in model:
            from openinterpretability.sessions import providers

            profile = providers.profiles().get(model.split("/", 1)[0])
            if profile is not None and profile.key_required:
                raise click.ClickException(f"no API key for {profile.name}: set ${profile.key_env}")
        asyncio.run(_explain(rows, path, model, concurrency))


if __name__ == "__main__":
    cli()
