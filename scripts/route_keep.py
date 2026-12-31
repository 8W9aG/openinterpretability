"""Does a VERIFIED answer route keep on the instruct model? (#5164, #7063).

Each route, its claim and its probes come from one VERIFIED answer record, unchanged. We
measure them on the base model and its ``-Instruct`` model. Each model uses its own unit
means from the same corpus tokens, in two prompt formats:

- ``plain``: the record's prompts as written.
- ``chat``: every prompt gets the instruct chat-template prefix (system turn, user turn,
  assistant header). The model predicts inside an assistant turn, and clean and corrupted
  prompt lengths stay equal.

Running both models in both formats forms a 2x2 design that separates template format effects
from instruction tuning. Each model and format runs with the record's null seed and
:data:`SEEDS` more, so a gate that passes by chance shows up. It writes ``route``, ``gate``
and ``prompt`` rows to ``--out`` and writes no registry record.

    uv run python scripts/route_keep.py \\
        --record wiki/answers/Qwen--Qwen2.5-0.5B/15385436b27b/20261127T002913Z.json \\
        --device mps --out papers/route-keep/results.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SEEDS = (1, 2, 3, 4)  # the extra seeds of the random sets, beside the record's own
MEAN_TOKENS = 20_000  # the corpus tokens of each model's unit means, as the review uses
CHAT_USER_TURN = "Complete the sentence."  # fixed user turn before the assistant prefill
CONDITIONS = ("plain", "chat")


def chat_prefix(tokenizer) -> str:
    """Return the instruct chat-template prefix ending at the assistant generation header.

    Args:
        tokenizer: Tokenizer carrying the instruct model's ``chat_template``.

    Returns:
        Prefix string placed before each prompt in the ``chat`` condition.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> tok = N(apply_chat_template=lambda msgs, **kw: f"<user>{msgs[0]['content']}<asst>")
        >>> chat_prefix(tok)
        '<user>Complete the sentence.<asst>'
    """
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": CHAT_USER_TURN}],
        tokenize=False,
        add_generation_prompt=True,
    )


def wrap_claim(claim, prefix: str):
    """Return a copy of ``claim`` with ``prefix`` prepended to every prompt string.

    Args:
        claim: ``AnswerClaim`` to wrap.
        prefix: Chat-template prefix string.

    Returns:
        Updated ``AnswerClaim`` with prefixed prompt, corrupted prompt and counterfactuals.
    """
    return claim.model_copy(
        update={
            "prompt": prefix + claim.prompt,
            "corrupted": prefix + claim.corrupted,
            "counterfactuals": [
                c.model_copy(update={"prompt": prefix + c.prompt}) for c in claim.counterfactuals
            ],
        }
    )


def wrap_probes(probes, prefix: str):
    """Return a copy of ``probes`` with ``prefix`` prepended to every prompt string.

    Args:
        probes: ``AnswerProbes`` to wrap.
        prefix: Chat-template prefix string.

    Returns:
        Updated ``AnswerProbes`` with prefixed probes, corrupted prompts and separating entries.
    """
    return probes.model_copy(
        update={
            "prompts": [p.model_copy(update={"prompt": prefix + p.prompt}) for p in probes.prompts],
            "corrupted": [prefix + c for c in probes.corrupted],
            "separating": [
                s.model_copy(update={"prompt": prefix + s.prompt}) for s in probes.separating
            ],
        }
    )


def route_row(record, record_file: Path, route_id: str) -> dict:
    """Metadata row describing one VERIFIED base route before keep measurements.

    Args:
        record: The source ``AnswerRecord``.
        record_file: Path to the source record JSON.
        route_id: Stable identifier ``<model_slug>/<prompt_id>``.

    Returns:
        One ``route`` JSONL row.
    """
    c = record.claim
    n_heads = sum("/H" in u for u in c.route)
    n_poles = len(c.route) - n_heads
    return {
        "table": "route",
        "route_id": route_id,
        "record": record_file.as_posix(),
        "base_model": c.model_name,
        "prompt": c.prompt,
        "answer": c.answer,
        "route_size": len(c.route),
        "heads": n_heads,
        "poles": n_poles,
        "protocol_version": record.verdict.policy.protocol_version,
    }


def _separation_value(measures) -> float | None:
    """Return the rule 1.3 separation lead in nats, or ``None`` when unavailable.

    Args:
        measures: ``AnswerMeasures`` (or mock namespace) from a review.
    """
    sep = getattr(measures, "separating", None)
    if not sep:
        return None
    from openinterpretability.core.analysis.answer_rules import separation

    val = separation(measures)
    return None if val is None else round(val, 4)


def gate_row(
    record,
    model: str,
    seed: int,
    *,
    condition: str = "plain",
    route_id: str | None = None,
    base_model: str | None = None,
) -> dict:
    """The ``gate`` row of one review: its status, each gate and the measures they read.

    Args:
        record: The answer record that ``evaluate_route`` or ``review`` returned.
        model: The model it measured.
        seed: The seed of its random sets.
        condition: Prompt format condition (``"plain"`` or ``"chat"``).
        route_id: Optional stable route identifier for multi-route tables.
        base_model: Optional base model name for grouping model pairs.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> m = N(clean=-0.1, all_cut=14.0, route_cut=8.4, sufficiency=0.55, patching=0.8,
        ...       null_cuts=[0.1, 0.3], null_patching=[0.01, -0.02], corrupted_gap=5.1,
        ...       reviewer_patching={"a": 0.6}, reviewer_null_patching={"a": [0.0]})
        >>> v = N(status="VERIFIED", gates={"necessity": True}, measures=m)
        >>> row = gate_row(N(verdict=v), "M", 3)
        >>> row["status"], row["necessity"], row["seed"]
        ('VERIFIED', 0.6, 3)
    """
    v, m = record.verdict, record.verdict.measures
    # Round each scalar to four decimals and keep None where the denominator or gate is absent.
    row = {
        "table": "gate",
        "model": model,
        "condition": condition,
        "seed": seed,
        "status": str(v.status),
        "gates": dict(v.gates),
        "clean": round(m.clean, 4),
        "all_cut": round(m.all_cut, 4),
        "route_cut": round(m.route_cut, 4),
        "necessity": round(m.route_cut / m.all_cut, 4) if m.all_cut else None,
        "null_cuts": [round(c, 4) for c in m.null_cuts],
        "sufficiency": None if m.sufficiency is None else round(m.sufficiency, 4),
        "corrupted_gap": round(m.corrupted_gap, 4),
        "patching": None if m.patching is None else round(m.patching, 4),
        "null_patching": [None if p is None else round(p, 4) for p in m.null_patching],
        "reviewer_patching": {
            k: None if p is None else round(p, 4) for k, p in m.reviewer_patching.items()
        },
        "reviewer_null_patching": {
            k: [None if p is None else round(p, 4) for p in ps]
            for k, ps in m.reviewer_null_patching.items()
        },
        "separation": _separation_value(m),
    }
    if route_id is not None:
        row["route_id"] = route_id
    if base_model is not None:
        row["base_model"] = base_model
    return row


def prompt_rows(
    record,
    model: str,
    *,
    condition: str = "plain",
    route_id: str | None = None,
    base_model: str | None = None,
) -> list[dict]:
    """One ``prompt`` row per control and probe: whether it came out as the claim says.

    Args:
        record: The answer record that ``evaluate_route`` or ``review`` returned.
        model: The model it measured.
        condition: Prompt format condition (``"plain"`` or ``"chat"``).
        route_id: Optional stable route identifier for multi-route tables.
        base_model: Optional base model name for grouping model pairs.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> m = N(controls={"x": True}, probes={"y": False}, top_tokens={"x": " a", "y": " b"})
        >>> [r["kind"] for r in prompt_rows(N(verdict=N(measures=m)), "M")]
        ['control', 'probe']
    """
    m = record.verdict.measures
    # Emit route metadata only when supplied so single-route callers keep compact rows.
    extra = {}
    if route_id is not None:
        extra["route_id"] = route_id
    if base_model is not None:
        extra["base_model"] = base_model
    return [
        {
            "table": "prompt",
            "model": model,
            "condition": condition,
            **extra,
            "kind": kind,
            "prompt": prompt,
            "as_claimed": ok,
            "top": m.top_tokens.get(prompt),
        }
        for kind, found in (("control", m.controls), ("probe", m.probes))
        for prompt, ok in found.items()
    ]


def evaluate_route(runner, means, claim, probes, policy, *, seed: int):
    """Evaluate every gate of ``policy`` without computing unused attribution graphs.

    Matches :func:`openinterpretability.answers.answer_review.review` on every gate, verdict status,
    separation reading and prompt top token, while skipping ``read_all`` attribution graphs.

    Args:
        runner: Loaded model runner.
        means: Corpus unit means for ``runner``.
        claim: ``AnswerClaim`` to evaluate.
        probes: ``AnswerProbes`` to evaluate against.
        policy: ``AnswerPolicy`` governing thresholds and rule version.
        seed: Random seed for matched null sets.

    Returns:
        An ``AnswerRecord`` carrying the exact verdict and measures.
    """
    from openinterpretability.answers import answer_separating
    from openinterpretability.answers.answer_review import check_claim, check_probes, measure
    from openinterpretability.core.analysis.answer_rules import baseline_rule, decide
    from openinterpretability.core.records.answer_records import AnswerRecord, AnswerVerdict

    # Run the same checks and measurements as answer_review.review without attribution graphs.
    problems = check_claim(runner.tokenizer, claim) + check_probes(
        runner.tokenizer, claim, probes, policy
    )
    problems += answer_separating.check(runner.tokenizer, claim, probes)
    if problems:
        raise ValueError("; ".join(problems))
    measured = measure(runner, means, claim, probes, policy, seed)
    measured = measured.model_copy(
        update={"separating": answer_separating.read(runner, claim, probes)}
    )
    status, gates = decide(measured, policy)
    verdict = AnswerVerdict(
        status=status,
        gates=gates,
        baseline=baseline_rule(measured, policy),
        policy=policy,
        measures=measured,
        reviewer_agent_model=probes.reviewer_agent_model,
        timestamp=datetime.now(UTC),
    )
    return AnswerRecord(claim=claim, probes=probes, verdict=verdict)


def _eval_condition(
    runner,
    means,
    old,
    model: str,
    rid: str,
    base: str,
    cond: str,
    prefix: str,
) -> list[dict]:
    """Run one ``(route, model, condition)`` across its seeds and return JSONL rows.

    Args:
        runner: Loaded model runner.
        means: Corpus unit means for ``runner``.
        old: Source ``AnswerRecord``.
        model: Name of the evaluated model.
        rid: Stable route identifier.
        base: Base model name for grouping model pairs.
        cond: Prompt format condition (``"plain"`` or ``"chat"``).
        prefix: Chat-template prefix used when ``cond == "chat"``.

    Returns:
        Gate rows for all seeds plus prompt rows at the record's own seed.
    """
    claim = old.claim.model_copy(update={"model_name": model, "model_revision": None})
    probes = old.probes
    if cond == "chat":
        claim = wrap_claim(claim, prefix)
        probes = wrap_probes(probes, prefix)
    out_rows: list[dict] = []
    for i, seed in enumerate((old.verdict.measures.null_seed, *SEEDS)):
        rec = evaluate_route(runner, means, claim, probes, old.verdict.policy, seed=seed)
        g = gate_row(rec, model, seed, condition=cond, route_id=rid, base_model=base)
        out_rows.append(g)
        if i == 0:
            out_rows += prompt_rows(rec, model, condition=cond, route_id=rid, base_model=base)
            click.echo(json.dumps({k: v for k, v in g.items() if "null" not in k}))
    return out_rows


@click.command()
@click.option(
    "--record",
    "record_files",
    required=True,
    multiple=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--corpus", default="corpus.jsonl", type=click.Path(path_type=Path))
@click.option("--device", default="cpu", show_default=True)
@click.option(
    "--chat-template/--no-chat-template",
    default=True,
    show_default=True,
    help="Also evaluate every route inside the instruct model's chat template.",
)
def main(
    record_files: tuple[Path, ...],
    out: Path,
    corpus: Path,
    device: str,
    chat_template: bool,
) -> None:  # pragma: no cover -- downloads and runs real models
    """Review each record's claim and probes on its base and instruct models.

    Args:
        record_files: One or more VERIFIED answer records.
        out: The JSONL file to write.
        corpus: The corpus of the unit means.
        device: The device of each model.
        chat_template: Whether to run the ``chat`` condition alongside ``plain``.
    """
    from transformers import AutoTokenizer

    from openinterpretability.cli import _load_runner
    from openinterpretability.core.identifiers import model_slug
    from openinterpretability.core.records.answer_records import AnswerRecord
    from openinterpretability.explain import unit_means
    from openinterpretability.scans.evidence import read_corpus

    # Group routes by base model so each base and instruct checkpoint loads only once.
    texts = read_corpus(corpus)[0]
    by_base: dict[str, list[tuple[Path, str, AnswerRecord]]] = defaultdict(list)
    rows: list[dict] = []
    for path in record_files:
        old = AnswerRecord.model_validate_json(path.read_text(encoding="utf-8"))
        base = old.claim.model_name
        rid = f"{model_slug(base)}/{old.claim.prompt_id}"
        by_base[base].append((path, rid, old))
        rows.append(route_row(old, path, rid))

    conditions = CONDITIONS if chat_template else ("plain",)
    for base, items in by_base.items():
        instruct = f"{base}-Instruct"
        prefix = chat_prefix(AutoTokenizer.from_pretrained(instruct)) if chat_template else ""
        for model in (base, instruct):
            runner = _load_runner(model, device, "float32", None)
            means = unit_means(runner, model, texts, MEAN_TOKENS)
            for _, rid, old in items:
                for cond in conditions:
                    rows += _eval_condition(runner, means, old, model, rid, base, cond, prefix)
            del runner
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
