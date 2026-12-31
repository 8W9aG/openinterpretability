"""Do corrupted prompts that separate a rival route change an answer verdict? (#15122).

Each input is a VERIFIED answer record and a new probe set for its claim. A blind reviewer,
who was asked to name the strongest rival, wrote the set. The script measures the claim on the new
probes under the current answer rule. It keeps the record's own seed for the random sets, so
a gate changes only because of the prompts or the rule. It writes no registry record.

Each input gives one ``verdict`` row and one ``probes`` row. Each corrupted prompt, the
proposer's too, gives a ``patch`` row. Each separating prompt gives a ``separating`` row.

    uv run python scripts/separating_rivals.py --out docs/analyses/separating-rivals.jsonl \\
        --pair wiki/answers/<model>/<prompt>/<stamp>.json answer-1.probes.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MEAN_TOKENS = 20_000  # the corpus tokens of each model's unit means, as the review uses


def _rounded(value):
    """``value`` with each float in it rounded to 4 places.

    Args:
        value: A number, a string, None, or a list or dict of them.
    """
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return [_rounded(v) for v in value] if isinstance(value, list) else value


def rows(name: str, source: str, claim, probes, measures, policy) -> list[dict]:
    """Every row of one input.

    Args:
        name: The record's path.
        source: The probe set's name.
        claim: The record's claim.
        probes: The new probe set.
        measures: The claim's measures on ``probes``, with ``separating``.
        policy: The answer rule that decides.
    """
    from openinterpretability.core.records.answer_records import decide, null_level

    status, gates = decide(measures, policy)
    head = {"record": name, "probe_set": source}
    m = measures
    out = [{"table": "verdict", **head, "model": claim.model_name, "answer": claim.answer,
            "rule": policy.protocol_version, "status": status, "gates": gates,
            "seed": m.null_seed, "clean": m.clean,
            "controls": f"{sum(m.controls.values())} of {len(m.controls)}",
            "probes": f"{sum(m.probes.values())} of {len(m.probes)}"}]  # fmt: skip
    shares = {claim.corrupted: (m.patching, m.null_patching)}
    shares |= {c: (s, m.reviewer_null_patching[c]) for c, s in m.reviewer_patching.items()}
    for prompt, (share, nulls) in shares.items():
        out.append({"table": "patch", **head, "prompt": prompt,
                    "writer": "proposer" if prompt == claim.corrupted else "reviewer",
                    "share": share, "null_level": null_level(nulls, policy),
                    "separating": prompt in m.separating})  # fmt: skip
    for s in probes.separating:
        reading = m.separating[s.prompt]
        out.append({"table": "separating", **head, "rival": s.rival, "why": s.why,
                    "claim_predicts": s.claim_answer, "rival_predicts": s.rival_answer,
                    "moved": reading.moved, "prompt": s.prompt,
                    **reading.model_dump()})  # fmt: skip
    out.append({"table": "probes", **head, **probes.model_dump()})
    return _rounded(out)


@click.command()
@click.option("--pair", "pairs", type=(click.Path(exists=True, path_type=Path),) * 2,
              multiple=True, required=True, help="A record, and its new probe set.")  # fmt: skip
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--corpus", default="corpus.jsonl", type=click.Path(path_type=Path))
@click.option("--device", default="cpu", show_default=True)
def main(pairs, out: Path, corpus: Path, device: str) -> None:  # pragma: no cover
    """Measure each record's claim on its new probe set.

    Args:
        pairs: Each record's path, and its probe set's path.
        out: The JSONL file to write.
        corpus: The corpus of the unit means.
        device: The device of each model.
    """
    from openinterpretability.answers import answer_review, answer_separating
    from openinterpretability.cli import _load_runner
    from openinterpretability.core.records.answer_records import (
        AnswerPolicy,
        AnswerProbes,
        AnswerRecord,
    )
    from openinterpretability.explain import unit_means
    from openinterpretability.scans.evidence import read_corpus

    texts, policy = read_corpus(corpus)[0], AnswerPolicy()
    loaded: dict[str, tuple] = {}
    found: list[dict] = []
    for i, (record_file, probes_file) in enumerate(pairs, 1):
        record = AnswerRecord.model_validate_json(record_file.read_text(encoding="utf-8"))
        probes = AnswerProbes.model_validate_json(probes_file.read_text(encoding="utf-8"))
        claim, model = record.claim, record.claim.model_name
        if model not in loaded:
            loaded.clear()
            runner = _load_runner(model, device, "float32", claim.model_revision)
            loaded[model] = (runner, unit_means(runner, model, texts, MEAN_TOKENS))
        runner, means = loaded[model]
        problems = answer_review.check_probes(runner.tokenizer, claim, probes, policy)
        problems += answer_separating.check(runner.tokenizer, claim, probes)
        if problems:
            raise click.UsageError(f"{probes_file}: " + "; ".join(problems))
        seed = record.verdict.measures.null_seed or 0
        measures = answer_review.measure(runner, means, claim, probes, policy, seed)
        read = answer_separating.read(runner, claim, probes)
        mine = rows(str(record_file), probes_file.parent.name, claim, probes,
                    measures.model_copy(update={"separating": read}), policy)  # fmt: skip
        found += mine
        click.echo(f"{i}/{len(pairs)} {probes_file.parent.name}: {mine[0]['status']}", err=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in found),
                   encoding="utf-8")  # fmt: skip


if __name__ == "__main__":
    main()
