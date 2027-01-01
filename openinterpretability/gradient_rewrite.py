"""Records whose gradient fields are rewritten in place (#8790).

Before 0.6.6, SDPA's fused CUDA kernels gave wrong gradients for pythia-70m (#8774).
#8777 listed the 405 records with a field from those gradients in :data:`LIST`. Each line
names one record and its affected fields, from :data:`FIELDS`.

The maintainer chose to recompute these fields and rewrite the records, as one exception
to the write-once rule (#8790). :func:`recompute` and :func:`rewritten` made the new
fields and the new bytes. The other bytes of each record stayed as they were.

The rewrite merged in #9102. The registry check no longer accepts it, so each record is
write-once again, as every other record is.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from openinterpretability.core.schemas import AuditRecord

LIST = Path("docs/analyses/cuda-attention-gradients-records.jsonl")
FIELDS = ("submission.input_attribution", "verdict.wiring")


def parse_list(text: str) -> dict[str, tuple[str, ...]]:
    """The listed records, as ``{record path: fields}``, from the text of :data:`LIST`.

    A field that is not in :data:`FIELDS` is dropped, so the list can't open other fields.

    Args:
        text: The JSONL text, one ``{"record": ..., "fields": [...]}`` per line.

    Returns:
        Each record path, relative to the repository root, and its listed fields.

    >>> parse_list('{"record": "a.json", "fields": ["verdict.wiring", "verdict.status"]}')
    {'a.json': ('verdict.wiring',)}
    """
    listed = {}
    for line in text.splitlines():
        if line.strip():
            row = json.loads(line)
            listed[row["record"]] = tuple(f for f in row["fields"] if f in FIELDS)
    return listed


def review_prompts(record: AuditRecord) -> list[str]:
    """The prompts the reviewer's activation wiring read, in the reviewer's order.

    They are the counterfactuals' base prompts, then the probes that the claim predicted
    active (``agents/review_measurements.py``, ``_activation_wiring``).

    Args:
        record: The experiment record.

    Returns:
        The prompt texts. A prompt can occur more than one time.
    """
    prompts = [p.base_prompt for p in record.submission.counterfactuals]
    prompts += [
        t.prompt
        for t in record.verdict.adversarial_test_results
        if t.kind in ("hard_negative", "positive_holdout") and t.expected_active
    ]
    return prompts


def recompute(runner, record: AuditRecord, fields: tuple[str, ...]) -> dict[str, Any]:
    """The new value of each field in ``fields``, as the JSON the record stores.

    Each is measured as the audit measured it, on ``runner``'s device.

    Args:
        runner: The model at the record's revision and dtype.
        record: The experiment record, with its evidence resolved.
        fields: The dotted fields to recompute, from :data:`FIELDS`.

    Returns:
        ``{dotted field: JSON value}``, for each field in ``fields`` that it knows.
    """
    from openinterpretability.core.schemas import ReviewPolicy
    from openinterpretability.harness.patching.input_attribution import input_attribution
    from openinterpretability.harness.readouts.wiring_activations import activation_wiring
    from openinterpretability.harness.units import submission_unit

    sub, values = record.submission, {}
    # The same calls and arguments as the audit (evidence_lenses.py) and the review
    # (reviewer.py), so that only the device differs from the first measurement.
    if "submission.input_attribution" in fields:
        unit = sub.identifier
        new = input_attribution(
            runner,
            sub.top_examples,
            unit.layer,
            unit.neuron_idx,
            unit.pole,
            skip_first=bool(sub.first_token_floor),
        )
        values["submission.input_attribution"] = json.loads(new.model_dump_json())
    if "verdict.wiring" in fields:
        policy = record.verdict.policy or ReviewPolicy()
        threshold = policy.activation_threshold * (sub.max_activation or 0.0)
        wiring = activation_wiring(runner, submission_unit(sub), review_prompts(record), threshold)
        values["verdict.wiring"] = json.loads(wiring.model_dump_json())
    return values


def rewritten(text: str, values: dict[str, Any]) -> str:
    """The record ``text`` with each dotted field in ``values`` set to its new value.

    The record is written back as it was written: ``json.dumps``, with or without
    ``ensure_ascii``, and one newline. So every other byte stays the same.

    Args:
        text: The record's text.
        values: The new value of each dotted field.

    Returns:
        The new text of the record.

    >>> print(rewritten('{"v": {"w": 1, "t": "é"}}', {"v.w": 2}), end="")
    {"v": {"w": 2, "t": "é"}}
    """
    data = json.loads(text)
    ascii_ = json.dumps(data) + "\n" == text
    for field, value in values.items():
        parent, name = field.split(".")
        data[parent][name] = value
    return json.dumps(data, ensure_ascii=ascii_) + "\n"


def _runner_key(record: AuditRecord) -> tuple:
    """What loading the record's model depends on: name, revision, dtype and attention.

    Args:
        record: The experiment record.

    Returns:
        ``(model name, revision or None, dtype, attention implementation or None)``.
    """
    from openinterpretability.harness.units import attn_implementation

    sub = record.submission
    prov = sub.provenance
    return (
        sub.identifier.model_name,
        (prov.model_revision if prov else None) or None,
        (prov.dtype if prov else None) or "float32",
        attn_implementation(sub.identifier),
    )


def rewrite_all(
    listed: dict[str, tuple[str, ...]],
    load_runner: Callable[[tuple], object],
    sign: Callable[[Path], None],
    done: set[str],
    echo: Callable[[str], None] = print,
    log: Path | None = None,
) -> list[str]:
    """Recompute and rewrite each listed record that is not in ``done``.

    A record that has a signature is signed again with ``sign``. Each model loads one
    time only.

    Args:
        listed: The records and their fields (:func:`parse_list`).
        load_runner: Loads a model from a runner key (name, revision, dtype, attention).
        sign: Signs one record file.
        done: Records already rewritten, which are skipped.
        echo: Prints one progress line per record.
        log: A file to append each rewritten record to, one per line. ``None``: no log.

    Returns:
        The records it rewrote, in the order it rewrote them.
    """
    from openinterpretability.core.records.evidence import resolved_text
    from openinterpretability.signing import signature_path

    todo = [(p, f) for p, f in sorted(listed.items()) if p not in done and f]
    runners: dict[tuple, object] = {}
    wrote = []
    for n, (name, fields) in enumerate(todo, 1):
        path = Path(name)
        text = path.read_bytes().decode()
        record = AuditRecord.model_validate_json(resolved_text(text))
        key = _runner_key(record)
        if key not in runners:
            runners.clear()  # one model in memory at a time
            runners[key] = load_runner(key)
        path.write_bytes(rewritten(text, recompute(runners[key], record, fields)).encode())
        if signature_path(path).exists():
            sign(path)
        wrote.append(name)
        if log is not None:
            with log.open("ab") as f:
                f.write(name.encode() + b"\n")
        echo(f"[{n}/{len(todo)}] {name}")
    return wrote
