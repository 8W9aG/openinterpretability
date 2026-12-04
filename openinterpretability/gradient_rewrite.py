"""Records whose gradient fields are rewritten in place (#8790).

Before 0.6.6, SDPA's fused CUDA kernels gave wrong gradients for pythia-70m (#8774).
#8777 listed the 405 records with a field from those gradients in :data:`LIST`. Each line
names one record and its affected fields, from :data:`FIELDS`.

The maintainer chose to recompute these fields and rewrite the records, as one exception
to the write-once rule (#8790). This module holds the two sides of that exception:

- :func:`allowed_rewrite` tells the registry check whether a change to a record is the
  exception. The list is read from the base branch, so a pull request can't add a record
  to it. The new record must differ from the old one in the listed fields only.
- :func:`recompute` and :func:`rewritten` make the new fields and the new bytes. The
  other bytes of the record stay as they are.
"""

from __future__ import annotations

import json
import subprocess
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


def listed_at(base_ref: str) -> dict[str, tuple[str, ...]]:
    """The listed records on ``base_ref``; empty when the list is not on it.

    Args:
        base_ref: The git ref to read :data:`LIST` from, such as ``origin/main``.

    Returns:
        Each listed record and its fields, as :func:`parse_list` gives them.
    """
    return parse_list(_shown(base_ref, LIST))


def _shown(ref: str, path: Path) -> str:
    """The text of ``path`` at the git ref ``ref``; empty when it is not there.

    Args:
        ref: A git ref, such as ``origin/main``.
        path: A file, relative to the repository root.

    Returns:
        The file's text, or ``""`` when ``git show`` fails.
    """
    shown = subprocess.run(["git", "show", f"{ref}:{path.as_posix()}"], capture_output=True)
    return shown.stdout.decode()  # git show writes nothing to stdout when it fails


def _without(record: Any, fields: tuple[str, ...]) -> Any:
    """A copy of ``record`` with each dotted field in ``fields`` replaced by ``None``.

    Args:
        record: A record as parsed JSON.
        fields: The dotted fields to blank.

    Returns:
        The copy. ``record`` itself does not change.
    """
    out = json.loads(json.dumps(record))
    for field in fields:
        parent, name = field.split(".")
        if isinstance(out, dict) and isinstance(out.get(parent), dict) and name in out[parent]:
            out[parent][name] = None
    return out


def only_fields_changed(before: str, after: str, fields: tuple[str, ...]) -> bool:
    """True when the two record texts differ, in ``fields`` only, and both parse.

    Args:
        before: The record's text on the base branch.
        after: The record's text now.
        fields: The dotted fields that may change.

    Returns:
        False when the texts are the same, when another field changed, or when a text
        does not parse.

    >>> only_fields_changed('{"v": {"w": 1}}', '{"v": {"w": 2}}', ("v.w",))
    True
    >>> only_fields_changed('{"v": {"w": 1, "x": 1}}', '{"v": {"w": 2, "x": 2}}', ("v.w",))
    False
    """
    try:
        old, new = json.loads(before), json.loads(after)
    except ValueError:
        return False
    return bool(fields) and old != new and _without(old, fields) == _without(new, fields)


def allowed_rewrite(path: Path, base_ref: str, listed: dict[str, tuple[str, ...]]) -> bool:
    """True when the change to the record ``path`` is the #8790 exception to write-once.

    Args:
        path: The changed record, relative to the repository root.
        base_ref: The base branch's ref.
        listed: The listed records on ``base_ref`` (:func:`listed_at`).

    Returns:
        False when the record is not listed, is missing now or on ``base_ref``, or
        changed in a field that is not listed.
    """
    fields = listed.get(path.as_posix())
    if not fields or not path.exists():
        return False
    # A record missing on base_ref shows as "", which does not parse, so it is not allowed.
    return only_fields_changed(_shown(base_ref, path), path.read_bytes().decode(), fields)


def without_rewrites(paths: list[Path], base_ref: str) -> list[Path]:
    """``paths`` without the records whose change is the #8790 rewrite.

    ``reproduce`` compares neither rewritten field. Many of these records were judged
    under an older protocol, which the current harness can't reproduce.

    Args:
        paths: Changed records, relative to the repository root.
        base_ref: The base branch's ref.

    Returns:
        The records in ``paths`` that :func:`allowed_rewrite` does not allow, in order.
    """
    listed = listed_at(base_ref)
    return [path for path in paths if not allowed_rewrite(path, base_ref, listed)]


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
    from openinterpretability.harness.input_attribution import input_attribution
    from openinterpretability.harness.units import submission_unit
    from openinterpretability.harness.wiring_activations import activation_wiring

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
    from openinterpretability.core.evidence import resolved_text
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
