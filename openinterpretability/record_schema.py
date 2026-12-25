"""The JSON Schema of an experiment record, as its file is stored (#3291).

Outside tools can validate and read records with it, without importing this package. It is
made from :class:`~openinterpretability.core.schemas.AuditRecord`, with one change. A record
file may hold a reference, ``{"evidence_sha256": "<hash>"}``, in place of each bulky field
(:data:`openinterpretability.core.records.evidence.FIELDS`, #3254). So the schema allows either the
field or its reference there.

Each protocol version has its own file, ``schema/audit-record-<version>.json``. So a record
judged under an older protocol keeps its schema when ``PROTOCOL_VERSION`` changes.
The site serves the folder at ``/schema/``. ``python -m openinterpretability.record_schema``
writes the current version's file. ``--check`` writes nothing, and fails if it is missing or
stale.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openinterpretability.core.records.evidence import REF_KEY, SHA256_PATTERN

FOLDER = Path("schema")
EVIDENCE_REF = {
    "type": "object",
    "description": "The field's JSON, moved to the evidence store under this SHA-256 (#3254).",
    "properties": {REF_KEY: {"type": "string", "pattern": SHA256_PATTERN}},
    "required": [REF_KEY],
    "additionalProperties": False,
}


def file_name(version: str) -> str:
    """The schema file of protocol ``version``.

    Args:
        version: A ``PROTOCOL_VERSION``.

    Returns:
        The file's name.

    >>> file_name("0.10")
    'audit-record-0.10.json'
    """
    return f"audit-record-{version}.json"


def _refs(node) -> set[str]:
    """The names of the definitions that ``node`` refers to, at any depth.

    Args:
        node: Part of a JSON Schema.
    """
    if isinstance(node, dict):
        found = set()
        if "$ref" in node:  # "#/$defs/<name>": rsplit gives two parts, so [1] is [-1] too
            found = {node["$ref"].rsplit("/", 1)[-1]}  # pragma: no mutate, equivalent: above
        return found.union(*(_refs(v) for v in node.values()))
    if isinstance(node, list):
        return set().union(*(_refs(v) for v in node))
    return set()


def schema() -> dict:
    """The record's JSON Schema, with each evidence field allowed as a reference.

    Returns:
        The schema, as a dict.

    >>> s = schema()
    >>> scores = s["$defs"]["VerificationVerdict"]["properties"]["explanation_scores"]
    >>> s["title"], {"$ref": "#/$defs/EvidenceRef"} in scores["anyOf"]
    ('AuditRecord', True)
    """
    from openinterpretability.core.records.evidence import FIELDS
    from openinterpretability.core.schemas import AuditRecord

    out = AuditRecord.model_json_schema()
    defs = out["$defs"]
    defs["EvidenceRef"] = EVIDENCE_REF
    for parent, field in FIELDS:
        for name in sorted(_refs(out["properties"][parent])):
            # Each submission or verdict model holds the field, so a new one without it fails.
            props = defs[name]["properties"]
            props[field] = {"anyOf": [props[field], {"$ref": "#/$defs/EvidenceRef"}]}
    return out


def text() -> str:
    """The schema's file content: sorted keys, so the same model gives the same bytes.

    Returns:
        The JSON, with a last newline.

    >>> text().endswith("}\\n")
    True
    """
    return json.dumps(schema(), indent=1, sort_keys=True) + "\n"


def current(folder: Path = FOLDER) -> Path:
    """The file of the current ``PROTOCOL_VERSION`` in ``folder``.

    Args:
        folder: The schema folder.

    Returns:
        Its path.

    >>> current(Path("schema")).parent.name
    'schema'
    """
    from openinterpretability.core.schemas import PROTOCOL_VERSION

    return folder / file_name(PROTOCOL_VERSION)


def copy_schemas(output_dir: Path, folder: Path = FOLDER) -> list[Path]:
    """Copy each protocol's schema file to the site's ``schema/`` folder.

    Args:
        output_dir: The site's output folder.
        folder: The repo's schema folder.

    Returns:
        The files written.

    >>> copy_schemas(getfixture("tmp_path"), Path("missing"))
    []
    """
    out = []
    for path in sorted(folder.glob("audit-record-*.json")):
        dest = output_dir / "schema" / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
        out.append(dest)
    return out


def main(argv: list[str] | None = None) -> int:
    """Write the current schema file, or with ``--check`` compare it. Return the exit code.

    Args:
        argv: The arguments, or None for the command line's.

    Returns:
        0, or 1 when ``--check`` finds the file missing or stale.

    >>> main(["--check", "--folder", str(getfixture("tmp_path"))])  # doctest: +ELLIPSIS
    /.../audit-record-...json: missing or stale; run python -m openinterpretability.record_schema
    1
    """
    summary = __doc__.splitlines()[0]  # pragma: no mutate, equivalent: the help text only
    parser = argparse.ArgumentParser(description=summary)  # pragma: no mutate, equivalent: help
    stale = "Fail if the file is stale."  # pragma: no mutate, equivalent: help text only
    parser.add_argument(
        "--check",
        action="store_true",
        help=stale,  # pragma: no mutate, equivalent: help text only
    )
    parser.add_argument("--folder", type=Path, default=FOLDER)
    args = parser.parse_args(argv)
    path, new = current(args.folder), text()
    if args.check:
        old = None  # pragma: no mutate, equivalent: no missing file's "" equals the schema either
        if path.exists():
            old = path.read_text(encoding="utf-8")  # pragma: no mutate, equivalent: the codec
        if old != new:
            print(f"{path}: missing or stale; run python -m openinterpretability.record_schema")
            return 1
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(new, encoding="utf-8")  # pragma: no mutate, equivalent: the codec's name
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
