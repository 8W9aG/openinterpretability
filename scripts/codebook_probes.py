"""Probe condition coding and per-condition Krippendorff's alpha for #3561 (#3573).

Reads ``docs/codebook/probes.toml``. Draws blind samples of records and their probes,
stripping verdicts, probe kinds and pass/fail outcomes. Renders frozen prompts for parsing
conditions and labelling probes, checks outputs, and computes Krippendorff's alpha.

Run:

    uv run python scripts/codebook_probes.py sample --out docs/codebook/probes-round-1
    uv run python scripts/codebook_probes.py check SAMPLE PARSED CODING
    uv run python scripts/codebook_probes.py alpha PARSED CODER_A CODER_B --out alpha.json
"""

from __future__ import annotations

import json
import random
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import codebook  # noqa: E402
import codebook_evidence  # noqa: E402
import codebook_sample  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROBES_BOOK = ROOT / "docs" / "codebook" / "probes.toml"
SEED = 3561
INCLUDED_KINDS = ("hard_negative", "positive_holdout", "counterfactual")


def load_probe_book(path: Path = PROBES_BOOK) -> dict:
    """Load ``docs/codebook/probes.toml``.

    Args:
        path: Path to the probe codebook TOML file.

    Returns:
        The parsed probe codebook dict.

    Examples:
        >>> load_probe_book()["version"]
        '0.2'
    """
    return tomllib.loads(path.read_text())


def extract_blind_probes(rec: dict, max_probes: int | None = None) -> tuple[list[dict], list[dict]]:
    """Extract measured probes stripped of verdicts, probe kinds and pass/fail outcomes.

    Args:
        rec: Raw registry record dict.
        max_probes: Optional cap on probes kept per record (deterministically ordered).

    Returns:
        Tuple of ``(blind_probes, probe_keys)`` with matching ``probe_id`` values.

    Examples:
        >>> r = {"verdict": {"adversarial_test_results": [
        ...     {"kind": "hard_negative", "prompt": "hi", "passed": True}]}}
        >>> extract_blind_probes(r)[0]
        [{'probe_id': 'p1', 'prompt': 'hi'}]
    """
    blind, keys = [], []
    for raw in (rec.get("verdict") or {}).get("adversarial_test_results") or ():
        if raw.get("measured", True) is False or raw.get("kind") not in INCLUDED_KINDS:
            continue
        prompt = (raw.get("prompt") or "").strip()
        if not prompt:
            continue
        pid = f"p{len(blind) + 1}"
        blind.append({"probe_id": pid, "prompt": prompt})
        keys.append({"probe_id": pid, "kind": raw["kind"], "passed": bool(raw.get("passed"))})
        if max_probes is not None and len(blind) >= max_probes:
            break
    return blind, keys


def sample_probe_records(
    wiki_dir: Path,
    n: int = 12,
    *,
    min_probes: int = 8,
    max_probes: int = 12,
    seed: int = SEED,
) -> tuple[list[dict], list[dict]]:
    """Draw a stratified blind sample of records and their probes.

    Args:
        wiki_dir: Path to the wiki directory.
        n: Number of records to draw.
        min_probes: Minimum measured probes required per record.
        max_probes: Maximum probes retained per record.
        seed: Random seed for stratified round-robin sampling.

    Returns:
        Tuple ``(blind_sample, keys)`` where ``blind_sample`` hides verdicts and outcomes.
    """
    index = codebook_evidence.load_registry_index(wiki_dir)
    strata: dict[tuple[str, str, str], list[tuple[dict, dict]]] = defaultdict(list)
    # Stratify by model, layer third and verdict so no single model dominates.
    for rid, rec in index["records"]:
        sub, verd = rec.get("submission") or {}, rec.get("verdict") or {}
        text = (sub.get("natural_language_explanation") or "").strip()
        status = verd.get("status")
        if not text or status not in ("VERIFIED", "REJECTED"):
            continue
        blind_p, key_p = extract_blind_probes(rec, max_probes=max_probes)
        if len(blind_p) < min_probes:
            continue
        ident = sub.get("identifier") or {}
        model = ident.get("model_name", "unknown")
        band = codebook_sample.band(ident.get("layer", 0), sub.get("model_num_layers") or 1)
        blind = {"id": rid, "explanation": text, "probes": blind_p}
        key = {"id": rid, "model": model, "band": band, "verdict": status, "probes": key_p}
        strata[(model, band, status)].append((blind, key))
    rng = random.Random(seed)
    queues = [strata[k] for k in sorted(strata)]
    for q in queues:
        rng.shuffle(q)
    blind_out, key_out, seen_texts = [], [], set()
    while len(blind_out) < n and any(queues):
        for q in queues:
            while q and q[-1][0]["explanation"] in seen_texts:
                q.pop()
            if q and len(blind_out) < n:
                b, k = q.pop()
                seen_texts.add(b["explanation"])
                blind_out.append(b)
                key_out.append(k)
    return blind_out, key_out


def parse_prompt(book: dict, sample: list[dict], answer: str) -> str:
    """Render the frozen prompt to parse each explanation into atomic conditions.

    Args:
        book: Parsed ``probes.toml``.
        sample: Blind sample rows (``id`` and ``explanation``).
        answer: Output JSONL filename or target description.

    Returns:
        Prompt text.

    Examples:
        >>> p = parse_prompt(
        ...     load_probe_book(), [{"id": "r1", "explanation": "Fires on X."}], "a.jsonl"
        ... )
        >>> "Fires on X." in p and "a.jsonl" in p
        True
    """
    items = "\n".join(json.dumps({"id": x["id"], "explanation": x["explanation"]}) for x in sample)
    return (
        f"# Probe condition parser v{book['version']} ({book['status']})\n\n"
        f"{book['rules']['parse'].strip()}\n\n"
        f"# Explanations\n\n{items}\n\n# Output\n\n"
        'Write one JSON object per line, {"id": ..., "conditions": [{"cid": "c1", '
        '"text": "...", "kind": "trigger"|"scope"}]}, in the order given, and nothing else, '
        f"to `{answer}`.\n"
    )


def label_prompt(book: dict, parsed: list[dict], sample: list[dict], answer: str) -> str:
    """Render the frozen prompt to label each probe against its record's conditions.

    Args:
        book: Parsed ``probes.toml``.
        parsed: Condition parse rows (``id`` and ``conditions``).
        sample: Blind sample rows (``id`` and ``probes``).
        answer: Output JSONL filename or target description.

    Returns:
        Prompt text.

    Examples:
        >>> parsed = [
        ...     {"id": "r1", "conditions": [{"cid": "c1", "text": "comma", "kind": "trigger"}]}
        ... ]
        >>> sample = [{"id": "r1", "probes": [{"probe_id": "p1", "prompt": "a, b"}]}]
        >>> "p1" in label_prompt(load_probe_book(), parsed, sample, "out.jsonl")
        True
    """
    by_id = {row["id"]: row["conditions"] for row in parsed}
    blocks = [
        json.dumps({"id": x["id"], "conditions": by_id[x["id"]], "probes": x["probes"]})
        for x in sample
    ]
    return (
        f"# Probe condition coder v{book['version']} ({book['status']})\n\n"
        f"{book['rules']['label'].strip()}\n\n"
        f"# Records and probes\n\n" + "\n".join(blocks) + "\n\n# Output\n\n"
        'Write one JSON object per line, {"id": ..., "probe_id": ..., "labels": '
        '{"c1": "true"|"false"|"unclear", ...}}, one per probe in order, and nothing else, '
        f"to `{answer}`.\n"
    )


def check_parsed(book: dict, sample: list[dict], parsed: list[dict]) -> list[str]:
    """Validate condition-parse rows against ``sample`` and ``probes.toml``.

    Args:
        book: Parsed ``probes.toml``.
        sample: Blind sample rows.
        parsed: Parsed condition rows.

    Returns:
        List of error strings (empty when valid).

    Examples:
        >>> check_parsed(load_probe_book(), [{"id": "r1"}],
        ...     [{"id": "r1", "conditions": [{"cid": "c1", "text": "x", "kind": "trigger"}]}])
        []
    """
    valid_kinds = set(book["condition_kinds"])
    expected_ids = {x["id"] for x in sample}
    seen, errors = set(), []
    # Check each record has non-empty unique conditions with valid kinds.
    for row in parsed:
        rid = row.get("id")
        if rid not in expected_ids:
            errors.append(f"{rid}: not in sample")
        if rid in seen:
            errors.append(f"{rid}: parsed twice")
        seen.add(rid)
        conds = row.get("conditions") or []
        if not conds:
            errors.append(f"{rid}: no conditions")
        cids: set[str] = set()
        for c in conds:
            cid, kind = c.get("cid"), c.get("kind")
            if not cid or cid in cids:
                errors.append(f"{rid}: bad or duplicate cid {cid}")
            cids.add(str(cid))
            if kind not in valid_kinds:
                errors.append(f"{rid}/{cid}: invalid kind {kind}")
            if not (c.get("text") or "").strip():
                errors.append(f"{rid}/{cid}: empty condition text")
    errors += [f"{rid}: missing parse" for rid in sorted(expected_ids - seen)]
    return errors


def check_labels(
    book: dict, parsed: list[dict], sample: list[dict], codings: list[dict]
) -> list[str]:
    """Validate one coder's probe-condition labels.

    Args:
        book: Parsed ``probes.toml``.
        parsed: Frozen condition list per record.
        sample: Blind sample rows.
        codings: One coder's label rows.

    Returns:
        List of error strings (empty when valid).

    Examples:
        >>> p = [{"id": "r1", "conditions": [{"cid": "c1", "text": "x", "kind": "trigger"}]}]
        >>> s = [{"id": "r1", "probes": [{"probe_id": "p1", "prompt": "hi"}]}]
        >>> check_labels(load_probe_book(), p, s,
        ...     [{"id": "r1", "probe_id": "p1", "labels": {"c1": "true"}}])
        []
    """
    allowed = set(book["allowed_values"])
    cids_by_id = {row["id"]: {c["cid"] for c in row["conditions"]} for row in parsed}
    expected = {(x["id"], pr["probe_id"]) for x in sample for pr in x["probes"]}
    seen, errors = set(), []
    # Check every sampled probe is coded once with valid values for every condition ID.
    for row in codings:
        key = (row.get("id"), row.get("probe_id"))
        if key not in expected:
            errors.append(f"{key}: not in sample")
            continue
        if key in seen:
            errors.append(f"{key}: coded twice")
        seen.add(key)
        labels = row.get("labels") or {}
        want = cids_by_id[key[0]]
        if set(labels) != want:
            errors.append(f"{key}: expected conditions {sorted(want)}, got {sorted(labels)}")
        for cid, val in labels.items():
            if val not in allowed:
                errors.append(f"{key}/{cid}: invalid label {val}")
    errors += [f"{k}: not coded" for k in sorted(expected - seen)]
    return errors


def _alpha_summary(units: list[list[str]]) -> dict:
    """Summarize nominal Krippendorff's alpha, 95% CI and raw agreement.

    Args:
        units: Each unit's coder values, as accepted by ``codebook.alpha``.

    Returns:
        Dict with ``alpha``, ``low``, ``high``, ``agree`` and ``units``.
    """
    low, high = codebook.interval(units)
    return {
        "alpha": codebook.alpha(units),
        "low": low,
        "high": high,
        "agree": sum(len(set(u)) == 1 for u in units) / len(units),
        "units": len(units),
    }


def probe_alpha(codings: list[list[dict]], parsed: list[dict]) -> dict:
    """Compute nominal Krippendorff's alpha per condition, by kind and pooled.

    Args:
        codings: Two or more coders' probe-label lists.
        parsed: Frozen condition list per record.

    Returns:
        Dict with ``pooled``, ``by_kind``, ``per_condition`` and ``summary`` fields.

    Examples:
        >>> p = [{"id": "r1", "conditions": [{"cid": "c1", "text": "x", "kind": "trigger"}]}]
        >>> a = [{"id": "r1", "probe_id": "p1", "labels": {"c1": "true"}},
        ...      {"id": "r1", "probe_id": "p2", "labels": {"c1": "false"}}]
        >>> probe_alpha([a, a], p)["pooled"]["alpha"]
        1.0
    """
    kinds = {(r["id"], c["cid"]): c["kind"] for r in parsed for c in r["conditions"]}
    texts = {(r["id"], c["cid"]): c["text"] for r in parsed for c in r["conditions"]}
    by_item: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    # Group every coder's label by (record_id, probe_id, cid).
    for coding in codings:
        for row in coding:
            for cid, val in row["labels"].items():
                by_item[(row["id"], row["probe_id"], cid)].append(val)
    by_cond: dict[tuple[str, str], list[list[str]]] = defaultdict(list)
    by_kind_units: dict[str, list[list[str]]] = defaultdict(list)
    for (rid, _pid, cid), vals in sorted(by_item.items()):
        by_cond[(rid, cid)].append(vals)
        by_kind_units[kinds[(rid, cid)]].append(vals)
    per_cond = [
        {
            "id": rid,
            "cid": cid,
            "kind": kinds[(rid, cid)],
            "text": texts[(rid, cid)],
            "alpha": codebook.alpha(units),
            "agree": sum(len(set(u)) == 1 for u in units) / len(units),
            "probes": len(units),
            "constant": len({v for u in units for v in u}) == 1,
        }
        for (rid, cid), units in sorted(by_cond.items())
    ]
    alphas = sorted(c["alpha"] for c in per_cond)
    return {
        "pooled": _alpha_summary([by_item[k] for k in sorted(by_item)]),
        "by_kind": {k: _alpha_summary(u) for k, u in sorted(by_kind_units.items())},
        "per_condition": per_cond,
        "summary": {
            "conditions": len(per_cond),
            "median_condition_alpha": alphas[len(alphas) // 2] if alphas else 0.0,
            "share_ge_0_67": sum(a >= 0.67 for a in alphas) / max(len(alphas), 1),
            "share_ge_0_80": sum(a >= 0.80 for a in alphas) / max(len(alphas), 1),
        },
    }


@click.group()
def cli() -> None:
    """Probe condition coding tools for #3561."""


@cli.command(name="sample")
@click.option("--wiki", "wiki_dir", default=Path("wiki"), type=click.Path(path_type=Path))
@click.option("--out", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--records", "n", default=12, show_default=True)
@click.option("--max-probes", default=12, show_default=True)
@click.option("--seed", default=SEED, show_default=True)
def sample_command(wiki_dir: Path, out: Path, n: int, max_probes: int, seed: int) -> None:
    """Write a blind stratified sample of records and probes to OUT.

    Args:
        wiki_dir: Path to wiki directory.
        out: Output folder for ``sample.jsonl`` and ``sample.key.jsonl``.
        n: Number of records to draw.
        max_probes: Maximum probes kept per record.
        seed: Random seed for stratified sampling.
    """
    blind, keys = sample_probe_records(wiki_dir, n=n, max_probes=max_probes, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample.jsonl").write_text("".join(json.dumps(x) + "\n" for x in blind))
    (out / "sample.key.jsonl").write_text("".join(json.dumps(x) + "\n" for x in keys))
    total = sum(len(x["probes"]) for x in blind)
    click.echo(f"{len(blind)} records, {total} blind probes -> {out}")


@cli.command(name="parse-prompt")
@click.argument("sample", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--answer", required=True, help="Output JSONL path for parsed conditions.")
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def parse_prompt_command(sample: Path, answer: str, out: Path) -> None:
    """Write the frozen condition-parsing prompt for SAMPLE.

    Args:
        sample: Blind sample JSONL.
        answer: Path the parser writes.
        out: Output prompt path.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(parse_prompt(load_probe_book(), codebook.read_jsonl(sample), answer))
    click.echo(f"wrote {out}")


@cli.command(name="label-prompt")
@click.argument("sample", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("parsed", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--answer", required=True, help="Output JSONL path for probe labels.")
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def label_prompt_command(sample: Path, parsed: Path, answer: str, out: Path) -> None:
    """Write the frozen probe-labelling prompt for SAMPLE and PARSED.

    Args:
        sample: Blind sample JSONL.
        parsed: Frozen parsed conditions JSONL.
        answer: Path the coder writes.
        out: Output prompt path.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    text = label_prompt(
        load_probe_book(), codebook.read_jsonl(parsed), codebook.read_jsonl(sample), answer
    )
    out.write_text(text)
    click.echo(f"wrote {out}")


@cli.command(name="check")
@click.argument("sample", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("parsed", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("coding", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def check_command(sample: Path, parsed: Path, coding: Path) -> None:
    """Validate PARSED conditions and CODING labels against SAMPLE.

    Args:
        sample: Blind sample JSONL.
        parsed: Frozen condition parse JSONL.
        coding: One coder's label JSONL.

    Raises:
        click.ClickException: Validation found errors.
    """
    book = load_probe_book()
    s_rows, p_rows = codebook.read_jsonl(sample), codebook.read_jsonl(parsed)
    errs = check_parsed(book, s_rows, p_rows)
    if not errs:
        errs = check_labels(book, p_rows, s_rows, codebook.read_jsonl(coding))
    if errs:
        raise click.ClickException("\n".join(errs))
    click.echo(f"{coding}: valid")


@cli.command(name="alpha")
@click.argument("parsed", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("codings", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def alpha_command(parsed: Path, codings: tuple[Path, ...], out: Path) -> None:
    """Compute per-condition and pooled Krippendorff's alpha for CODINGS.

    Args:
        parsed: Frozen condition parse JSONL.
        codings: Two or more coder JSONL files.
        out: JSON output path.

    Raises:
        click.UsageError: Fewer than two codings given.
    """
    if len(codings) < 2:
        raise click.UsageError("give two or more codings")
    result = probe_alpha([codebook.read_jsonl(p) for p in codings], codebook.read_jsonl(parsed))
    result["codebook"] = load_probe_book()["version"]
    result["coders"] = [p.stem for p in codings]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    p = result["pooled"]
    msg = f"pooled α {p['alpha']:.3f} ({p['low']:.3f}-{p['high']:.3f}), {p['units']} items -> {out}"
    click.echo(msg)


if __name__ == "__main__":
    cli()
