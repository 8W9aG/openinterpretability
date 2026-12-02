"""Ontology DAG, evidence codes, GRADE certainty and Bradford Hill checklists (#3573)."""

from __future__ import annotations

import json
import math
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import codebook  # noqa: E402

from openinterpretability.core.agent_names import same_agent  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "codebook" / "evidence.toml"
BUILTIN_CORPUS = "builtin:sample_corpus"


def load_evidence(path: Path = EVIDENCE) -> dict:
    """Load evidence codes, GRADE rules and Bradford Hill checklist.

    Args:
        path: Path to ``evidence.toml``.

    Returns:
        Parsed TOML table.

    Examples:
        >>> load_evidence()["version"]
        '0.1'
    """
    return tomllib.loads(path.read_text())


def ontology_parents(book: dict) -> dict[str, list[str]]:
    """Build the ``is_a`` parent map for every node in ``explanations.toml``.

    Args:
        book: Parsed explanation codebook.

    Returns:
        Mapping from node name to direct ``is_a`` parents.

    Examples:
        >>> edges = ontology_parents(codebook.load())
        >>> edges["subword"], edges["format.markup"]
        (['surface'], ['format', 'register'])
    """
    edges = {n["name"]: list(n.get("is_a", ())) for n in book.get("super", ())}
    for code in book["code"]:
        cname = code["name"]
        edges[cname] = list(code.get("is_a", ["explanation"]))
        for fine in code["fine"]:
            fname = fine["name"]
            if fname == cname:
                continue  # other and unclear share their coarse name
            parents = list(fine.get("is_a", [cname]))
            edges[fname] = parents if cname in parents else [cname, *parents]
    return edges


def is_dag(edges: dict[str, list[str]]) -> bool:
    """Check that ``edges`` is acyclic and every parent exists.

    Args:
        edges: Mapping from node name to direct parent names.

    Returns:
        True when valid DAG.

    Examples:
        >>> is_dag(ontology_parents(codebook.load())), is_dag({"a": ["b"], "b": ["a"]})
        (True, False)
    """
    # Three-color DFS: 0 unvisited, 1 active, 2 finished.
    state: dict[str, int] = {}

    def visit(node: str) -> bool:
        if state.get(node) in (1, 2):
            return state[node] == 2
        state[node] = 1
        if any(parent not in edges or not visit(parent) for parent in edges[node]):
            return False
        state[node] = 2
        return True

    return all(visit(node) for node in edges)


def ancestors(node: str, edges: dict[str, list[str]]) -> set[str]:
    """Return every transitive ``is_a`` ancestor of ``node``.

    Args:
        node: Starting node name.
        edges: Mapping from node name to direct parent names.

    Returns:
        Set of all reachable ancestor names.

    Examples:
        >>> sorted(ancestors("format.markup", ontology_parents(codebook.load())))
        ['explanation', 'format', 'meaning', 'register', 'surface']
    """
    seen, stack = set(), list(edges.get(node, ()))
    while stack:
        cur = stack.pop()
        if cur not in seen:
            seen.add(cur)
            stack.extend(edges.get(cur, ()))
    return seen


def fine_to_super(book: dict) -> dict[str, str]:
    """Map each fine code to its primary super-category.

    Args:
        book: Parsed explanation codebook.

    Returns:
        Mapping from fine code name to super-category name.

    Examples:
        >>> fine_to_super(codebook.load())["subword.onset"]
        'surface'
    """
    supers = {n["name"] for n in book.get("super", ()) if n.get("is_a")}
    return {
        fine["name"]: next((p for p in code.get("is_a", ()) if p in supers), code["name"])
        for code in book["code"]
        for fine in code["fine"]
    }


def wilson_width(k: int, n: int, z: float = 1.959964) -> float:
    """Return 95% Wilson score confidence interval width for ``k`` of ``n``.

    Args:
        k: Successes.
        n: Trials.
        z: Normal quantile.

    Returns:
        Width in ``[0, 1]`` (1.0 when ``n <= 0``).

    Examples:
        >>> round(wilson_width(9, 10), 3)
        0.386
    """
    if n <= 0:
        return 1.0
    p = k / n
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / (1.0 + z * z / n)
    return min(1.0, 2.0 * half)


def _index_sisters(records: list[tuple[str, dict]], by_id: dict[str, dict]) -> dict[str, set[str]]:
    sisters: dict[str, set[str]] = defaultdict(set)
    for rid, rec in records:
        sub, verd = rec.get("submission") or {}, rec.get("verdict") or {}
        target = sub.get("sister_of")
        tgt_id = f"{target}.json" if target else ""
        if verd.get("status") != "VERIFIED" or not (tgt := by_id.get(tgt_id)):
            continue
        if (tgt.get("verdict") or {}).get("status") != "VERIFIED":
            continue
        src_f = (sub.get("identifier") or {}).get("model_name", "").split("/", 1)[0].lower()
        tgt_sub = tgt.get("submission") or {}
        tgt_f = (tgt_sub.get("identifier") or {}).get("model_name", "").split("/", 1)[0].lower()
        sisters[rid].add(tgt_f)
        sisters[tgt_id].add(src_f)
    return sisters


def load_registry_index(wiki_dir: Path) -> dict:
    """Scan ``wiki/experiments/`` as raw JSON and index cross-record links.

    Args:
        wiki_dir: Path to the wiki directory.

    Returns:
        Dict with ``records``, ``unit_verdicts``, ``verified_reviewers`` and ``sisters``.
    """
    exp_dir, errata = wiki_dir / "experiments", wiki_dir / "errata.jsonl"
    aside = {
        r
        for line in (errata.read_text().splitlines() if errata.is_file() else ())
        if line.strip() and (row := json.loads(line)).get("set_aside")
        for r in row.get("records", ())
    }
    records, by_id = [], {}
    unit_verdicts: dict[tuple[str, str], set[str]] = defaultdict(set)
    verified_reviewers: dict[tuple[str, str], set[str]] = defaultdict(set)
    # Raw JSON scan avoids heavy Pydantic validation and git-blob resolution.
    for path in sorted(exp_dir.rglob("*.json")):
        rid = str(path.relative_to(exp_dir))
        if rid in aside:
            continue
        rec = json.loads(path.read_text())
        records.append((rid, rec))
        by_id[rid] = rec
        sub, verd = rec.get("submission") or {}, rec.get("verdict") or {}
        key = (rid.rsplit("/", 1)[0], (sub.get("natural_language_explanation") or "").strip())
        if status := verd.get("status"):
            unit_verdicts[key].add(status)
            if status == "VERIFIED" and (rev := verd.get("reviewer_agent_model")):
                verified_reviewers[key].add(rev)
    return {
        "records": records,
        "unit_verdicts": unit_verdicts,
        "verified_reviewers": verified_reviewers,
        "sisters": _index_sisters(records, by_id),
    }


def _probe_counts(verd: dict) -> tuple[int, int, int, int]:
    hn_p = hn_n = ho_p = ho_n = 0
    for probe in verd.get("adversarial_test_results") or ():
        if probe.get("measured", True) is False:
            continue
        if probe.get("kind") == "hard_negative":
            hn_n, hn_p = hn_n + 1, hn_p + int(bool(probe.get("passed")))
        elif probe.get("kind") == "positive_holdout":
            ho_n, ho_p = ho_n + 1, ho_p + int(bool(probe.get("passed")))
    return hn_p, hn_n, ho_p, ho_n


def _self_reviewed(sub: dict, verd: dict) -> bool:
    if (verd.get("metrics") or {}).get("independent_review") is False:
        return True
    rev, pro = verd.get("reviewer_agent_model", ""), sub.get("submitting_agent_model", "")
    return bool(rev and pro and same_agent(rev, pro))


def _grade_downgrades(
    rid: str, rec: dict, index: dict, rules: dict, ev_code: str, mcdc_coverage: float | None
) -> list[dict]:
    sub, verd = rec.get("submission") or {}, rec.get("verdict") or {}
    metrics, policy = verd.get("metrics") or {}, verd.get("policy") or {}
    thresh, out = rules["grade"]["thresholds"], []
    # Risk of bias: self-review, built-in toy corpus, or minimum probe counts.
    rob = [
        m
        for ok, m in (
            (_self_reviewed(sub, verd), "self-reviewed"),
            ((sub.get("provenance") or {}).get("corpus") == BUILTIN_CORPUS, "built-in corpus"),
        )
        if ok
    ]
    eff_hn, eff_ho = metrics.get("effective_hard_negatives"), metrics.get("effective_holdouts")
    if (eff_hn is not None and eff_hn <= policy.get("min_hard_negatives", 6)) or (
        eff_ho is not None and eff_ho <= policy.get("min_holdouts", 3)
    ):
        rob.append("probe count at protocol minimum")
    if rob:
        out.append({"domain": "risk_of_bias", "reason": "; ".join(rob)})
    # Inconsistency, indirectness and imprecision checks per Guyatt et al. (2008).
    key = (rid.rsplit("/", 1)[0], (sub.get("natural_language_explanation") or "").strip())
    if verd.get("status") == "VERIFIED" and index["unit_verdicts"].get(key, set()) - {"VERIFIED"}:
        out.append({"domain": "inconsistency", "reason": "conflicting verdict on same unit"})
    if ev_code != "direct":
        out.append({"domain": "indirectness", "reason": f"evidence code is {ev_code}"})
    elif mcdc_coverage is not None and mcdc_coverage < 1.0:
        out.append({"domain": "indirectness", "reason": f"MC/DC coverage {mcdc_coverage:.0%}"})
    hn_p, hn_n, ho_p, ho_n = _probe_counts(verd)
    max_w = thresh["max_wilson_width"]
    if (
        hn_n < thresh["min_measured_hard_negatives"]
        or ho_n < thresh["min_measured_holdouts"]
        or wilson_width(hn_p, hn_n) > max_w
        or wilson_width(ho_p, ho_n) > max_w
    ):
        out.append({"domain": "imprecision", "reason": f"hn={hn_p}/{hn_n}, ho={ho_p}/{ho_n}"})
    return out


def _grade_upgrades(
    rid: str, rec: dict, index: dict, rules: dict, has_dose_response: bool
) -> list[dict]:
    sub, verd = rec.get("submission") or {}, rec.get("verdict") or {}
    metrics, causal = verd.get("metrics") or {}, verd.get("causal_metrics") or {}
    thresh, out = rules["grade"]["thresholds"], []
    spec, sens = metrics.get("specificity") or 0.0, metrics.get("sensitivity") or 0.0
    best_c = max(causal.get("sufficiency_score") or 0.0, causal.get("necessity_score") or 0.0)
    if (
        spec >= thresh["large_effect_specificity"]
        and sens >= thresh["large_effect_sensitivity"]
        and (causal.get("pairs_scored") or 0) >= 1
        and best_c >= thresh["large_effect_causal_percentile"]
    ):
        out.append({"domain": "large_effect", "reason": f"spec={spec:.2f}, causal={best_c:.2f}"})
    if has_dose_response:
        out.append({"domain": "dose_response", "reason": "dose-response fit recorded"})
    own_fam = (sub.get("identifier") or {}).get("model_name", "").split("/", 1)[0].lower()
    cross = sorted(f for f in index["sisters"].get(rid, set()) if f and f != own_fam)
    if cross:
        out.append({"domain": "cross_family_sister", "reason": f"sisters in {cross}"})
    return out


def bradford_hill(
    rid: str, rec: dict, index: dict, rules: dict, has_dose_response: bool = False
) -> dict[str, dict[str, str]]:
    """Evaluate all 9 Bradford Hill criteria for one VERIFIED claim.

    Args:
        rid: Record ID.
        rec: Raw record dict.
        index: Cross-record index from :func:`load_registry_index`.
        rules: Parsed ``evidence.toml``.
        has_dose_response: Whether an external dose-response fit exists (#3567).

    Returns:
        Mapping from criterion name to ``{"status": "present"|"missing", "reason": str}``.
    """
    sub, verd = rec.get("submission") or {}, rec.get("verdict") or {}
    metrics, causal = verd.get("metrics") or {}, verd.get("causal_metrics") or {}
    gates, thresh = metrics.get("gates") or {}, rules["grade"]["thresholds"]
    key = (rid.rsplit("/", 1)[0], (sub.get("natural_language_explanation") or "").strip())
    # Evaluate Hill's (1965) nine criteria against concrete protocol evidence.
    best_c = max(causal.get("sufficiency_score") or 0.0, causal.get("necessity_score") or 0.0)
    spec, sens = metrics.get("specificity") or 0.0, metrics.get("sensitivity") or 0.0
    pairs_ok = (causal.get("pairs_scored") or 0) >= 1
    strong = (pairs_ok and best_c >= thresh["strength_causal_percentile"]) or (
        spec >= thresh["strength_specificity"] and sens >= thresh["strength_sensitivity"]
    )
    n_rev = len(index["verified_reviewers"].get(key, set()))
    s_fams, rivals = sorted(index["sisters"].get(rid, ())), verd.get("rivals") or {}
    specific = (
        bool(gates.get("specificity"))
        and gates.get("beats_confound_baseline", True) is not False
        and (not rivals or rivals.get("survivor") == 0)
    )
    plaus = [
        k for k in ("vocabulary_lens", "input_attribution", "wiring", "patchscope") if sub.get(k)
    ]
    coher = [k for k in ("wordnet_specificity", "manifold", "steering", "prior_art") if sub.get(k)]
    exp_ok = pairs_ok or bool(verd.get("joint_ablation") or sub.get("steering"))
    checks = {
        "strength": (strong, f"spec={spec:.2f}, sens={sens:.2f}, causal={best_c:.2f}"),
        "consistency": (n_rev >= 2 or bool(s_fams), f"reviewers={n_rev}, sisters={len(s_fams)}"),
        "specificity": (specific, "specificity and confound/rival checks"),
        "temporality": (bool(metrics.get("lookahead_consistent")), "lookahead consistency check"),
        "biological_gradient": (has_dose_response, "dose-response fit (#3567)"),
        "plausibility": (bool(plaus), ",".join(plaus) or "no mechanistic readout"),
        "coherence": (bool(coher), ",".join(coher) or "no external coherence readout"),
        "experiment": (exp_ok, "causal patching, joint ablation or steering"),
        "analogy": (bool(s_fams), f"verified sister families={s_fams}"),
    }
    return {
        k: {"status": "present" if ok else "missing", "reason": msg}
        for k, (ok, msg) in checks.items()
    }


def rate_record(
    rid: str,
    rec: dict,
    index: dict,
    rules: dict,
    *,
    evidence_code: str | None = None,
    mcdc_coverage: float | None = None,
    has_dose_response: bool = False,
) -> dict:
    """Compute evidence code, GRADE rating and Bradford Hill checklist for a record.

    Args:
        rid: Record ID.
        rec: Raw record dict.
        index: Cross-record index from :func:`load_registry_index`.
        rules: Parsed ``evidence.toml``.
        evidence_code: Optional evidence code override.
        mcdc_coverage: Optional MC/DC probe coverage fraction (#3561).
        has_dose_response: Whether a dose-response fit exists (#3567).

    Returns:
        Rating dict with GRADE certainty and Bradford Hill checklist.
    """
    sub, verd = rec.get("submission") or {}, rec.get("verdict") or {}
    status = verd.get("status") or "UNREVIEWED"
    fallback = "similarity" if sub.get("sister_of") else "predicted"
    ev_code = evidence_code or ("direct" if status == "VERIFIED" else fallback)
    starts = {e["name"]: e["starting_grade"] for e in rules["evidence_code"]}
    levels = rules["grade"]["levels"]
    downs = _grade_downgrades(rid, rec, index, rules, ev_code, mcdc_coverage)
    ups = _grade_upgrades(rid, rec, index, rules, has_dose_response)
    no_rob = not (
        rules["grade"].get("upgrade_requires_no_risk_of_bias")
        and any(d["domain"] == "risk_of_bias" for d in downs)
    )
    idx = levels.index(starts[ev_code]) - len(downs) + (len(ups) if no_rob else 0)
    grade = levels[max(0, min(len(levels) - 1, idx))]
    bh = bradford_hill(rid, rec, index, rules, has_dose_response) if status == "VERIFIED" else None
    return {
        "id": rid,
        "verdict": status,
        "evidence_code": ev_code,
        "starting_grade": starts[ev_code],
        "grade": grade,
        "downgrades": downs,
        "upgrades": ups,
        "bradford_hill": bh,
        "rules_version": rules["version"],
    }


def summarize_ratings(ratings: list[dict]) -> dict:
    """Aggregate GRADE certainty and Bradford Hill counts across VERIFIED claims.

    Args:
        ratings: List of dicts returned by :func:`rate_record`.

    Returns:
        Summary counts dict.
    """
    ver = [r for r in ratings if r["verdict"] == "VERIFIED"]
    bh = Counter(
        c for r in ver for c, i in (r["bradford_hill"] or {}).items() if i["status"] == "present"
    )
    return {
        "total_records": len(ratings),
        "verified": len(ver),
        "grades": dict(Counter(r["grade"] for r in ver)),
        "downgrades": dict(Counter(d["domain"] for r in ver for d in r["downgrades"])),
        "upgrades": dict(Counter(u["domain"] for r in ver for u in r["upgrades"])),
        "bradford_hill_present": dict(bh),
    }


@click.group()
def cli() -> None:
    """Ontology, evidence code, GRADE and Bradford Hill tools."""


@cli.command(name="check")
def check_command() -> None:
    """Validate the ``is_a`` ontology DAG and ``evidence.toml`` rules."""
    edges, rules = ontology_parents(codebook.load()), load_evidence()
    levels = set(rules["grade"]["levels"])
    if not is_dag(edges):
        raise click.ClickException("explanations.toml ontology has a cycle or missing parent")
    if any(ev["starting_grade"] not in levels for ev in rules["evidence_code"]):
        raise click.ClickException("evidence_code has unknown starting_grade")
    if len(rules["bradford_hill"]) != 9:
        raise click.ClickException("expected 9 Bradford Hill criteria")
    click.echo(f"ok: {len(edges)} ontology nodes, {len(rules['evidence_code'])} evidence codes")


@cli.command(name="rate")
@click.option("--wiki", "wiki_dir", default=Path("wiki"), type=click.Path(path_type=Path))
@click.option("--out", default=None, type=click.Path(dir_okay=False, path_type=Path))
def rate_command(wiki_dir: Path, out: Path | None) -> None:
    """Rate registry records under ``evidence.toml`` and print the VERIFIED summary.

    Args:
        wiki_dir: Path to the wiki directory.
        out: Optional JSONL file for per-record ratings.
    """
    rules, index = load_evidence(), load_registry_index(wiki_dir)
    ratings = [rate_record(rid, rec, index, rules) for rid, rec in index["records"]]
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r) + "\n" for r in ratings))
    click.echo(json.dumps(summarize_ratings(ratings), indent=2, sort_keys=True))


@cli.command(name="levels")
@click.argument("codings", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
def levels_command(codings: tuple[Path, ...]) -> None:
    """Measure Krippendorff's alpha at ``super``, ``coarse`` and ``fine`` ontology levels.

    Args:
        codings: Two or more coder JSONL files.

    Raises:
        click.UsageError: Fewer than two codings given.
    """
    if len(codings) < 2:
        raise click.UsageError("give two or more codings")
    f2s = fine_to_super(codebook.load())
    rows = [[{**r, "super": f2s[r["fine"]]} for r in codebook.read_jsonl(p)] for p in codings]
    result = {lvl: codebook.agreement(rows, lvl) for lvl in ("super", "coarse", "fine")}
    click.echo(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    cli()
