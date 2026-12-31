"""Do VERIFIED explanations carry to a matched pole of another model? (issues #3189, #3817).

A transfer study (``audit --sister-of``) audits a pole of one model with the VERIFIED
explanation of a pole of another model, unchanged. The script reads two sets of studies:

* **All studies.** Every transfer study between GPT-2 small, Qwen2.5-0.5B and Qwen2.5-1.5B.
  Each verdict is measured again under one protocol
  (``docs/analyses/explanation-transfer-reevaluated.jsonl``, from
  ``scripts/explanation_transfer_reevaluate.py``). Each tested pole counts once, by its first
  study. The script sorts each tested pole by what it is to the source pole, from
  ``docs/analyses/sister-neurons.jsonl``:

  * ``sister``: the source's closest match in that model, a mutual best match above the
    rotated baseline.
  * ``match``: another of the source's top matches in that model.
  * ``random``: any other pole of that model.

* **The designed control.** The 30 pairs of batches 1 to 15 of #3817
  (``papers/explanations-across-models/control.jsonl``). Each pair tests one source on its
  closest match and on a random pole of the same model, with the same agents. The file also
  lists the random draws that stopped because the pole was on for most tokens.

A record of the control that has no ``sister_of`` is not in the re-measured rows. The
script then reads its stored verdict, which is under the same protocol.

    uv run python scripts/explanation_transfer.py \\
        --out papers/explanations-across-models/results.jsonl
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import click

from openinterpretability.builder.pages.learned_baseline import fisher_exact, wilson
from openinterpretability.crossmodel.sisters import SisterRow
from openinterpretability.scans.baseline import sign_test

ROWS = Path("docs/analyses/sister-neurons.jsonl")
REEVALUATED = Path("docs/analyses/explanation-transfer-reevaluated.jsonl")
CONTROL = Path("papers/explanations-across-models/control.jsonl")
KINDS = ("sister", "match", "random")
# The paper's models. The Pythia-70m studies are left out: its tokenizer is neither GPT-2's
# nor Qwen's, so the tokenizer split does not cover it.
MODELS = ("openai-community/gpt2", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B")


def model_of(slug: str) -> str:
    """Return the Hugging Face model name of a pole slug, such as ``Qwen/Qwen2.5-0.5B``.

    Args:
        slug: Pole slug whose first part is the model name with ``--`` for ``/``.
    """
    return slug.split("/", 1)[0].replace("--", "/", 1)


def classify(rows: dict, source: str, model: str, slug: str) -> tuple[str, float | None]:
    """(class, correlation) of the pole ``slug`` of ``model`` against the pole ``source``.

    Args:
        rows: Mapping from ``(source, model)`` pairs to ``SisterRow`` match records.
        source: Slug of the source pole whose explanation was transferred.
        model: Target model name where the tested pole lives.
        slug: Slug of the tested pole in ``model``.
    """
    row = rows.get((source, model))
    if row is None:
        return "random", None
    if row.sister is not None and row.sister.slug(model) == slug:
        return "sister", row.sister.pearson
    for match in row.matches:
        if match.slug(model) == slug:
            return "match", match.pearson
    return "random", None


def tokenizer_pair(source: str, model: str) -> str:
    """Return ``same`` if both models are Qwen2.5, or ``cross`` otherwise.

    Args:
        source: Slug of the source pole, prefixed by its Hugging Face owner.
        model: Target model name in ``owner/name`` form.
    """
    return "same" if source.startswith("Qwen--") == model.startswith("Qwen/") else "cross"


def stored_row(record: str, source: str) -> dict:
    """One study row in the form of the re-measured rows, from the record's stored verdict.

    Args:
        record: Path of the study's record.
        source: Slug and experiment of the source pole, ``<pole>/<experiment>``.
    """
    data = json.loads(Path(record).read_text(encoding="utf-8"))
    verdict, path = data["verdict"], Path(record)
    return {
        "source": source.rsplit("/", 1)[0], "pole": "/".join(path.parts[-4:-1]),
        "experiment": path.stem, "model": data["submission"]["identifier"]["model_name"],
        "record": record, "protocol_after": verdict["policy"]["protocol_version"],
        "verdict_after": verdict["status"],
        "balanced_accuracy_after": verdict["metrics"]["balanced_accuracy"],
    }  # fmt: skip


def study(rows: dict, measured: dict, kind: str | None = None) -> dict:
    """One output row for one study, with its class from the sister search.

    Args:
        rows: Mapping from ``(source, model)`` pairs to ``SisterRow`` match records.
        measured: A re-measured row, or one from :func:`stored_row`.
        kind: The study's class. With ``None``, the class comes from the sister search.
    """
    source, model, slug = measured["source"], measured["model"], measured["pole"]
    found, r = classify(rows, source, model, slug)
    return {
        "kind": "study", "class": kind or found, "source": source, "pole": slug,
        "experiment": measured["experiment"], "protocol": measured["protocol_after"],
        "status": measured["verdict_after"],
        "balanced_accuracy": measured["balanced_accuracy_after"], "pearson": r,
        "tokenizer": tokenizer_pair(source, model),
    }  # fmt: skip


def studies(rows: dict, measured: list[dict]) -> list[dict]:
    """One row per tested pole of the paper's models, from its first study.

    Args:
        rows: Mapping from ``(source, model)`` pairs to ``SisterRow`` match records.
        measured: Re-measured rows and stored rows, one per study.
    """
    seen, out = set(), []
    for m in sorted(measured, key=lambda m: (m["experiment"], m["pole"])):
        if m["pole"] in seen or m["model"] not in MODELS or model_of(m["source"]) not in MODELS:
            continue
        seen.add(m["pole"])
        out.append(study(rows, m))
    return out


def summary(found: list[dict], name: str, tokenizer: str | None = None,
            scope: str = "all") -> dict:  # fmt: skip
    """The share VERIFIED and REJECTED and the balanced accuracy of one class.

    Args:
        found: Study rows from :func:`studies` or :func:`control`.
        name: Study class to aggregate (``sister``, ``match``, or ``random``).
        tokenizer: Optional tokenizer-pair filter (``same``, ``cross``, or ``None`` for all).
        scope: ``all`` for all studies, or ``control`` for the designed control.
    """
    rows = [s for s in found if s["class"] == name and tokenizer in (None, s["tokenizer"])]
    n = len(rows)
    verified = sum(s["status"] == "VERIFIED" for s in rows)
    rejected = sum(s["status"] == "REJECTED" for s in rows)
    accuracy = [s["balanced_accuracy"] for s in rows if s["balanced_accuracy"] is not None]

    # Compute Wilson intervals across all n studies in this class, or None when empty.
    def interval(k):
        """Return the rounded 95% Wilson interval for ``k`` of ``n`` studies.

        Args:
            k: Count of studies matching the target status.
        """
        return [round(x, 4) for x in wilson(k, n)] if n else None

    return {
        "kind": "class", "scope": scope, "class": name, "tokenizer": tokenizer or "all",
        "studies": n, "verified": verified, "verified_ci95": interval(verified),
        "rejected": rejected, "rejected_ci95": interval(rejected),
        "median_balanced_accuracy": round(statistics.median(accuracy), 4) if accuracy else None,
        "mean_balanced_accuracy": round(statistics.mean(accuracy), 4) if accuracy else None,
    }  # fmt: skip


def count(rows: list[dict], status: str) -> int:
    """Count study rows with the given verdict status.

    Args:
        rows: Study rows to count.
        status: Target verdict string such as ``VERIFIED`` or ``REJECTED``.
    """
    return sum(s["status"] == status for s in rows)


def significant(p: float | None) -> float | None:
    """Return ``p`` rounded to 3 significant digits, so that a small p-value stays readable.

    Args:
        p: A p-value, or ``None`` when no test was possible.
    """
    return None if p is None else float(f"{p:.3g}")


def fisher(first: list[dict], second: list[dict], status: str) -> float:
    """Two-sided Fisher p-value that ``status`` is as common in ``first`` as in ``second``.

    Args:
        first: Study rows of one class.
        second: Study rows of the other class.
        status: Verdict string such as ``VERIFIED`` or ``REJECTED``.
    """
    return significant(fisher_exact(count(first, status), len(first),
                                    count(second, status), len(second)))  # fmt: skip


def tests(found: list[dict]) -> dict:
    """Fisher tests of closest matches against other matches, and r by verdict.

    Args:
        found: Study rows from :func:`studies`.
    """
    sisters = [s for s in found if s["class"] == "sister"]
    matches = [s for s in found if s["class"] == "match"]
    randoms = [s for s in found if s["class"] == "random"]
    # Restrict Pearson correlation summaries to rows that matched a sister or top match.
    with_r = [s for s in found if s["pearson"] is not None]
    verified_r = [s["pearson"] for s in with_r if s["status"] == "VERIFIED"]
    other_r = [s["pearson"] for s in with_r if s["status"] != "VERIFIED"]
    return {
        "kind": "tests", "scope": "all",
        "verified_p": fisher(sisters, matches, "VERIFIED"),
        "rejected_p": fisher(sisters, matches, "REJECTED"),
        "verified_p_random": fisher(sisters, randoms, "VERIFIED"),
        "rejected_p_random": fisher(sisters, randoms, "REJECTED"),
        "median_r_verified": round(statistics.median(verified_r), 4),
        "median_r_other": round(statistics.median(other_r), 4),
        "median_r_sister": round(statistics.median(s["pearson"] for s in with_r
                                                   if s["class"] == "sister"), 4),
        "median_r_match": round(statistics.median(s["pearson"] for s in with_r
                                                  if s["class"] == "match"), 4),
        "studies_with_r": len(with_r),
    }  # fmt: skip


def control(rows: dict, listed: list[dict], measured: dict) -> list[dict]:
    """The study rows of the designed control, each with its batch and its listed class.

    Args:
        rows: Mapping from ``(source, model)`` pairs to ``SisterRow`` match records.
        listed: The ``study`` rows of the control file.
        measured: Re-measured rows by record path.
    """
    out = []
    for c in listed:
        m = measured.get(c["record"]) or stored_row(c["record"], c["source"])
        row = study(rows, m, c["class"])
        found, _ = classify(rows, m["source"], m["model"], m["pole"])
        out.append({**row, "scope": "control", "batch": c["batch"], "pr": c["pr"],
                    "search_class": found})  # fmt: skip
    return out


def paired(found: list[dict], stops: list[dict]) -> dict:
    """The paired tests of the designed control, over its sources.

    Each source has one closest match and one random pole. The sign test asks whether the
    closest match has the higher balanced accuracy as often as the random pole does.

    Args:
        found: Study rows from :func:`control`.
        stops: The ``stop`` rows of the control file: random draws on for most tokens.
    """
    pairs: dict[str, dict] = {}
    for s in found:
        pairs.setdefault(s["source"], {})[s["class"]] = s
    if any(set(p) != {"sister", "random"} for p in pairs.values()):
        raise click.ClickException("each source of the control needs one closest match "
                                   "and one random pole")  # fmt: skip
    diffs = [p["sister"]["balanced_accuracy"] - p["random"]["balanced_accuracy"]
             for p in pairs.values()]  # fmt: skip
    sisters = [p["sister"] for p in pairs.values()]
    randoms = [p["random"] for p in pairs.values()]
    stopped = {}
    for s in stops:
        model = model_of(s["record"].removeprefix("wiki/draws/"))
        stopped[model] = stopped.get(model, 0) + 1
    drawn = {m: stopped.get(m, 0) + sum(model_of(r["pole"]) == m for r in randoms)
             for m in MODELS}  # fmt: skip
    return {
        "kind": "tests", "scope": "control", "pairs": len(pairs),
        "sister_higher": sum(d > 0 for d in diffs), "random_higher": sum(d < 0 for d in diffs),
        "sign_test_p": significant(sign_test(diffs)),
        "median_difference": round(statistics.median(diffs), 4),
        "verified_p": fisher(sisters, randoms, "VERIFIED"),
        "rejected_p": fisher(sisters, randoms, "REJECTED"),
        "search_agrees": sum(s["search_class"] == s["class"] for s in found),
        "stopped_by_model": stopped, "random_draws_by_model": drawn,
    }  # fmt: skip


def read_jsonl(path: Path) -> list[dict]:
    """Return the rows of a JSON Lines file.

    Args:
        path: Path of the file.
    """
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@click.command()
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(out: Path) -> None:
    """Classify every transfer study and the designed control, and write the results.

    Args:
        out: Output path for the JSON Lines results file.
    """
    rows = {(r.slug, r.other): r for r in map(SisterRow.model_validate_json, ROWS.open())}
    measured = {m["record"]: m for m in read_jsonl(REEVALUATED)}
    listed = read_jsonl(CONTROL)
    designed = control(rows, [c for c in listed if c["kind"] == "study"], measured)
    unlinked = [stored_row(c["record"], c["source"]) for c in listed
                if c["kind"] == "study" and c["record"] not in measured]  # fmt: skip
    found = studies(rows, [*measured.values(), *unlinked])
    results = [summary(found, k) for k in KINDS]
    results += [summary(found, k, t) for k in KINDS for t in ("same", "cross")]
    results += [tests(found)]
    results += [summary(designed, k, None, "control") for k in ("sister", "random")]
    results += [summary(designed, k, t, "control") for k in ("sister", "random")
                for t in ("same", "cross")]  # fmt: skip
    results += [paired(designed, [c for c in listed if c["kind"] == "stop"])]
    head = len(results)
    results += [*found, *designed]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    for r in results[:head]:
        click.echo(json.dumps(r))


if __name__ == "__main__":
    main()
