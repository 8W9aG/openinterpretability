"""Measure transfer on an independently qualified, frozen set of facts."""

import json

import torch

from scripts.knowledge import known_facts as k
from scripts.knowledge import name_eval as n
from scripts.knowledge import relations as r


def mixed(tok, i):
    """Change the replacement and request without loading any recall scores.

    Args:
        tok: Tokenizer.
        i: Original entity index.

    Returns:
        Records, aligned inputs, matched probes and full-name targets.
    """
    records, probes, answers = [], [], []
    clean, donor, targets, starts = [], [], [], []
    for kind in k.KINDS:
        prompts = k.forms(kind)
        group = r.panel(kind, requests=prompts, swap=3)[2 * i : 2 * i + 2]
        x, y, labels, start = r.encode(tok, kind, group)
        # The name decoder scores full answers independently of first-token scoring.
        if kind in n.NAMES:
            for j, (_, tail) in enumerate(prompts):
                labels[2 * j + 1] = None
                probes.append(f"{kind.capitalize()}: {group[0][3]}" + tail)
                answers.append(n.NAMES[kind][i ^ 3])
        records.extend(group)
        clean.extend(x)
        donor.extend(y)
        targets.extend(labels)
        starts.append(start)
    return records, (clean, donor, targets, torch.cat(starts)), probes, answers


def outcomes(row, index):
    """Separate failures to select an entity from failures on its associated fact.

    Args:
        row: Predictions for one subject.
        index: Relation position in the mixed batch.

    Returns:
        Per-form entity and fact success flags for each policy.
    """
    result = {}
    for policy, names in (("clean", "original"), ("literal", "replacement"), ("separate", "names")):
        arm = row[policy]
        rows = arm["rows"] if policy == "separate" else arm
        pairs = []
        for j in range(3):
            pos = 10 * index + 2 * j
            if index < 2:
                fact = rows[pos + 1]["hit"]
            else:
                generated = arm[names] if policy == "separate" else row[names]
                fact = generated[(index - 2) * 3 + j]["hit"]
            pairs.append([rows[pos]["hit"], fact])
        result[policy] = pairs
    return result


def score(manifest, results):
    """Join by replacement identity so the same qualification applies to any pairing.

    Args:
        manifest: Independent direct recall results.
        results: Mixed batches including excluded facts.

    Returns:
        Per-fact outcomes and stability checks.
    """
    out = {}
    for index, kind in enumerate(k.KINDS):
        facts = {x["entity"]: x["hits"] for x in manifest[kind]}
        cases = {}
        for row in results:
            entity = row["records"][2 * index][3]
            if entity in cases:
                raise ValueError("Duplicate replacement")
            cases[entity] = dict(recall=facts[entity], arms=outcomes(row, index))
        if cases.keys() != facts.keys():
            raise ValueError("Incomplete evaluation panel")
        out[kind] = cases
    # Include every protected prompt, even for facts below the recall threshold.
    drift = [
        x["top"] != y["top"]
        for row in results
        for i, (x, y) in enumerate(zip(row["clean"], row["separate"]["rows"], strict=True))
        if i % 10 >= 6
    ]
    return dict(
        cases=out,
        controls=len(drift),
        changed=sum(drift),
        rollback=all(x["clean"] == x["rollback"] for x in results),
    )


def totals(cases, threshold, policy):
    """Count each question once and each fact once for the consistency measure.

    Args:
        cases: One relation's per-entity evidence.
        threshold: Minimum correct direct probes.
        policy: Clean, literal or separate.

    Returns:
        Counts with explicit denominators, including empty strata.
    """
    eligible = [x["arms"][policy] for x in cases.values() if x["recall"] >= threshold]
    pairs = [pair for group in eligible for pair in group]
    return dict(
        facts=len(eligible),
        questions=len(pairs),
        entity=sum(x for x, _ in pairs),
        fact=sum(y for _, y in pairs),
        joint=sum(x and y for x, y in pairs),
        consistent=sum(all(x and y for x, y in group) for group in eligible),
    )


def main():
    """Use the existing recall manifest and save fresh and retrospective comparisons."""
    manifest = json.loads((r.p.ROOT / "premise-known-facts.json").read_text())
    fresh = n.evaluate(mixed)
    r.p.write("known-transfer", fresh)
    replay = json.loads((r.p.ROOT / "premise-name-eval.json").read_text())
    report = dict(fresh=score(manifest, fresh), replay=score(manifest, replay))
    for key, panel in report.items():
        for kind, cases in panel["cases"].items():
            print(key, kind, totals(cases, 2, "separate"))
    r.p.write("known-report", report)


if __name__ == "__main__":  # pragma: no cover
    main()
