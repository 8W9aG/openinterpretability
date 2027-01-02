"""Export a dry-run plan for the existing fix frontier command."""

import argparse
import json
from pathlib import Path

from openinterpretability.fix.frontier import choose, read_rows

METHODS = ("ridge", "ft", "rome", "memit")
MINIMUM = {"direct": 0.99, "question": 0.95, "hops": 0.90}
MAXIMUM = {"changed": 0.001, "unrelated": 0.001, "general_loss": 0.001}


def rate(pair):
    """Validate a numerator and denominator before taking the ratio.

    Args:
        pair: Counts followed by optional uncertainty values.

    Returns:
        Observed proportion.

    Raises:
        ValueError: Invalid or empty evidence.
    """
    n, total = pair[:2]
    if type(n) is not int or type(total) is not int or not 0 <= n <= total or total == 0:
        raise ValueError("Expected integer counts and a positive denominator")
    return n / total


def row(name, result):
    """Mark failed or incomplete results as nonselectable controls.

    Args:
        name: Unique method.
        result: Matched evaluation result.

    Returns:
        Plan row with metrics and failed constraints.
    """
    metrics = {k: rate(result[k]) for k in (*MINIMUM, *MAXIMUM) if k in result}
    failures = [k for k, v in MINIMUM.items() if metrics.get(k, -1) < v]
    failures.extend(k for k, v in MAXIMUM.items() if metrics.get(k, 2) > v)
    return dict(
        setting=name,
        control=bool(failures),
        failed=failures,
        metrics=metrics,
        generality=metrics.get("question", 0),
        interference=metrics.get("changed", 1),
    )


def export(source, destination):
    """Write and reread a comparison artifact without touching any weights.

    Args:
        source: Matched study JSON.
        destination: New plan path.

    Returns:
        Reloaded fix summary.
    """
    evidence = json.loads(source.read_text())
    rows = [row(name, evidence.get(name, {})) for name in METHODS]
    with destination.open("x", encoding="utf8") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")
    return choose(read_rows(destination), floor=MINIMUM["question"])


def main():
    """Return a failure status after exporting an all-rejected plan."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = export(args.source, args.output)
    print(json.dumps(summary))
    if summary["chosen"] is None:
        raise SystemExit("No eligible knowledge edit. Research report only.")


if __name__ == "__main__":
    main()
