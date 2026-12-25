"""The proposer side of prompt A/B noise: three proposals of one unit, on pooled probes.

Issue #5766, docs/analyses/proposer-noise.md. ``ab-variance.md`` measured the reviewer side
of a prompt A/B test's noise. This study measures the proposer side. Three
``neuron-proposer`` subagents answer one prompt for each unit, each in a private folder.
Then the reviewer side is held fixed: each unit's hypotheses are scored on one pooled probe
set.

The pooled probes come from the protocol's rival readings (``core/analysis/rivals.py``, #3197). For
proposal K, a ``neuron-reviewer`` subagent gets submission K with the other two proposals as
its rival readings. So each of its 30 probes carries a label for all three hypotheses. Each
unit then has 90 probes, each labelled under each hypothesis, and each hypothesis is the
main target of 30 of them.

    uv run python scripts/proposer_noise.py sample
    # run each printed audit command; a neuron-proposer answers each uNN/pK/ev.prompt.md
    uv run python scripts/proposer_noise.py submit --agent-model external/claude-opus-5-5
    uv run python scripts/proposer_noise.py prepare-review
    # a neuron-reviewer answers each uNN/pK/review.prompt.md in review.probes.json
    uv run python scripts/proposer_noise.py measure --agent-model external/claude-sonnet-5-5
    uv run python scripts/proposer_noise.py report
"""

from __future__ import annotations

import json
import math
import random
import shutil
import statistics
import subprocess
from pathlib import Path

import click

ROOT = Path(__file__).parents[1]
WORK = ROOT / "exchange" / "proposer-noise"
REPORT = ROOT / "docs" / "analyses" / "proposer-noise.json"
MODELS = ("openai-community/gpt2", "Qwen/Qwen2.5-0.5B")
PROTOCOL = "0.11"
SEED = 5766
UNITS = 20
PROPOSALS = 3
N_PROBES = 30
CORPUS = "corpus.jsonl"  # the repository's default scan corpus
WINDOW_TOKENS = 512  # GPT-2 reads at most 1,024 tokens, and some documents are longer
SHIFT = 0.05  # the balanced-accuracy shift that a prompt A/B should detect (ab-variance.md)
Z_POWER = 1.96 + 0.84  # two-sided 5% test at 80% power (ab-variance.md)
# The reviewer side, from ab-variance.md: the SD of the paired difference of two reviews of
# one submission, with 30 and with 20 probes.
REVIEWER_SD = {30: 0.081, 20: 0.103}
STATUSES = ("VERIFIED", "NEEDS_REVISION", "REJECTED")


@click.group()
def cli() -> None:
    """The proposer side of prompt A/B noise."""


def records(wiki_dir: Path):
    """(path, record) for every neuron-pole record of :data:`MODELS`, in path order.

    Args:
        wiki_dir: The directory of the experiment records.
    """
    from openinterpretability.core.schemas import AuditRecord

    paths = (p for m in MODELS for p in (wiki_dir / m.replace("/", "--")).glob("L*/N*/*.json"))
    for path in sorted(paths):
        record = AuditRecord.model_validate_json(path.read_text())
        if record.submission.identifier.kind == "mlp_neuron_pole":
            yield path, record


def sample(rows, per_model: int, seed: int):
    """Draw ``per_model`` distinct random-selection units of each model in :data:`MODELS`.

    Each unit is drawn with its first record in path order, from the protocol
    :data:`PROTOCOL` records whose unit was chosen at random.

    Args:
        rows: (path, record) pairs, in a fixed order.
        per_model: How many units to draw from each model.
        seed: The seed of the draw.

    Returns:
        The drawn (path, record) pairs, model by model.
    """
    pools: dict[str, dict[str, tuple]] = {m: {} for m in MODELS}
    for path, record in rows:
        sub = record.submission
        model = sub.identifier.model_name
        if (
            model in pools
            and record.verdict.policy.protocol_version == PROTOCOL
            and sub.provenance.selection == "random"
        ):
            pools[model].setdefault(str(sub.identifier), (path, record))
    rng = random.Random(seed)
    return [pools[m][u] for m in MODELS for u in rng.sample(sorted(pools[m]), per_model)]


def audit_command(record, evidence: Path) -> list[str]:
    """The ``audit --evidence-out`` command that writes one proposer's evidence and prompt.

    Every unit is scanned on one corpus, :data:`CORPUS`. The records' scans used several
    corpora, and the study needs only that a unit's three proposers see the same evidence.

    Args:
        record: The record of the unit.
        evidence: The evidence JSON to write; the prompt goes beside it.
    """
    ident = record.submission.identifier
    return [
        "uv", "run", "open-interpretability", "audit", "--model", ident.model_name,
        "--layer", str(ident.layer), "--neuron", str(ident.neuron_idx), "--pole", ident.pole,
        "--corpus", CORPUS, "--window-tokens", str(WINDOW_TOKENS),
        "--evidence-out", str(evidence), "--device", "auto",
    ]  # fmt: skip


@cli.command("sample")
@click.option("--wiki-dir", default="wiki/experiments", type=click.Path(path_type=Path))
@click.option("--run/--no-run", default=True, help="Run the audit commands, or only print.")
def sample_cmd(wiki_dir, run):
    """Draw the units, and write each proposer's evidence and prompt in uNN/pK/.

    One audit writes p1's evidence and prompt. The other proposers get a copy of that
    evidence, and the same prompt with their own folder in its paths. So the three see
    identical evidence.

    Args:
        wiki_dir: The directory of the experiment records.
        run: Whether to run the audit commands.
    """
    drawn = sample(records(wiki_dir), UNITS // len(MODELS), SEED)
    for i, (path, record) in enumerate(drawn):
        unit = WORK / f"u{i:02d}"
        first = unit / "p1"
        first.mkdir(parents=True, exist_ok=True)
        (unit / "record.txt").write_text(str(path))
        cmd = audit_command(record, first / "ev.json")
        click.echo(" ".join(cmd))
        if not run:
            continue
        if not (first / "ev.prompt.md").exists():
            subprocess.run(cmd, check=True, cwd=ROOT)
        copy_proposal(unit)
        click.echo(f"{unit.name}: {record.submission.identifier}")


def copy_proposal(unit: Path) -> None:
    """Copy p1's evidence and prompt to each other proposal folder that lacks them.

    Args:
        unit: The unit's folder.
    """
    prompt = (unit / "p1" / "ev.prompt.md").read_text()
    for k in range(2, PROPOSALS + 1):
        folder = unit / f"p{k}"
        if (folder / "ev.prompt.md").exists():
            continue
        folder.mkdir(exist_ok=True)
        shutil.copyfile(unit / "p1" / "ev.json", folder / "ev.json")
        (folder / "ev.prompt.md").write_text(
            prompt.replace(f"{unit.name}/p1/", f"{unit.name}/p{k}/")
        )


@cli.command()
@click.option("--agent-model", required=True, help="The proposers, as they reported.")
def submit(agent_model):
    """Turn each answered uNN/pK/ev.hypothesis.json into uNN/pK/submission.json.

    Args:
        agent_model: The proposers' model.
    """
    for hyp in sorted(WORK.glob("u*/p*/ev.hypothesis.json")):
        out = hyp.with_name("submission.json")
        if out.exists():
            continue
        cmd = [
            "uv", "run", "open-interpretability", "audit",
            "--evidence", str(hyp.with_name("ev.json")), "--hypothesis", str(hyp),
            "--agent-model", agent_model, "--out", str(out), "--device", "auto",
        ]  # fmt: skip
        subprocess.run(cmd, check=True, cwd=ROOT)


def proposals(unit: Path) -> list[Path]:
    """The unit's proposal folders, p1 first.

    Args:
        unit: The unit's folder.
    """
    return sorted(p for p in unit.glob("p*") if p.is_dir())


def with_rivals(submissions: list, k: int):
    """Submission ``k``, with the unit's other proposals as its rival readings, in order.

    Args:
        submissions: The unit's submissions, p1 first.
        k: The index of the submission under review.
    """
    rivals = [s.natural_language_explanation for j, s in enumerate(submissions) if j != k]
    return submissions[k].model_copy(update={"rival_explanations": rivals})


@cli.command("prepare-review")
def prepare_review():
    """Write each proposal's reviewer prompt, with the other proposals as rival readings."""
    from openinterpretability.agents.reviewer import ProbeSet, ReviewerAgent
    from openinterpretability.core.schemas import NeuronAuditSubmission

    for unit in sorted(WORK.glob("u*")):
        folders = proposals(unit)
        if len(folders) != PROPOSALS or not all((f / "submission.json").exists() for f in folders):
            click.echo(f"{unit.name}: not every proposal is submitted, skipped", err=True)
            continue
        subs = [
            NeuronAuditSubmission.model_validate_json((f / "submission.json").read_text())
            for f in folders
        ]
        for k, folder in enumerate(folders):
            out = folder / "review.prompt.md"
            task = ReviewerAgent.probe_prompt(with_rivals(subs, k), N_PROBES)
            out.write_text(
                ReviewerAgent.render_prompt(ProbeSet, task, out.with_name("review.probes.json"))
            )
        click.echo(f"{unit.name}: {len(folders)} reviewer prompts")


def labels_for(target: int, source: int, probe: dict) -> bool | None:
    """What proposal ``target`` predicts for a probe that proposal ``source``'s reviewer wrote.

    The reviewer of ``source`` labelled the other proposals as rivals, in proposal order with
    ``source`` left out. A probe without a full set of rival labels gives None for them.

    Args:
        target: The proposal whose label is wanted.
        source: The proposal whose reviewer wrote the probe.
        probe: The measured probe, with ``expected_active`` and ``rival_expected_active``.
    """
    if target == source:
        return probe["expected_active"]
    rivals = probe.get("rival_expected_active") or []
    if len(rivals) != PROPOSALS - 1:
        return None
    return rivals[target - (target > source)]


def scores(probes: list[dict]) -> dict:
    """Each proposal's balanced accuracy on the pooled probes and on its own review's.

    Args:
        probes: The unit's measured probes, each with ``source`` (the proposal whose reviewer
            wrote it), ``active``, ``expected_active`` and ``rival_expected_active``.
    """
    from openinterpretability.core.analysis.rivals import balanced_accuracy

    out = {}
    for target in range(PROPOSALS):
        pooled = [(labels_for(target, p["source"], p), p["active"]) for p in probes]
        pooled = [(label, active) for label, active in pooled if label is not None]
        own = [(p["expected_active"], p["active"]) for p in probes if p["source"] == target]
        out[target] = {
            "pooled": balanced_accuracy(*zip(*pooled, strict=True)) if pooled else None,
            "pooled_probes": len(pooled),
            "own": balanced_accuracy(*zip(*own, strict=True)) if own else None,
        }
    return out


def pooled_probes(runner, sub, sets) -> list[dict]:
    """Measure every probe of a unit's reviews on its pole, with each probe's labels.

    The proposals share one scan, so the first submission's scale and floor serve all of
    them. A probe that can't be measured is left out.

    Args:
        runner: The loaded model of the unit.
        sub: The first submission of the unit.
        sets: The probes of each review, in proposal order.
    """
    from openinterpretability.agents.review_measurements import (
        measure_probes,
        settle_first_token_floor,
    )
    from openinterpretability.agents.reviewer import DEFAULT_POLICY

    _, unit_obj, scale = settle_first_token_floor(sub, runner, DEFAULT_POLICY)
    threshold = DEFAULT_POLICY.activation_threshold * scale
    probes = []
    for source, probe_set in enumerate(sets):
        results, _, _ = measure_probes(runner, unit_obj, probe_set, scale, threshold)
        for probe, res in zip(probe_set, results, strict=True):
            if res.measured:
                probes.append({
                    "source": source, "text": probe.text,
                    "expected_active": probe.expected_active,
                    "rival_expected_active": list(probe.rival_expected_active),
                    "active": res.activation >= threshold,
                })  # fmt: skip
    return probes


def load_unit(folders: list[Path]) -> tuple[list, list]:
    """The submission and the review probes of each proposal of a unit.

    Args:
        folders: The unit's proposal folders, in order.
    """
    from openinterpretability.agents.reviewer import ProbeSet
    from openinterpretability.core.schemas import NeuronAuditSubmission

    subs = [
        NeuronAuditSubmission.model_validate_json((f / "submission.json").read_text())
        for f in folders
    ]
    sets = [
        ProbeSet.model_validate_json((f / "review.probes.json").read_text()).probes for f in folders
    ]
    return subs, sets


@cli.command()
@click.option("--agent-model", required=True, help="The reviewers, as they reported.")
def measure(agent_model):
    """Measure each unit's pooled probes, and review each proposal (uNN/result.json).

    Args:
        agent_model: The reviewers' model.
    """
    from null_calibration import review_probes

    from openinterpretability.cli import _load_runner

    runners: dict[str, object] = {}  # one loaded model each, shared by its units
    for unit in sorted(WORK.glob("u*")):
        folders = proposals(unit)
        if (unit / "result.json").exists() or not all(
            (f / "review.probes.json").exists() for f in folders
        ):
            continue
        subs, sets = load_unit(folders)
        model = subs[0].identifier.model_name
        if model not in runners:
            runners[model] = _load_runner(model, "auto", "float32")
        probes = pooled_probes(runners[model], subs[0], sets)
        reviews = [
            review_probes(sub, runners[model], s, agent_model)
            for sub, s in zip(subs, sets, strict=True)
        ]
        result = {
            "unit": str(subs[0].identifier),
            "record": (unit / "record.txt").read_text(),
            "explanations": [s.natural_language_explanation for s in subs],
            "reviews": reviews,
            "scores": scores(probes),
            "probes": probes,
            "reviewer": agent_model,
        }
        (unit / "result.json").write_text(json.dumps(result, indent=2))
        click.echo(f"{unit.name}: {[r['outcome'] for r in reviews]}")


def pooled_sd(groups: list[list[float]]) -> tuple[float, int]:
    """The pooled within-group SD and its degrees of freedom.

    Args:
        groups: The values of each group; groups with fewer than two values are left out.
    """
    groups = [g for g in groups if len(g) > 1]
    df = sum(len(g) - 1 for g in groups)
    ss = sum((x - statistics.mean(g)) ** 2 for g in groups for x in g)
    return math.sqrt(ss / df), df


def chi2_interval(sd: float, df: int) -> list[float]:
    """A 95% interval for an SD with ``df`` degrees of freedom (Wilson–Hilferty quantiles).

    Args:
        sd: The estimated SD.
        df: Its degrees of freedom.
    """

    def quantile(z: float) -> float:
        """The chi-square quantile with ``df`` degrees of freedom at normal quantile ``z``.

        Args:
            z: The standard normal quantile.
        """
        return df * (1 - 2 / (9 * df) + z * math.sqrt(2 / (9 * df))) ** 3

    return [sd * math.sqrt(df / quantile(1.96)), sd * math.sqrt(df / quantile(-1.96))]


def units_needed(sd: float, shift: float = SHIFT) -> int:
    """Paired units for a two-sided 5% test at 80% power, as ``ab-variance.md`` counts them.

    Args:
        sd: The SD of one unit's paired difference.
        shift: The shift to detect.
    """
    return math.ceil((Z_POWER * sd / shift) ** 2)


def summary(rows: list[dict]) -> dict:
    """The proposer-side SD and what it means for a proposer-prompt A/B test.

    Args:
        rows: Each unit's result, as ``measure`` writes it.
    """
    pooled = [[s["pooled"] for s in r["scores"].values() if s["pooled"] is not None]
              for r in rows]  # fmt: skip
    own = [[s["own"] for s in r["scores"].values() if s["own"] is not None] for r in rows]
    sd_p, df_p = pooled_sd(pooled)
    sd_own, df_own = pooled_sd(own)
    shared = math.sqrt(2) * sd_p
    separate30 = math.sqrt(2 * sd_p**2 + REVIEWER_SD[30] ** 2)
    verified = [[rv["outcome"] == "VERIFIED" for rv in r["reviews"]] for r in rows]
    pairs = [(a, b) for v in verified for i, a in enumerate(v) for b in v[i + 1 :]]
    return {
        "units": len(rows),
        "proposer_sd": sd_p,
        "proposer_sd_df": df_p,
        "proposer_sd_ci95": chi2_interval(sd_p, df_p),
        "paired_sd_shared_probes": shared,
        "units_shared_probes": units_needed(shared),
        "paired_sd_separate_reviews_30": separate30,
        "units_separate_reviews_30": units_needed(separate30),
        "both_vary_sd_own_reviews": sd_own,
        "both_vary_paired_sd_own_reviews": math.sqrt(2) * sd_own,
        "both_vary_df": df_own,
        "verified_pairs_agree": sum(a == b for a, b in pairs) / len(pairs) if pairs else None,
        "verified_reviews": sum(map(sum, verified)),
        "statuses": {s: sum(rv["outcome"] == s for r in rows for rv in r["reviews"])
                     for s in STATUSES},
        "rows": [{"unit": r["unit"], "explanations": r["explanations"],
                  "outcomes": [rv["outcome"] for rv in r["reviews"]],
                  "pooled": [s["pooled"] for s in r["scores"].values()],
                  "own": [s["own"] for s in r["scores"].values()],
                  "pooled_probes": [s["pooled_probes"] for s in r["scores"].values()]}
                 for r in rows],
    }  # fmt: skip


def dump_report(result: dict) -> str:
    """The report as JSON, with the summary indented and one line for each unit's row.

    One line per row keeps the file short enough for the repository's line limit.

    Args:
        result: The summary, with its ``rows``.
    """
    head = json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2)
    rows = ",\n".join(f"    {json.dumps(row)}" for row in result["rows"])
    return f'{head[:-2]},\n  "rows": [\n{rows}\n  ]\n}}\n'


@cli.command()
@click.option("--out", default=REPORT, type=click.Path(dir_okay=False, path_type=Path))
def report(out):
    """Write the summary of every measured unit.

    Args:
        out: The JSON file to write.
    """
    rows = [json.loads(p.read_text()) for p in sorted(WORK.glob("u*/result.json"))]
    result = summary(rows)
    out.write_text(dump_report(result))
    click.echo(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    cli()
