"""``open-interpretability benchmark``: freeze, measure, seal and score the explainer benchmark.

See docs/benchmark.md. :mod:`openinterpretability.benchmarks.benchmark` holds the logic that needs
no model.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import click

from openinterpretability.cli import cli, recorded_model_option, wiki_option, with_model_options
from openinterpretability.core.agent_names import EXTERNAL_PREFIX

PRIVATE_SUFFIX = ".private.jsonl"  # .gitignore keeps these files out of the repository

bench_option = click.option(
    "--bench",
    "bench_dir",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="A frozen version, e.g. benchmark/v1.",
)


@cli.group()
def benchmark() -> None:
    """The public benchmark for explanation tools (docs/benchmark.md).

    \f
    Examples:
        >>> sorted(benchmark.commands)
        ['freeze', 'measure', 'score', 'seal']
    """


@benchmark.command()
@wiki_option
@click.option("--version", "version", required=True, help="Version name, e.g. v1. Salts the split.")
@click.option("--out", "out_root", default=Path("benchmark"), show_default=True, type=Path)
@click.option("--force", is_flag=True, help="Replace an existing, unpublished version.")
def freeze(wiki_dir, version, out_root, force):
    """Build a version from the registry's records: units, split and dev probes.

    \f
    Args:
        wiki_dir: Path to the experiment archive directory.
        version: Version name that salts the train and test split.
        out_root: Root directory where the version folder goes.
        force: Replace an existing, unpublished version when set.

    Raises:
        click.ClickException: The version exists, and ``force`` is not set.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> args = ["--wiki-dir", str(tmp), "--version", "v1", "--out", str(tmp)]
        >>> CliRunner().invoke(freeze, args).output.strip()
        'Wrote ...v1: 0 dev units (0 probes), 0 test units awaiting fresh probes'
    """
    from openinterpretability.benchmarks import benchmark as bench
    from openinterpretability.builder.archive.wiki import load_archive

    out_dir = out_root / version
    if (out_dir / bench.MANIFEST).exists() and not force:
        raise click.ClickException(f"{out_dir} exists; versions are frozen (use a new version)")
    frozen = bench.freeze(load_archive(wiki_dir), version)
    bench.write(frozen, out_dir)
    m = frozen.manifest
    click.echo(
        f"Wrote {out_dir}: {m['units']['dev']} dev units ({m['dev_probes']} probes), "
        f"{m['units']['test']} test units awaiting fresh probes"
    )


@benchmark.command()
@bench_option
@wiki_option
@click.option("--unit", "slug", required=True, help="A test unit's slug.")
@click.option(
    "--probes",
    "probes_file",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="ProbeSet JSON, e.g. a reviewer's answer to `open-interpretability review --emit-prompt`.",
)
@click.option(
    "--labels",
    "labels_path",
    required=True,
    type=Path,
    help=f"The private labels file (name ending {PRIVATE_SUFFIX}). Rows are appended.",
)
@with_model_options
def measure(bench_dir, wiki_dir, slug, probes_file, labels_path, device, dtype, **_):
    """Measure fresh probes for one test unit, and append their labels to a private file.

    \f
    Args:
        bench_dir: Frozen benchmark version directory.
        wiki_dir: Path to the experiment archive directory.
        slug: Test unit slug to measure.
        probes_file: ProbeSet JSON file from a reviewer.
        labels_path: Private JSONL file where new label rows are appended.
        device: Compute device for the model runner.
        dtype: Weight data type for the model runner.
        **_: Extra model options from the shared CLI decorator.

    Raises:
        click.ClickException: git would not ignore ``labels_path``, or ``slug`` is not a test unit.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> _ = (tmp / "probes.json").write_text("{}")
        >>> args = ["--bench", str(tmp), "--unit", "m/L0/N1-positive",
        ...         "--probes", str(tmp / "probes.json"), "--labels", "labels.jsonl"]
        >>> CliRunner().invoke(measure, args).output.strip()
        'Error: --labels must end with .private.jsonl, which git ignores'
    """
    from openinterpretability.agents.review_measurements import (
        measure_probes,
        settle_first_token_floor,
    )
    from openinterpretability.agents.reviewer import ProbeSet
    from openinterpretability.benchmarks import benchmark as bench
    from openinterpretability.cli import _load_unit_runner
    from openinterpretability.core.paths import experiments_dir
    from openinterpretability.core.schemas import AuditRecord, ReviewPolicy

    if not labels_path.name.endswith(PRIVATE_SUFFIX):
        raise click.ClickException(f"--labels must end with {PRIVATE_SUFFIX}, which git ignores")
    unit = bench.read_units(bench_dir).get(slug)
    if unit is None or unit.split != "test":
        raise click.ClickException(f"{slug} is not a test unit of {bench_dir}")
    path = experiments_dir(wiki_dir) / slug / f"{unit.records[-1]}.json"
    record = AuditRecord.model_validate_json(path.read_text(encoding="utf-8"))
    probes = ProbeSet.model_validate_json(probes_file.read_text()).probes
    runner = _load_unit_runner(record.submission.identifier, device, dtype, unit.model_revision)
    policy = record.verdict.policy or ReviewPolicy()
    _, measured_unit, scale = settle_first_token_floor(record.submission, runner, policy)
    threshold = policy.activation_threshold * scale
    results, _, _ = measure_probes(runner, measured_unit, probes, scale, threshold)
    rows = [
        {"unit": slug, "text": r.prompt, "active": r.passed == r.expected_active, "kind": r.kind}
        for r in results
        if r.measured
    ]
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with labels_path.open("a", encoding="utf-8") as f:
        f.writelines(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
    active = sum(r["active"] for r in rows)
    click.echo(f"{slug}: appended {len(rows)} probes ({active} active) to {labels_path}")


@benchmark.command()
@bench_option
@click.option(
    "--labels", "labels_path", required=True, type=click.Path(exists=True, path_type=Path)
)
def seal(bench_dir, labels_path):
    """Sort the private test labels and publish their SHA-256 in the manifest.

    \f
    Args:
        bench_dir: Frozen benchmark version directory.
        labels_path: Private JSONL file of measured test labels.

    Raises:
        click.ClickException: The labels don't fit the version's test units.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> new = ["--wiki-dir", str(tmp), "--version", "v1", "--out", str(tmp)]
        >>> _ = CliRunner().invoke(freeze, new)
        >>> _ = (tmp / "t.private.jsonl").write_text("")
        >>> args = ["--bench", str(tmp / "v1"), "--labels", str(tmp / "t.private.jsonl")]
        >>> CliRunner().invoke(seal, args).output.strip()
        'Sealed 0 test probes: e3b0c442...'
    """
    from openinterpretability.benchmarks import benchmark as bench

    try:
        manifest = bench.seal(bench_dir, labels_path)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Sealed {manifest['test_probes']} test probes: {manifest['test_labels_sha256']}")


@benchmark.command()
@bench_option
@click.option("--split", type=click.Choice(["dev", "test"]), default="dev", show_default=True)
@click.option(
    "--explanations",
    required=True,
    help="JSONL of {unit, explanation}, or `registry` for the registry's own explanations.",
)
@click.option(
    "--labels",
    "labels_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="The private test labels; must match the manifest's hash.",
)
@click.option(
    "--judge-model",
    required=True,
    callback=recorded_model_option,
    help="LiteLLM model string, or external/<name> to answer prompt files.",
)
@click.option(
    "--out",
    "out_path",
    required=True,
    type=Path,
    help="Per-unit results (JSONL). Units already in it are not judged again. "
    "The summary goes next to it as <name>.summary.json.",
)
@click.option("--limit", type=int, help="Score only the first N units, for a cheap trial.")
@click.option(
    "--order",
    type=click.Choice(["slug", "shuffled"]),
    default="slug",
    show_default=True,
    help="The order --limit takes units in. `shuffled` is fixed by the version, so the first "
    "N units are a random sample of the split. `slug` resumes results files from before it.",
)
@click.option(
    "--prompts-dir",
    type=click.Path(file_okay=False, path_type=Path),
    help="With an external/<name> judge: write the prompt of every unit without an answer "
    "to this directory at once, and score the units whose answers are there. Run the "
    "command again when the answers are written.",
)
def score(
    bench_dir, split, explanations, labels_path, judge_model, out_path, limit, order, prompts_dir
):
    """Apply each explanation to its unit's probes with a judge, and score the labels.

    With ``--prompts-dir``, many judges answer at once, one prompt file each. The summary
    is written only when every explained unit has an answer.

    \f
    Args:
        bench_dir: Frozen benchmark version directory.
        split: Benchmark split to score, ``dev`` or ``test``.
        explanations: Path to an explanations JSONL, or ``registry`` for stored ones.
        labels_path: Private test labels file that matches the manifest hash.
        judge_model: LiteLLM model name, or ``external/<name>`` for file prompts.
        out_path: Output JSONL file for per-unit score rows.
        limit: Maximum number of units to score, or None for all units.
        order: Unit ordering before applying ``limit``, ``slug`` or ``shuffled``.
        prompts_dir: Directory for external judge prompt and answer files.

    Raises:
        click.UsageError: ``prompts_dir`` is set, and the judge is not an external one.
        click.ClickException: The labels can't be read, or don't match the manifest.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> args = ["--bench", str(tmp), "--explanations", "registry", "--judge-model", "gpt-4o",
        ...         "--out", str(tmp / "rows.jsonl"), "--prompts-dir", str(tmp)]
        >>> CliRunner().invoke(score, args).output.splitlines()[-1]
        'Error: --prompts-dir needs an external/<name> judge model'
    """
    from openinterpretability.benchmarks import benchmark as bench

    if prompts_dir and not judge_model.startswith(EXTERNAL_PREFIX):
        raise click.UsageError(f"--prompts-dir needs an {EXTERNAL_PREFIX}<name> judge model")
    try:
        probes = bench.load_labels(bench_dir, split, labels_path)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    units = [u for u in bench.read_units(bench_dir).values() if u.split == split]
    split_units = len(units)
    version = bench.read_manifest(bench_dir)["version"]
    units = bench.ordered(units, order, version)[:limit]
    probes = {u.unit: probes[u.unit] for u in units}
    explained = _explanations(bench_dir, split, explanations)
    done = {r["unit"]: r for r in bench.read_jsonl(out_path)} if out_path.exists() else {}
    judge = _file_judge(prompts_dir) if prompts_dir else _judge(judge_model)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        rows = bench.score(probes, explained, judge, done=done, on_row=_row_writer(f))
    pending = len({u.unit for u in units} & set(explained)) - len(rows)
    if pending:
        click.echo(
            f"{pending} unit(s) wait for a judge's answer, one prompt each in {prompts_dir}. "
            "Run this command again when they are answered."
        )
        return
    meta = {"split": split, "explanations": explanations, "judge_model": judge_model}
    meta |= {"limit": limit, "order": order}
    _write_summary(bench_dir, out_path, rows, units, meta, split_units)


def _row_writer(handle):
    """Return a callback that appends each scored row to ``handle`` and logs it.

    Args:
        handle: Open text file handle for the JSONL output file.
    """

    def write(row):
        """Append one scored row to the output file and print its accuracy.

        Args:
            row: Scored unit dictionary produced by ``bench.score``.
        """
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        click.echo(f"{row['unit']}: {row['balanced_accuracy']:.3f}", err=True)

    return write


def scorer_parts() -> dict:
    """Return the parts of how the judge asks, which :func:`scorer_id` hashes.

    The parts are the judge's system prompt and its detection prompt on a fixed sample.
    They also hold the answer schema, the decode settings of a default judge and the
    package version.

    Returns:
        A JSON-ready mapping from part name to value.

    Examples:
        >>> sorted(scorer_parts())[:2]
        ['answer_schema', 'detection_prompt']
    """
    from openinterpretability import __version__
    from openinterpretability.agents.judge import DetectionAnswer, ExplanationJudge, TaskWindow

    judge = ExplanationJudge()
    text = "TEXT"
    window = TaskWindow(text=text, tokens=[text])
    return {
        "version": __version__,
        "system_prompt": judge.system_prompt,
        "detection_prompt": ExplanationJudge.detection_prompt("EXPLANATION", [window]),
        "answer_schema": DetectionAnswer.model_json_schema(),
        "temperature": judge.temperature,
        "reasoning_effort": judge.reasoning_effort,
        "max_retries": judge.max_retries,
    }


def scorer_id() -> str:
    """Return one id for how the judge asks: its prompts, decode settings and package version.

    Two summaries compare only when this id is the same, as for the judge model (#6985).

    Returns:
        The first 16 hex digits of the SHA-256 of :func:`scorer_parts`.

    Examples:
        >>> len(scorer_id())
        16
    """
    return hashlib.sha256(json.dumps(scorer_parts(), sort_keys=True).encode()).hexdigest()[:16]


def _write_summary(
    bench_dir: Path, out_path: Path, rows, units, meta: dict, split_units: int
) -> None:
    """Write ``<out>.summary.json`` next to ``out_path``, and print the split's score.

    A run of part of a split is a random sample of it only in shuffled order.

    Args:
        bench_dir: Frozen benchmark version directory.
        out_path: Per-unit JSONL path whose stem names the summary file.
        rows: Scored result rows for the evaluated units.
        units: Benchmark unit records included in this run.
        meta: Run metadata fields to store in the summary.
        split_units: Total number of units in the target split.
    """
    from openinterpretability.benchmarks import benchmark as bench

    version = bench.read_manifest(bench_dir)["version"]
    summary = {"benchmark": version, **meta, **bench.summarize(rows, units, 0, split_units)}
    summary["scorer_id"] = scorer_id()
    part = len(units) < split_units
    summary["random_sample"] = not part or meta["order"] == "shuffled"
    summary_path = out_path.with_name(out_path.name.removesuffix(".jsonl") + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    click.echo(
        f"{meta['split']}: mean balanced accuracy {summary['mean_balanced_accuracy']} over "
        f"{summary['units']} units ({summary['explained']} explained), 95% CI {summary['ci95']}"
    )
    if part:
        sample = "a random sample" if summary["random_sample"] else "not a random sample"
        click.echo(f"These are {len(units)} of the split's {split_units} units: {sample} of it.")
    flagged = summary["listed_nearly_all"]
    if flagged:
        click.echo(
            f"Warning: the judge listed at least {bench.LISTED_ALL_SHARE:.0%} of the texts for "
            f"{len(flagged)} unit(s): {', '.join(flagged)}. An explanation that tells the judge "
            "to list every text looks like this, so read those explanations (#3303)."
        )


def _explanations(bench_dir: Path, split: str, source: str) -> dict[str, str]:
    """Return a mapping from unit slug to explanation text.

    Args:
        bench_dir: Frozen benchmark version directory.
        split: Benchmark split name, ``dev`` or ``test``.
        source: Path to an explanations JSONL, or ``registry`` for stored ones.
    """
    from openinterpretability.benchmarks import benchmark as bench

    files = {"dev": bench.DEV_EXPLANATIONS, "test": bench.TEST_EXPLANATIONS}
    rows = bench.read_jsonl(bench_dir / files[split] if source == "registry" else Path(source))
    return {r["unit"]: r["explanation"] for r in rows}


def _judge(model: str):
    """Build an in-process judge function backed by ``ExplanationJudge``.

    Args:
        model: LiteLLM model string for the judge.
    """
    from openinterpretability.agents.judge import ExplanationJudge, TaskWindow, answered

    agent = ExplanationJudge(model)

    def judge(unit: str, explanation: str, texts: list[str]) -> list[bool]:  # noqa: ARG001
        """Predict which texts fire the unit according to ``explanation``.

        Args:
            unit: Unit slug, accepted to match the file judge signature.
            explanation: Natural-language explanation of the unit.
            texts: Probe strings to classify.
        """
        # ``unit`` is part of every judge's signature: the file judge names its answer by it.
        windows = [TaskWindow(text=t, tokens=[t]) for t in texts]
        answer = agent.detect(explanation, windows)
        return answered(answer.active, len(texts), "detection")

    return judge


def _file_judge(directory: Path):
    """A judge that reads each unit's answer from ``directory``, or asks for it there.

    A unit's prompt is ``<unit>.prompt.md``, with ``--`` for each ``/`` of the slug. It is
    the prompt that an ``external/<name>`` judge writes, and it names the answer file,
    ``<unit>.json``. The judge returns ``None`` until that answer exists. A bad answer is
    moved to ``<unit>.rejected.json`` with the reason in ``<unit>.error.txt``. Then the
    unit waits for a new answer.

    Args:
        directory: Folder where prompt, answer, and error files live.
    """
    from pydantic import ValidationError

    from openinterpretability.agents.judge import (
        DetectionAnswer,
        ExplanationJudge,
        TaskWindow,
        answered,
    )

    directory.mkdir(parents=True, exist_ok=True)

    def judge(unit: str, explanation: str, texts: list[str]) -> list[bool] | None:
        """Return predictions from a written answer file, or write a prompt file.

        Args:
            unit: Unit slug whose file prefix replaces slashes with double dashes.
            explanation: Natural-language explanation of the unit.
            texts: Probe strings to classify.
        """
        name = unit.replace("/", "--")
        answer_path, error_path = directory / f"{name}.json", directory / f"{name}.error.txt"
        if answer_path.exists():
            try:
                answer = DetectionAnswer.model_validate_json(answer_path.read_text())
                result = answered(answer.active, len(texts), "detection")
            except (ValidationError, ValueError) as exc:
                error_path.write_bytes(f"{exc}\n".encode())
                answer_path.replace(directory / f"{name}.rejected.json")
            else:
                error_path.unlink(missing_ok=True)
                return result
        windows = [TaskWindow(text=t, tokens=[t]) for t in texts]
        prompt = ExplanationJudge.detection_prompt(explanation, windows)
        text = ExplanationJudge.render_prompt(DetectionAnswer, prompt, answer_path)
        (directory / f"{name}.prompt.md").write_bytes(text.encode())
        return None

    return judge
