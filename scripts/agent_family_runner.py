"""Scanning, family attempts and independent reviews for the agent-family comparison."""

from __future__ import annotations

import json
from pathlib import Path

from agent_family_common import (
    CLI,
    FAMILIES,
    OTHER,
    SCAN_TOKENS,
    SCORE_WINDOWS,
    ask_model,
    model_name,
    sh,
)


def window_tokens(model: str) -> int | None:
    """Return the configured scan window for ``model``, or None.

    Args:
        model: Hugging Face model name.

    Returns:
        The configured window length, if any.
    """
    from openinterpretability.planning.planner import configured_windows

    return configured_windows().get(model)


def unit_folder(root: Path, unit: dict) -> Path:
    """Return the scratch folder for one sampled unit.

    Args:
        root: Experiment scratch root.
        unit: A manifest unit.

    Returns:
        The unit's folder.
    """
    slug = unit["model"].replace("/", "--")
    return root / slug / f"L{unit['layer']}" / f"N{unit['neuron']}-{unit['pole']}"


def run_scan(  # long-function: one resumable scan command with its stop marker
    unit_dir: Path, unit: dict, corpus: Path, run=sh, device: str = "auto"
) -> bool:
    """Scan ``unit`` once, unless it is already scanned.

    Args:
        unit_dir: The unit's folder.
        unit: The manifest unit.
        corpus: The scan corpus.
        run: Runs a command and returns its output.
        device: Torch device passed to the scan command.

    Returns:
        True when the scan produced evidence and a proposer prompt; False when it stopped.
    """
    # Both arms share this evidence, so a finished or stopped scan ends the unit here.
    prompt = unit_dir / "ev.prompt.md"
    stop = unit_dir / "scan.stop"
    if prompt.exists():
        return True
    if stop.exists():
        return False
    unit_dir.mkdir(parents=True, exist_ok=True)
    window = window_tokens(unit["model"])
    # Pin the sample size and model window for both arms' shared scan.
    args = [
        *CLI,
        "audit",
        "--model",
        unit["model"],
        "--layer",
        str(unit["layer"]),
        "--neuron",
        str(unit["neuron"]),
        "--pole",
        unit["pole"],
        "--corpus",
        str(corpus),
        "--max-tokens",
        str(SCAN_TOKENS),
        "--evidence-out",
        str(unit_dir / "ev.json"),
        "--wiki-dir",
        "",
        "--device",
        device,
    ]
    if window:
        args += ["--window-tokens", str(window)]
    run(args)
    # A stop record has no prompt; keep it so a rerun does not scan the unit again.
    if not prompt.exists():
        stop.write_text("the scan stopped as dead or default-on\n")
        return False
    return True


def review_submission(  # long-function: one ordered prompt, probe, check, score and record pipeline
    folder: Path,
    audit_file: Path,
    provider: str,
    corpus: Path,
    run=sh,
    ask=ask_model,
    device: str = "auto",
) -> None:
    """Review ``audit_file`` with ``provider``, skipping finished steps.

    Args:
        folder: Folder for prompts, probes, scores and the record.
        audit_file: Submission or record under review.
        provider: Provider profile whose reviewer answers.
        corpus: Corpus for held-out explanation scoring.
        run: Runs a command and returns its output.
        ask: Answers an ``ask`` command and returns the model name.
        device: Torch device passed to the score and review commands.
    """
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / "record.json"
    if record.exists():
        return
    # Every step resumes from its own file, so an interrupted review continues cheaply.
    prompt = folder / "review.prompt.md"
    probes = folder / "review.probes.json"
    models_path = folder / "models.json"
    known = json.loads(models_path.read_text()) if models_path.exists() else {}
    if not prompt.exists():
        run([*CLI, "review", "--audit-file", str(audit_file), "--emit-prompt", str(prompt)])
    # The blind reviewing model answers only the prompt file and its recorded usage.
    if not probes.exists():
        known["reviewer"] = ask(
            [*CLI, "ask", "--provider", provider, "--agent", "neuron-reviewer", str(prompt)],
            run,
        )
        models_path.write_text(json.dumps(known) + "\n")
    reviewer = known.get("reviewer") or model_name(provider)
    # The token check may rewrite the test prompts; run it once per review.
    if not (folder / "check.done").exists():
        run([*CLI, "review", "--audit-file", str(audit_file), "--check-probes", str(probes)])
        check = folder / "review.check.prompt.md"
        if check.exists():
            ask(
                [*CLI, "ask", "--provider", provider, "--agent", "neuron-reviewer", str(check)],
                run,
            )
        (folder / "check.done").write_text("token check finished\n")
    # Score with few candidate windows; scores are reported and do not change the verdict.
    scores = folder / "score.scores.json"
    if not scores.exists():
        run(
            [
                *CLI,
                "score",
                "--audit-file",
                str(audit_file),
                "--corpus",
                str(corpus),
                "--judge-model",
                "typesafe/jev-latest",
                "--out",
                str(scores),
                "--max-windows",
                str(SCORE_WINDOWS),
                "--device",
                device,
            ]
        )
    run(
        [
            *CLI,
            "review",
            "--audit-file",
            str(audit_file),
            "--probes",
            str(probes),
            "--agent-model",
            reviewer,
            "--explanation-scores",
            str(scores),
            "--wiki-dir",
            "",
            "--out",
            str(record),
            "--device",
            device,
        ]
    )


def run_arm(  # long-function: one resumable family attempt from evidence to record
    unit_dir: Path,
    arm: str,
    corpus: Path,
    run=sh,
    ask=ask_model,
    device: str = "auto",
) -> None:
    """Run one family's attempt on a unit, skipping finished steps.

    Args:
        unit_dir: The unit's folder with shared evidence.
        arm: Provider family name.
        corpus: Corpus for scoring.
        run: Runs a command and returns its output.
        ask: Answers an ``ask`` command and returns the model name.
        device: Torch device passed to review commands.
    """
    folder = unit_dir / arm
    if (folder / "record.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    # Copy the shared evidence and point the prompt at this arm's draft.
    evidence, source_prompt = folder / "ev.json", unit_dir / "ev.prompt.md"
    prompt, draft = folder / "ev.prompt.md", folder / "ev.hypothesis.json"
    submission = folder / "submission.json"
    if not evidence.exists():
        evidence.write_text((unit_dir / "ev.json").read_text())
    if not prompt.exists():
        text = source_prompt.read_text().replace(str(unit_dir / "ev.hypothesis.json"), str(draft))
        prompt.write_text(text)
    models_path = folder / "models.json"
    known = json.loads(models_path.read_text()) if models_path.exists() else {}
    # The writing model answers by direct API call, once per arm.
    if not draft.exists():
        known["proposer"] = ask(
            [*CLI, "ask", "--provider", arm, "--agent", "neuron-proposer", str(prompt)],
            run,
        )
        models_path.write_text(json.dumps(known) + "\n")
    proposer = known.get("proposer") or model_name(arm)
    # Submit the draft before any review so the record carries the proposal's costs.
    if not submission.exists():
        run(
            [
                *CLI,
                "audit",
                "--evidence",
                str(evidence),
                "--hypothesis",
                str(draft),
                "--agent-model",
                proposer,
                "--wiki-dir",
                "",
                "--out",
                str(submission),
            ]
        )
    review_submission(folder, submission, arm, corpus, run, ask, device)


def run_unit(
    root: Path,
    unit: dict,
    corpus: Path,
    run=sh,
    ask=ask_model,
    device: str = "auto",
) -> None:
    """Scan one unit, run both primary attempts and independent reviews of VERIFIED records.

    Args:
        root: Experiment scratch root.
        unit: A manifest unit.
        corpus: The scan corpus.
        run: Runs a command and returns its output.
        ask: Answers an ``ask`` command and returns the model name.
        device: Torch device passed to model commands.
    """
    unit_dir = unit_folder(root, unit)
    # One shared scan per unit; a stop leaves nothing for either arm to do.
    if not run_scan(unit_dir, unit, corpus, run, device):
        return
    # Run the arms sequentially inside this process to keep model loads single-threaded.
    for arm in FAMILIES:
        run_arm(unit_dir, arm, corpus, run, ask, device)
    # A primary pass gets one blind review from the other family.
    for arm in FAMILIES:
        record_path = unit_dir / arm / "record.json"
        if not record_path.exists():
            continue
        record = json.loads(record_path.read_text())
        if record["verdict"]["status"] != "VERIFIED":
            continue
        other = OTHER[arm]
        review_submission(
            unit_dir / arm / f"independent-{other}",
            record_path,
            other,
            corpus,
            run,
            ask,
            device,
        )


def unit_finished(unit_dir: Path) -> bool:
    """Return whether a unit is a stop or has all primary and required independent records.

    Args:
        unit_dir: The unit's folder.

    Returns:
        True when nothing is left to run for the unit.
    """
    if (unit_dir / "scan.stop").exists():
        return True
    if not all((unit_dir / arm / "record.json").exists() for arm in FAMILIES):
        return False
    for arm in FAMILIES:
        record_path = unit_dir / arm / "record.json"
        record = json.loads(record_path.read_text())
        if record["verdict"]["status"] != "VERIFIED":
            continue
        other = OTHER[arm]
        if not (unit_dir / arm / f"independent-{other}" / "record.json").exists():
            return False
    return True
