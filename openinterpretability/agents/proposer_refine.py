"""Live measurement and refinement rounds for direct API proposers (#8208, #7005).

Matched A/B tests on 40 ``EleutherAI/pythia-70m`` units showed a clear gap. A blind single API
call fails the counterfactual reproduction gate (median 0.40 on DeepSeek Flash, 0.67 on Opus).
Measuring Call 1's counterfactuals and ablation KL on the loaded model fixes that. One
cached-prefix refinement call then raises reproduction to 0.86–1.00 at 31× fewer prompt tokens.

One round left specificity at 0/15 in #8394: the proposer never measured its revised boundary
probes. So :func:`refine_draft` measures again after each refinement, for up to
:data:`REFINE_ROUNDS` rounds, and stops when a round measures no failure.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import torch

from openinterpretability.agents.proposer import HypothesisDraft, ProposerAgent, draft_claims
from openinterpretability.agents.review_measurements import _delta_agrees
from openinterpretability.core.schemas import (
    ActivatingExample,
    ComponentIdentifier,
    DictionaryProfile,
    HeadProfile,
    ReviewPolicy,
)
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.lookahead import ablation_profile
from openinterpretability.harness.units import peak_strength, unit_of

# The maximum number of measure-and-refine calls for one draft (#7005).
REFINE_ROUNDS = 3

# Diverse ordinary prose (mix of punctuated and unpunctuated) to catch broad triggers (#7005).
BASELINE_PROBES = (
    "The train arrived at the central station ten minutes early",
    "In 1998, the committee met in Geneva to review the report.",
    "Water boils at one hundred degrees Celsius at sea level",
    "She walked to the corner shop and bought a loaf of bread.",
    "The quick brown fox jumps over the lazy dog near the river",
    "After the rain stopped, children ran outside into the yard.",
)

REFINE_INSTRUCTIONS = (
    "\nRefine your hypothesis and counterfactuals from these live measurements:\n"
    "- If a counterfactual still fired (>= 0.25) when you expected it to drop, revise the "
    "explanation or sharpen the trigger so hard negatives stay inactive.\n"
    "- If a base prompt failed to fire (< 0.25), tighten the explanation to match what fires.\n"
    "- If ordinary prose or your boundary probes fired (>= 0.25), widen your explanation to "
    "cover those peak tokens instead of falsely excluding them.\n"
    "- If a trigger fired in a form or a place that your claim leaves out, widen the claim to "
    "it: state the trigger as a word in every form that fires, and list each such form in "
    "`activating_tokens`. Keep a condition on place (position, syntax, a preceding word) only "
    "if you measured the trigger outside that place and it stayed quiet.\n"
    "- Set `mechanism` to match the measured ablation mechanism unless you change the base "
    "prompts so ablation matches.\n"
    "- Keep the exact measured `base_prompt` and `counterfactual_prompt` texts above (drop "
    "only unmeasured or broken pairs, keeping 3-10) and set `expected_delta` to match each "
    "pair's measured `observed_delta`, keeping at least one control pair near 0; avoid "
    "inventing unmeasured counterfactual prompts."
)


def peak_reading(runner: NeuronHookRunner, unit, text: str) -> tuple[float, str, int] | None:
    """Measure the peak strength of ``text``, its peak token and the token's position.

    The peak is over the measured tokens. For a unit with a first-token floor, the first
    token is not measured (``unit.skip_first``).

    Args:
        runner: Loaded model hook runner with a tokenizer.
        unit: Resolved unit handle.
        text: Text to measure.

    Returns:
        ``(strength, token, position)``, or ``None`` when ``text`` has no measured token.
    """
    encoded = runner.encode(text)
    values = unit.strengths(runner, encoded)[0]
    start = int(unit.skip_first)
    measured = values[start:]
    if not measured.numel():
        return None
    offset = int(measured.argmax())
    pos = start + offset
    tok = runner.tokenizer.decode([int(encoded["input_ids"][0, pos])])
    return float(measured[offset]), tok, pos


def _peak_detail(runner: NeuronHookRunner, unit, text: str) -> tuple[float | None, str]:
    """Measure ``text``'s peak strength and, when tokenizable, its peak token note.

    Args:
        runner: Loaded model hook runner (or lightweight test double).
        unit: Resolved unit handle.
        text: Prompt text to measure.

    Returns:
        ``(peak_activation, token_note)`` where ``token_note`` names the peak token and
        position, or ``""`` when unmeasured or no tokenizer is attached.
    """
    if not isinstance(runner, NeuronHookRunner) or runner.tokenizer is None:
        return peak_strength(runner, unit, text), ""
    reading = peak_reading(runner, unit, text)
    if reading is None:
        return None, ""
    strength, tok, pos = reading
    return strength, f" (peak {tok!r}@{pos})"


def _peaks(runner: NeuronHookRunner, unit, prompts: Sequence[str]) -> list | None:
    """Score ``prompts`` in one batch: each one's peak strength, peak token and position.

    Args:
        runner: Loaded model hook runner (or lightweight test double).
        unit: Resolved unit handle.
        prompts: Non-blank texts.

    Returns:
        One ``(strength, token, position)`` per prompt, or ``None`` for a prompt with no
        measured token; ``None`` for the whole list when the runner can't measure.
    """
    if not prompts or not isinstance(runner, NeuronHookRunner) or runner.tokenizer is None:
        return None
    encoded = runner.encode(list(prompts))
    strengths = unit.strengths(runner, encoded).float()
    ids = encoded["input_ids"]
    mask = encoded.get("attention_mask", torch.ones_like(ids)).bool()
    start = int(unit.skip_first)
    out: list = []
    for row in range(len(prompts)):
        keep = mask[row]
        row_vals, row_ids = strengths[row][keep], ids[row][keep]
        measured = row_vals[start:]
        if not measured.numel():
            out.append(None)
            continue
        pos = start + int(measured.argmax())
        out.append((float(row_vals[pos]), runner.tokenizer.decode([int(row_ids[pos])]), pos))
    return out


def _probe_lines(
    runner: NeuronHookRunner,
    unit,
    prompts: Sequence[str],
    scale: float,
    thresh: float,
    heading: str,
) -> list[str]:
    """Score ``prompts`` in one batch and list any that cross ``thresh * scale``.

    Args:
        runner: Loaded model hook runner (or lightweight test double).
        unit: Resolved unit handle.
        prompts: Texts predicted to stay inactive.
        scale: Positive unit activation scale from the scan.
        thresh: Active threshold fraction of ``scale``.
        heading: Section title prefix before the active count.

    Returns:
        Summary lines for the refinement prompt, or empty list when unmeasurable.
    """
    clean = [p for p in prompts if p.strip()]
    peaks = _peaks(runner, unit, clean)
    if peaks is None:
        return []
    # _peaks gives one entry for each text, so strict changes nothing.
    rows = zip(clean, peaks, strict=True)  # pragma: no mutate
    fired = [
        f"  - {peak[0] / scale:.3f} (peak {peak[1]!r}@{peak[2]}) {text!r}"
        for text, peak in rows
        if peak is not None and peak[0] / scale >= thresh
    ]
    header = f"{heading} ({len(fired)}/{len(clean)} active >= {thresh:.2f} * max):"
    return [header, *fired]


TRIGGER_TOKENS = 8  # the activating tokens whose forms are measured, in the draft's order (#10861)
# A mid-sentence subject (the form after a space) and a sentence start (no space). Neither
# puts the form after a verb, the place that claims about position name most often.
TRIGGER_CARRIERS = ("Yesterday {} went home early.", "{} was on the note.")


def trigger_probes(tokens: Sequence[str]) -> list[tuple[str, str]]:
    """Each activating token's forms in each carrier, as ``(form, text)`` pairs (#10861).

    A form is the token's word as given, in lower case, capitalised and in upper case.
    Reviewers write hard negatives with a claimed trigger in a form or a place that the
    claim leaves out, and the unit often fires on them.

    Args:
        tokens: The draft's activating tokens.

    Returns:
        The pairs, with each form once.

    >>> trigger_probes([" Repeat"])[:3]
    [('Repeat', 'Yesterday Repeat went home early.'), ('Repeat', 'Repeat was on the note.'), \
('repeat', 'Yesterday repeat went home early.')]
    >>> len(trigger_probes([" go", "", " go"]))
    6
    """
    words = list(dict.fromkeys(w for t in tokens if (w := t.strip())))[:TRIGGER_TOKENS]
    forms = dict.fromkeys(f for w in words for f in (w, w.lower(), w.capitalize(), w.upper()))
    return [(f, carrier.format(f)) for f in forms for carrier in TRIGGER_CARRIERS]


def _trigger_lines(runner, unit, tokens: Sequence[str], scale: float, thresh: float):
    """Measure :func:`trigger_probes`; count each active form that ``tokens`` doesn't list.

    Args:
        runner: Loaded model hook runner (or lightweight test double).
        unit: Resolved unit handle.
        tokens: The draft's activating tokens.
        scale: Positive unit activation scale from the scan.
        thresh: Active threshold fraction of ``scale``.

    Returns:
        ``(lines, missing)``: the summary lines, and the active forms that aren't listed.
    """
    pairs = trigger_probes(tokens)
    peaks = _peaks(runner, unit, [text for _, text in pairs])
    if peaks is None:
        return [], 0
    listed, fired, missing = set(tokens), [], 0
    # _peaks gives one entry for each text, so strict changes nothing.
    rows = zip(pairs, peaks, strict=True)  # pragma: no mutate
    for (form, text), peak in rows:
        if peak is None or peak[0] / scale < thresh:
            continue
        new = peak[1] not in listed and peak[1].strip().lower() == form.lower()
        missing += new
        note = " NOT IN activating_tokens" if new else ""
        fired.append(f"  - {peak[0] / scale:.3f} (peak {peak[1]!r}){note} {text!r}")
    header = (f"Your triggers in other forms and places ({len(fired)}/{len(pairs)} active >= "
              f"{thresh:.2f} * max; {missing} active forms not listed):")  # fmt: skip
    return [header, *fired], missing


def _baseline_lines(runner: NeuronHookRunner, unit, scale: float, thresh: float) -> list[str]:
    """Measure :data:`BASELINE_PROBES` in one batch to surface broad background triggers.

    Args:
        runner: Loaded model hook runner (or lightweight test double).
        unit: Resolved unit handle.
        scale: Positive unit activation scale from the scan.
        thresh: Active threshold fraction of ``scale``.

    Returns:
        Summary lines for the refinement prompt, or empty list for non-runner test doubles.
    """
    return _probe_lines(
        runner, unit, BASELINE_PROBES, scale, thresh, "Ordinary-prose specificity check"
    )


def _pair_line(
    index: int, base_prompt: str, cf_prompt: str, expected: float,
    base_act: float | None, cf_act: float | None, scale: float, policy: ReviewPolicy,
    base_note: str, cf_note: str,
) -> tuple[str, bool]:  # fmt: skip
    """Format one counterfactual pair's live measurement for the refinement prompt.

    Args:
        index: One-based pair index in the feedback list.
        base_prompt: Base prompt text.
        cf_prompt: Counterfactual prompt text.
        expected: Predicted normalised activation delta.
        base_act: Measured base peak activation, or ``None`` if unmeasured.
        cf_act: Measured counterfactual peak activation, or ``None`` if unmeasured.
        scale: Positive unit activation scale from the scan.
        policy: Review policy supplying delta agreement tolerances.
        base_note: Optional peak-token annotation for ``base_prompt``.
        cf_note: Optional peak-token annotation for ``cf_prompt``.

    Returns:
        ``(line, passed)``: the formatted summary line, and ``True`` only when the pair was
        measured and its observed delta agrees with ``expected``.
    """
    b_text = "unmeasured" if base_act is None else f"{base_act / scale:.3f}{base_note}"
    c_text = "unmeasured" if cf_act is None else f"{cf_act / scale:.3f}{cf_note}"
    if base_act is not None and cf_act is not None:
        observed = (base_act - cf_act) / scale
        passed = _delta_agrees(expected, observed, policy)
        status = "PASS" if passed else "FAIL"
        delta = f"observed_delta={observed:+.3f} (expected {expected:+.3f}, {status})"
    else:
        passed, delta = False, "unmeasured"
    line = f"  {index}. base={b_text} {base_prompt!r} -> cf={c_text} {cf_prompt!r} | {delta}"
    return line, passed


def _ablation_line(
    runner: NeuronHookRunner, unit, draft: HypothesisDraft
) -> tuple[str, bool] | None:
    """Measure ablation KL on ``draft``'s base prompts and format one summary line.

    Args:
        runner: Loaded model hook runner.
        unit: Resolved unit handle supporting ablation.
        draft: Hypothesis draft supplying base prompts and claimed mechanism.

    Returns:
        ``(line, matches)``: the formatted ablation summary line, and ``True`` when the
        measured mechanism is the claimed one. ``None`` when no edited pairs exist.
    """
    pairs, _ = draft_claims(draft)
    if not pairs:
        return None
    measured = ablation_profile(runner, [p.base_prompt for p in pairs], unit.ablation(runner))
    mech = "lookahead" if measured.is_lookahead else "retrospective"
    line = (
        f"Ablation on your base prompts: KL={measured.kl_divergence:.4g}, "
        f"measured mechanism={mech} (you claimed {draft.mechanism})."
    )
    return line, mech == draft.mechanism


def _specificity_lines(runner, unit, draft: HypothesisDraft, scale: float, thresh: float):
    """Measure ordinary prose, the draft's boundary probes and its triggers' forms.

    Args:
        runner: Loaded model hook runner (or lightweight test double).
        unit: Resolved unit handle.
        draft: The draft.
        scale: Positive unit activation scale from the scan.
        thresh: Active threshold fraction of ``scale``.

    Returns:
        ``(lines, failures)``: each active probe, and each active trigger form that the draft
        doesn't list, is a failure.
    """
    baseline = _baseline_lines(runner, unit, scale, thresh)
    bp = _probe_lines(
        runner, unit, draft.boundary_probes, scale, thresh, "Your boundary-probe specificity check"
    )
    lines, failures = [], 0
    # Each probe section is a header line and then one line for each active probe.
    for section in (baseline, bp):
        lines.extend(section)
        failures += max(len(section) - 1, 0)
    triggers, missing = _trigger_lines(runner, unit, draft.activating_tokens, scale, thresh)
    return [*lines, *triggers], failures + missing


def measure_round(
    runner: NeuronHookRunner,
    identifier: ComponentIdentifier,
    examples: Sequence[ActivatingExample],
    draft: HypothesisDraft,
    *,
    head_profile: HeadProfile | None = None,
    dictionary_profile: DictionaryProfile | None = None,
    first_token_floor: bool = False,
    superposition_profile=None,
    policy: ReviewPolicy | None = None,
) -> tuple[str, int]:
    """Measure ``draft`` on ``runner``, format feedback and count the failures.

    Args:
        runner: Loaded model hook runner.
        identifier: Component being audited.
        examples: Top-activating scan examples setting the activation scale.
        draft: Call 1 hypothesis draft to measure.
        head_profile: Optional attention-head profile.
        dictionary_profile: Optional sparse-dictionary profile.
        first_token_floor: Whether the unit has a first-token floor.
        superposition_profile: Optional superposition profile.
        policy: Review policy supplying active threshold and delta tolerances.

    Returns:
        ``(feedback, failures)``. ``feedback`` is the markdown block for the refinement call.
        ``failures`` counts the pairs that are FAIL or unmeasured, the active ordinary-prose
        and boundary probes, and a claimed mechanism that is not the measured one. The result
        is ``("", 0)`` when ``examples`` has no positive max activation.

    >>> measure_round(None, None, [], None)
    ('', 0)
    """
    scale = max((e.max_activation for e in examples), default=0.0)
    if scale <= 0.0:
        return "", 0
    # Measure each draft pair against the scan scale and check ablation KL for mechanism fit.
    active_policy = policy or ReviewPolicy()
    unit = unit_of(
        identifier, head_profile, dictionary_profile, first_token_floor, superposition_profile
    )
    thresh = active_policy.activation_threshold
    failures = 0
    lines = [
        "## Live model measurements of your draft counterfactuals",
        f"Unit scale (max_activation from scan): {scale:.4f}. "
        f"Active threshold ({thresh:.2f} * max): {thresh * scale:.4f}.",
    ]
    for idx, cf in enumerate(draft.counterfactuals, 1):
        b_act, b_note = _peak_detail(runner, unit, cf.base_prompt)
        c_act, c_note = _peak_detail(runner, unit, cf.counterfactual_prompt)
        args = (
            idx, cf.base_prompt, cf.counterfactual_prompt, cf.expected_delta,
            b_act, c_act, scale, active_policy, b_note, c_note,
        )  # fmt: skip
        line, passed = _pair_line(*args)
        lines.append(line)
        failures += not passed
    probes, missing = _specificity_lines(runner, unit, draft, scale, thresh)
    lines.extend(probes)
    failures += missing
    if ablation := _ablation_line(runner, unit, draft):
        line, matches = ablation
        lines.append(line)
        failures += not matches
    lines.append(REFINE_INSTRUCTIONS)
    return "\n".join(lines), failures


def refine_prompt(base_prompt: str, draft: HypothesisDraft, feedback: str) -> str:
    """Append Call 1's JSON draft and live ``feedback`` after ``base_prompt``.

    Args:
        base_prompt: Original task prompt (kept intact as a cacheable prefix).
        draft: Call 1 hypothesis draft.
        feedback: Live measurement feedback from :func:`measure_round`.

    Returns:
        Combined user prompt for the refinement call.

    >>> from openinterpretability.agents.proposer import CounterfactualDraft
    >>> cf = CounterfactualDraft(
    ...     base_prompt="a", counterfactual_prompt="b", expected_delta=0.5, rationale="r"
    ... )
    >>> d = HypothesisDraft(
    ...     explanation="x", activating_tokens=["a"], mechanism="retrospective",
    ...     counterfactuals=[cf] * 3,
    ... )
    >>> "LIVE" in refine_prompt("BASE", d, "LIVE")
    True
    """
    return (
        f"{base_prompt}\n\n## Your latest draft\n```json\n"
        f"{json.dumps(draft.model_dump(), indent=2)}\n```\n\n{feedback}"
    )


def refine_draft(
    agent: ProposerAgent,
    base_prompt: str,
    draft: HypothesisDraft,
    runner: NeuronHookRunner,
    identifier: ComponentIdentifier,
    examples: Sequence[ActivatingExample],
    *,
    head_profile: HeadProfile | None = None,
    dictionary_profile: DictionaryProfile | None = None,
    first_token_floor: bool = False,
    superposition_profile=None,
    rounds: int = REFINE_ROUNDS,
) -> HypothesisDraft:
    """Measure ``draft`` live and refine it, for up to ``rounds`` rounds.

    Each round measures the latest draft. It stops when the measurement has no failure.
    Otherwise it asks ``agent`` for a refined draft from that measurement.

    Args:
        agent: Proposer agent issuing the refinement structured call.
        base_prompt: Original proposal task prompt.
        draft: Call 1 hypothesis draft.
        runner: Loaded model hook runner for live counterfactual measurements.
        identifier: Component being audited.
        examples: Top-activating scan examples.
        head_profile: Optional attention-head profile.
        dictionary_profile: Optional sparse-dictionary profile.
        first_token_floor: Whether the unit has a first-token floor.
        superposition_profile: Optional superposition profile.
        rounds: The maximum number of refinement calls.

    Returns:
        The latest refined draft, or ``draft`` unchanged if no scale was available or its
        first measurement had no failure.

    >>> refine_draft(None, "BASE", "draft", None, None, [])
    'draft'
    """
    for _ in range(rounds):
        feedback, failures = measure_round(
            runner,
            identifier,
            examples,
            draft,
            head_profile=head_profile,
            dictionary_profile=dictionary_profile,
            first_token_floor=first_token_floor,
            superposition_profile=superposition_profile,
        )
        if not feedback or not failures:
            break
        draft = agent.structured(HypothesisDraft, refine_prompt(base_prompt, draft, feedback))
    return draft
