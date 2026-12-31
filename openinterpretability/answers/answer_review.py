"""Measure and decide an answer claim (issue #4778, ``core/records/answer_records.py``).

:func:`review` runs the claim's route on the model. It mean-ablates the route, keeps only
the route live, and patches the route from the corrupted prompt. It does the same for
matched random sets (:func:`~openinterpretability.explain.explain_coverage.matched_draw`). Under
rule 1.1 it also patches from each of the reviewer's corrupted prompts. It draws the random
sets' seed itself, so the proposer can't tune against them (#4892). Then it checks
each counterfactual prompt. The baseline for ablation is each unit's mean on the
corpus, as ``explain`` uses (:func:`~openinterpretability.explain.unit_means`).
"""

from __future__ import annotations

import random
import secrets
from datetime import UTC, datetime

import torch

from openinterpretability.answers.answer_review_helpers import (
    _capture_hook,
    _patch_heads_hook,
    _patch_neurons_hook,
    _sites,
)
from openinterpretability.core.analysis.answer_rules import BEFORE_SEPARATION
from openinterpretability.core.records.answer_records import (
    AnswerClaim,
    AnswerMeasures,
    AnswerPolicy,
    AnswerProbes,
    AnswerRecord,
    AnswerVerdict,
    RouteSpace,
    baseline_rule,
    decide,
    parse_unit,
)
from openinterpretability.explain import mean_ablation
from openinterpretability.explain.explain_coverage import (
    DRAWS,
    SEED,
    _log_prob,
    _share,
    keep_hooks,
    matched_draw,
)
from openinterpretability.explain.explain_groups import HEAD


def answer_token(runner, answer: str) -> int:
    """The answer's token id. The answer must be one token.

    Args:
        runner: Model runner providing the tokenizer.
        answer: Target answer text that must encode to one token.

    Returns:
        The token's id.

    Raises:
        ValueError: The answer is not one token.

    Examples:
        >>> from types import SimpleNamespace
        >>> encode = lambda text, add_special_tokens: [7] if text == " sky" else [1, 2]
        >>> answer_token(SimpleNamespace(tokenizer=SimpleNamespace(encode=encode)), " sky")
        7
    """
    ids = runner.tokenizer.encode(answer, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"the answer {answer!r} is {len(ids)} tokens, not one")
    return ids[0]


def check_probes(tokenizer, claim: AnswerClaim, probes: AnswerProbes,
                 policy: AnswerPolicy) -> list[str]:  # fmt: skip
    """What is wrong with the reviewer's corrupted prompts (rules 1.1 and 1.3, #4892, #15476).

    Args:
        tokenizer: Model tokenizer used to compare prompt token counts.
        claim: Proposer's answer claim supplying the original and corrupted prompts.
        probes: Reviewer's probe set whose corrupted prompts are checked.
        policy: Review policy setting the protocol version and minimum corrupted count.

    Returns:
        One message for each problem.

    Examples:
        >>> from types import SimpleNamespace
        >>> tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=True: text.split())
        >>> claim = SimpleNamespace(prompt="the sky is", corrupted="the sea is")
        >>> probes = SimpleNamespace(corrupted=["the sun is", "the sun"], separating=["the sun is"])
        >>> check_probes(tokenizer, claim, probes, AnswerPolicy())
        ["the reviewer's corrupted prompt 'the sun' is not 3 tokens"]
    """
    if policy.protocol_version == "1.0":
        return []
    problems = []
    if len(probes.corrupted) < policy.min_reviewer_corrupted:
        problems.append(f"the reviewer wrote {len(probes.corrupted)} corrupted prompts, "
                        f"not {policy.min_reviewer_corrupted}–3")  # fmt: skip
    clean = len(tokenizer.encode(claim.prompt))
    for c in probes.corrupted:
        if len(tokenizer.encode(c)) != clean:
            problems.append(f"the reviewer's corrupted prompt {c!r} is not {clean} tokens")
        if c in (claim.prompt, claim.corrupted):
            problems.append(f"the reviewer's corrupted prompt {c!r} repeats the claim's")
    if policy.protocol_version not in BEFORE_SEPARATION and not probes.separating:
        problems.append("the reviewer marked no corrupted prompt in `separating`")
    return problems


def check_claim(tokenizer, claim: AnswerClaim) -> list[str]:
    """What is wrong with ``claim`` before any measure: token counts and unit labels.

    Args:
        tokenizer: Model tokenizer used to check answer and prompt token counts.
        claim: Proposer's answer claim to check before running measurements.

    Returns:
        One message for each problem.

    Examples:
        >>> from types import SimpleNamespace
        >>> tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=True: text.split())
        >>> claim = SimpleNamespace(answer="blue", prompt="the sky is", corrupted="the sea",
        ...                         route=["L0/H1"])
        >>> check_claim(tokenizer, claim)
        ['the corrupted prompt is 2 tokens, the prompt 3']
    """
    problems = []
    if len(tokenizer.encode(claim.answer, add_special_tokens=False)) != 1:
        problems.append(f"the answer {claim.answer!r} is not one token")
    clean, corrupted = (len(tokenizer.encode(t)) for t in (claim.prompt, claim.corrupted))
    if clean != corrupted:
        problems.append(f"the corrupted prompt is {corrupted} tokens, the prompt {clean}")
    for label in claim.route:
        try:
            parse_unit(label)
        except ValueError as error:
            problems.append(str(error))
    return problems


def every_unit(runner, means) -> list[tuple[int, int, str]]:
    """Every neuron pole and every head of the model, for the matched random draws.

    Args:
        runner: Model runner supplying the attention head count.
        means: Corpus mean activations naming every layer and neuron width.

    Returns:
        The units, as ``(layer, index, pole or "head")``.

    Examples:
        >>> from types import SimpleNamespace
        >>> means = SimpleNamespace(neurons={0: torch.zeros(1)}, heads={0: None})
        >>> every_unit(SimpleNamespace(n_heads=1), means)
        [(0, 0, 'positive'), (0, 0, 'negative'), (0, 0, 'head')]
    """
    units = []
    for layer, mean in sorted(means.neurons.items()):
        poles = ("positive", "negative")
        units += [(layer, n, pole) for n in range(mean.shape[0]) for pole in poles]
        if means.heads:
            units += [(layer, h, HEAD) for h in range(runner.n_heads)]
    return units


@torch.no_grad()
def patch_hooks(runner, corrupted: str, units):
    """Hooks that set ``units`` to their values on ``corrupted``, past the first token.

    Args:
        runner: Model runner used to record activations on ``corrupted``.
        corrupted: Corrupted prompt whose route activations are transplanted.
        units: Parsed ``(layer, index, pole)`` units to capture and patch.

    Returns:
        The neuron hooks and the head hooks, each keyed by layer.
    """
    neurons, heads = _sites(units)
    seen_n: dict[int, torch.Tensor] = {}
    seen_h: dict[int, torch.Tensor] = {}
    with runner.hooks({la: _capture_hook(seen_n, la) for la in neurons}, None,
                      {la: _capture_hook(seen_h, la) for la in heads}):  # fmt: skip
        runner.forward(runner.encode(corrupted))
    return (
        {la: _patch_neurons_hook(seen_n, neurons[la], la) for la in neurons},
        {la: _patch_heads_hook(runner, seen_h, heads[la], la) for la in heads},
    )


@torch.no_grad()
def top_token(runner, prompt: str) -> int:
    """The model's top token after ``prompt``.

    Args:
        runner: Model runner used to score next-token logits.
        prompt: Prompt text whose top next token is returned.

    Returns:
        The token's id.

    Examples:
        >>> from types import SimpleNamespace
        >>> logits = torch.tensor([[[0.0, 2.0, 1.0]]])
        >>> runner = SimpleNamespace(encode=len, forward=lambda ids: logits)
        >>> top_token(runner, "the sky is")
        1
    """
    return int(runner.forward(runner.encode(prompt))[0, -1].argmax())


def _came_out(runner, token: int, prompts, tops: dict[str, str]) -> dict[str, bool]:
    """Each prompt → whether the answer stayed or changed as it predicts.

    Args:
        runner: Model runner used to predict and decode top tokens.
        token: Token id of the claim's answer.
        prompts: Counterfactual or probe items specifying ``prompt`` and ``expect``.
        tops: Output mapping populated with each prompt's decoded top token.
    """
    out = {}
    for c in prompts:
        top = top_token(runner, c.prompt)
        tops[c.prompt] = runner.tokenizer.decode([top])
        out[c.prompt] = (top == token) == (c.expect == "kept")
    return out


def draw_seed() -> int:
    """A seed for the matched random sets, drawn at review time (rule 1.1, #4892).

    Returns:
        The seed, from 0 to 2**31 - 1.

    Examples:
        >>> 0 <= draw_seed() < 2**31
        True
    """
    return secrets.randbelow(2**31)


def dependence(runner, means, prompt: str, token: int, position: int, coverage: dict,
               *, draws: int = DRAWS, seed: int = SEED) -> dict:  # fmt: skip
    """Whether the gates ``necessity`` and ``sufficiency`` have a baseline on a prompt (#5967).

    Both gates divide by the all-unit cut. That is the answer's clean log-probability minus
    its log-probability with every unit mean-ablated. The units' effects can cancel. Then
    that cut is near 0 or negative, and no route can pass the two gates. ``explain`` then
    plans no answer experiment (:func:`~openinterpretability.explain.explain_plan.answer_step`).

    The scale for "near 0" comes from ``draws`` random sets, matched by kind and layer to the
    coverage's minimal set. That set is the likeliest route before a claim exists. Each set
    is mean-ablated alone, and its cut is measured as the review measures a route's cut
    (:func:`measure`).

    Args:
        runner: The model.
        means: Each unit's corpus mean.
        prompt: The prompt.
        token: The answer's token id.
        position: The answer's position.
        coverage: The output of
            :func:`~openinterpretability.explain.explain_coverage.prompt_coverage`. Its ``clean``,
            ``ablated`` and ``minimal_units`` are used.
        draws: The number of random sets.
        seed: The seed of the random sets.

    Returns:
        ``all_cut``, ``null_cuts`` and ``measurable`` (:func:`measurable`).


    """
    rng, units = random.Random(seed), every_unit(runner, means)
    nulls = [matched_draw(rng, units, coverage["minimal_units"]) for _ in range(draws)]
    clean = coverage["clean"]
    cuts = [clean - _log_prob(runner, prompt, token, position, mean_ablation(n, means, runner))
            for n in nulls]  # fmt: skip
    all_cut = clean - coverage["ablated"]
    return {"all_cut": all_cut, "null_cuts": cuts, "measurable": measurable(all_cut, cuts)}


def measurable(all_cut: float, null_cuts: list[float]) -> bool:
    """Whether ``all_cut`` is greater than the largest absolute cut of the random sets (#5967).

    Then ablating every unit does more than ablating any random set of the route's size.
    So the route's share of the all-unit cut means something.

    Args:
        all_cut: The clean log-probability minus the log-probability with every unit
            mean-ablated.
        null_cuts: The cut of each random set. With none, ``all_cut`` must be positive.

    Returns:
        True when the gates ``necessity`` and ``sufficiency`` have a baseline.

    Examples:
        >>> measurable(1.0, [0.2, -0.5]), measurable(0.4, [0.2, -0.5])
        (True, False)
    """
    return all_cut > max((abs(c) for c in null_cuts), default=0.0)


def _measure_lp(runner, default_prompt: str, token: int, position: int):
    """Build a callable that scores ``token`` at ``position``.

    Args:
        runner: Model runner used to evaluate log-probabilities.
        default_prompt: Prompt scored when the callable receives no prompt.
        token: Token id of the answer to score.
        position: Token position where the answer is predicted.
    """

    def lp(prompt: str = default_prompt, hooks=None) -> float:
        """Return the log-probability of ``token`` on ``prompt`` under ``hooks``.

        Args:
            prompt: Prompt text to score; defaults to ``default_prompt``.
            hooks: Optional ablation or patching hooks for the forward pass.
        """
        return _log_prob(runner, prompt, token, position, hooks)

    return lp


def _patched_share(lp, runner, clean: float, corrupted: str, gap: float, units) -> float | None:
    """Fraction of ``gap`` moved by patching ``units`` from ``corrupted``.

    Args:
        lp: Callable scoring the answer log-probability under optional hooks.
        runner: Model runner used to build activation patching hooks.
        clean: Clean answer log-probability on the original prompt.
        corrupted: Corrupted prompt supplying patched activations.
        gap: Difference between clean and corrupted answer log-probabilities.
        units: Parsed ``(layer, index, pole)`` units to patch.
    """
    moved = clean - lp(hooks=patch_hooks(runner, corrupted, units))
    return moved / gap if abs(gap) > 1e-9 else None


def _reviewer_patching(
    lp, runner, clean: float, route, nulls, corrupted: str
) -> tuple[float | None, list[float | None]]:
    """Patching share of ``route`` and every random set from one reviewer prompt.

    Args:
        lp: Callable scoring the answer log-probability under optional hooks.
        runner: Model runner used to build activation patching hooks.
        clean: Clean answer log-probability on the original prompt.
        route: Parsed ``(layer, index, pole)`` units in the claim's route.
        nulls: Matched random unit sets drawn for the null baseline.
        corrupted: Reviewer-written corrupted prompt to patch from.
    """
    their_gap = clean - lp(corrupted)
    return (
        _patched_share(lp, runner, clean, corrupted, their_gap, route),
        [_patched_share(lp, runner, clean, corrupted, their_gap, n) for n in nulls],
    )


def measure(runner, means, claim: AnswerClaim, probes: AnswerProbes, policy: AnswerPolicy,
            seed: int = 0) -> AnswerMeasures:  # fmt: skip
    """Every measure of the module docstring, for ``claim`` on ``probes``.

    Args:
        runner: Model runner used for clean, ablated, patched, and probe passes.
        means: Corpus mean activations for mean ablation and random-set draws.
        claim: Proposer's answer claim supplying the prompt, route, and counterfactuals.
        probes: Reviewer's probes supplying more prompts and corrupted prompts.
        policy: Review policy setting the number of matched random sets to draw.
        seed: Seed for drawing matched random sets.

    Returns:
        The measures.
    """
    token, position = answer_token(runner, claim.answer), claim.position
    route = [parse_unit(u) for u in claim.route]
    lp = _measure_lp(runner, claim.prompt, token, position)
    clean, ablated = lp(), lp(hooks=keep_hooks(runner, means, []))
    gap = clean - lp(claim.corrupted)
    rng, units = random.Random(seed), every_unit(runner, means)
    nulls = [matched_draw(rng, units, route) for _ in range(policy.null_sets)]
    tops: dict[str, str] = {}
    theirs = {c: _reviewer_patching(lp, runner, clean, route, nulls, c) for c in probes.corrupted}
    return AnswerMeasures(
        clean=clean, all_cut=clean - ablated,
        route_cut=clean - lp(hooks=mean_ablation(route, means, runner)),
        null_cuts=[clean - lp(hooks=mean_ablation(n, means, runner)) for n in nulls],
        sufficiency=_share(clean, ablated, lp(hooks=keep_hooks(runner, means, route))),
        corrupted_gap=gap,
        patching=_patched_share(lp, runner, clean, claim.corrupted, gap, route),
        null_patching=[_patched_share(lp, runner, clean, claim.corrupted, gap, n) for n in nulls],
        reviewer_patching={c: v[0] for c, v in theirs.items()},
        reviewer_null_patching={c: v[1] for c, v in theirs.items()}, null_seed=seed,
        controls=_came_out(runner, token, claim.counterfactuals, tops),
        probes=_came_out(runner, token, probes.prompts, tops), top_tokens=tops,
    )  # fmt: skip


def review(runner, means, claim: AnswerClaim, probes: AnswerProbes,
           policy: AnswerPolicy | None = None, seed: int | None = None,
           remeasures: str | None = None, texts=None) -> AnswerRecord:  # fmt: skip
    """Measure ``claim`` on ``probes``, decide it, and return the record.

    The record holds the route's reading on every prompt too (#4917). ``remeasures`` names
    an earlier record of the same claim and probes that this one measures again. With no
    ``seed``, the review draws one, and the record keeps it (#4892).

    Args:
        runner: Model runner used to check, measure, and read the claim.
        means: Corpus mean activations for ablation, random draws, and route readings.
        claim: Proposer's answer claim to evaluate.
        probes: Reviewer's probes and corrupted prompts to test ``claim`` against.
        policy: Review policy thresholds; defaults to :class:`AnswerPolicy`.
        seed: Optional seed for matched random sets; drawn at review time when ``None``.
        remeasures: Optional id of an earlier record that this run remeasures.
        texts: Optional corpus texts used to fit the route space.

    Returns:
        The record.

    Raises:
        ValueError: The claim or the probes fail a check before any measure.
    """
    from openinterpretability.answers import answer_separating
    from openinterpretability.answers.answer_readings import read_all

    policy = policy or AnswerPolicy()
    problems = check_claim(runner.tokenizer, claim) + check_probes(
        runner.tokenizer, claim, probes, policy
    )
    problems += answer_separating.check(runner.tokenizer, claim, probes)
    if problems:
        raise ValueError("; ".join(problems))
    seed = draw_seed() if seed is None else seed
    measured = measure(runner, means, claim, probes, policy, seed)
    token = answer_token(runner, claim.answer)
    readings, routed = read_all(runner, means, claim, probes, token, texts)
    measured = measured.model_copy(update={
        "separating": answer_separating.read(runner, claim, probes),
        "readings": readings, "route_space": RouteSpace(**routed) if routed else None,
    })  # fmt: skip
    status, gates = decide(measured, policy)
    verdict = AnswerVerdict(status=status, gates=gates, baseline=baseline_rule(measured, policy),
                            policy=policy, measures=measured,
                            reviewer_agent_model=probes.reviewer_agent_model,
                            timestamp=datetime.now(UTC))  # fmt: skip
    return AnswerRecord(claim=claim, probes=probes, verdict=verdict, remeasures=remeasures)
