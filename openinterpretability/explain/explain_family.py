"""One run for a family of prompts, with a joint plan of their experiments (#7819).

``explain --run`` plans and runs one prompt. The prompts of one family share most of their
units. In the #7005 pilot, the second prompt started at 55.5% coverage, because the first
prompt's run had VERIFIED its units. ``explain-family`` plans the prompts together instead,
with :func:`openinterpretability.explain.explain_joint.greedy`. Each pick's value is summed over the
prompts, each capped at the target, so a unit that helps several prompts is picked first
(#7061). On eight copy-family prompts the joint plan needed 118 experiments, against 160
planned apart (``papers/coverage-planner``).

The run draws for the joint plan's targets, in its order, with
:class:`~openinterpretability.planning.explanation_targets.TargetedDraws`. :class:`FamilyMeter`
gives the lowest prompt's coverage, so the run stops only when every prompt reaches the
target. Each prompt keeps its own explanation record (#5220 §9.6): ``explain-family
--record`` writes one for each prompt, as ``explain --record`` does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from openinterpretability.explain.explain_default_on import leave_out_default_on


def read_prompts(path: Path) -> list[str]:
    """The family's prompts: each line of ``path`` that isn't blank, without its newline.

    Args:
        path: A text file with one prompt on each line.

    Returns:
        The prompts, in the file's order, each once.

    Raises:
        ValueError: The file holds no prompt.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     f = Path(d) / "family.txt"
        ...     _ = f.write_text("A cat has four legs\\n\\nA cat has four legs\\nA bird has two\\n")
        ...     read_prompts(f)
        ['A cat has four legs', 'A bird has two']
    """
    seen: dict[str, None] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            seen.setdefault(line, None)
    if not seen:
        raise ValueError(f"{path} holds no prompt: put one prompt on each line")
    return list(seen)


def joint_order(scorers, plans, target: float):
    """The prompts' unit experiments, in the joint plan's order, then the rest.

    Each pick's ``gain`` becomes its marginal gain, summed over the prompts. The experiments
    that the plan doesn't pick follow, in the order that they first appear.

    Args:
        scorers: One coverage measure for each prompt (``explain_coverage.scorer``).
        plans: Each prompt's planned experiments, in the same order.
        target: The coverage that each prompt must reach.

    Returns:
        ``(experiments, plan)``: the order, and the joint plan of
        :func:`~openinterpretability.explain.explain_joint.greedy`.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> shared, a = N(target="s", units=["s"]), N(target="a", units=["a"])
        >>> b = N(target="b", units=["b"])
        >>> def scorer(helps):
        ...     return N(raw=lambda sets: [0.5 * sum(u in helps for u in s) for s in sets])
        >>> plans = [N(experiments=[a, shared]), N(experiments=[b, shared])]
        >>> order, plan = joint_order([scorer("as"), scorer("bs")], plans, 0.5)
        >>> [e.target for e in order], plan.reached
        (['s', 'a', 'b'], 2)
    """
    from openinterpretability.explain.explain_joint import candidates_of, greedy

    candidates = candidates_of(plans)
    plan = greedy(scorers, candidates, target)
    for pick, gain in zip(plan.chosen, plan.gains, strict=True):
        pick.gain = gain
    picked = {id(e) for e in plan.chosen}
    return [*plan.chosen, *(e for e in candidates if id(e) not in picked)], plan


def groups_of(plans) -> list:
    """The prompts' planned superposition and circuit experiments, each target once.

    Args:
        plans: Each prompt's planned experiments.

    Returns:
        The group experiments, by gain, as ``explain --run`` takes them.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> low, high = N(target="L1/S1", gain=0.1), N(target="L2/S2", gain=0.3)
        >>> plans = [N(groups=[low, high]), N(groups=[N(target="L1/S1", gain=0.9)])]
        >>> [(g.target, g.gain) for g in groups_of(plans)]
        [('L2/S2', 0.3), ('L1/S1', 0.1)]
    """
    from openinterpretability.planning.explanation_targets import by_gain

    seen: dict = {}
    for planned in plans:
        for e in by_gain(planned.groups):
            seen.setdefault(e.target, e)
    return list(seen.values())


@dataclass
class FamilyMeter:
    """The lowest coverage of the family's prompts, so the run ends when every one is there.

    Each meter measures one prompt (``CoverageMeter`` or ``ShareMeter``). :attr:`note` says
    each prompt's coverage, in the family's order.

    >>> meter = FamilyMeter([lambda: 0.9, lambda: 0.75])
    >>> meter(), meter.note
    (0.75, ', the lowest of 2 prompts: 90.0%, 75.0%')
    """

    meters: list
    note: str = ""
    shares: list[float] = field(default_factory=list)  # each prompt's, at the last measure
    shared: object = None  # the slots' SharedDraws, which keep the last measure (#7873)
    last: tuple | None = None  # (key, shares) of this process's last measure

    def __call__(self) -> float:
        """Measure each prompt, or reuse the last measure while no prompt's units changed.

        Measuring every prompt against random sets took 283 s of a 290 s draw (#7873).

        Returns:
            The lowest prompt's coverage.
        """
        from openinterpretability.planning.explanation_targets import _Keyed

        reg = self._registry()
        keyed = [m for m in self.meters if isinstance(m, _Keyed)]
        for meter in keyed:
            meter._cache = reg[(meter.model, meter.wiki_dir)]
        try:
            key = self._key()
            found = self._reused(key)
            self.shares = found if found is not None else [meter() for meter in self.meters]
        finally:
            for meter in keyed:
                meter._cache = None
        if found is None and key is not None:
            self._keep(key, self.shares)
        each = ", ".join(f"{share:.1%}" for share in self.shares)
        again = ", reused" if found is not None else ""
        self.note = f", the lowest of {len(self.shares)} prompts: {each}{again}"
        return min(self.shares)

    def _registry(self) -> dict:
        """Load registry and circuit labels once per ``(model, wiki_dir)`` across keyed meters."""
        from openinterpretability.explain import registry_labels
        from openinterpretability.explain.explain_groups import circuit_labels
        from openinterpretability.planning.explanation_targets import _Keyed

        loaded: dict = {}
        for meter in self.meters:
            if isinstance(meter, _Keyed) and (pair := (meter.model, meter.wiki_dir)) not in loaded:
                loaded[pair] = (
                    registry_labels(meter.wiki_dir, meter.model),
                    circuit_labels(meter.wiki_dir, meter.model),
                )
        return loaded

    def _key(self) -> list | None:
        """Each prompt's explained units, or None if a meter can't say (it is measured)."""
        keys = [getattr(meter, "key", None) for meter in self.meters]
        return None if None in keys else [k() for k in keys]

    def _reused(self, key: list | None) -> list | None:
        """The last measure's shares, if it had ``key``: this process's, else the slots'.

        Args:
            key: The registry's key now, or None.
        """
        if key is None:
            return None
        if self.last is not None and self.last[0] == key:
            return list(self.last[1])
        if self.shared is not None:
            with self.shared.locked() as state:
                kept = state.get("measure")
            if kept is not None and kept["key"] == key:
                self.last = (key, kept["shares"])
                return list(kept["shares"])
        return None

    def _keep(self, key: list, shares: list[float]) -> None:
        """Keep a new measure here and, in a parallel run, for the other slots.

        Args:
            key: The registry's key that it was measured at.
            shares: Each prompt's coverage.
        """
        self.last = (key, list(shares))
        if self.shared is not None:
            with self.shared.locked() as state:
                state["measure"] = {"key": key, "shares": list(shares)}


def analyse_family(runner, means, asks, wiki_dir: Path, stages=None, sample=None):
    """Attribute and plan each prompt for ``explain-family`` without discarded passes (#7005).

    Reads the registry states, labels and groups once for the whole family. Scores each
    prompt's initial coverage through
    :class:`~openinterpretability.explain.explain_batched.KeptSets`, and passes the same scorers to
    :func:`prepare_family`. With ``sample``, the plans leave out the default-on poles
    (:mod:`openinterpretability.explain.explain_default_on`, #13006).

    Args:
        runner: The model's runner.
        means: Each unit's corpus mean.
        asks: Each prompt's question (``cli_explain.Ask``).
        wiki_dir: The registry.
        stages: Optional :class:`~labinacan.progress.Stages` reporter.
        sample: Optional ``(texts, tokens)``: the corpus sample of ``means``, on which the
            default-on poles without a record are measured. None leaves every pole in.

    Returns:
        ``(founds, scorers)`` in ``asks`` order.
    """
    from types import SimpleNamespace

    from openinterpretability.explain import explain, explain_groups, explain_plan, registry_labels
    from openinterpretability.explain.explain_coverage import scorer
    from openinterpretability.planning.planner import configured_windows, load_states

    model = asks[0].model
    # Load only this model's registry states and group metadata once per family.
    states = load_states(wiki_dir, model=model)
    labels = registry_labels(wiki_dir, model, states)
    groups = explain_groups.superpositions(model) + explain_groups.circuits(model)
    group_labels = explain_groups.circuit_labels(wiki_dir, model)
    window = configured_windows().get(model)
    founds, scorers = [], []
    for k, ask in enumerate(asks, start=1):
        if stages is not None:
            stages.next(f"Analysing prompt {k} of {len(asks)}: {ask.prompt}")
        result = explain(
            runner, model, ask.prompt, means, labels, token=ask.token, position=ask.position,
            top=ask.top, edges=ask.edges, groups=groups, group_labels=group_labels,
        )  # fmt: skip
        planned = explain_plan.plan(
            result, states, model, target=explain_plan.TARGET, window=window, groups=groups
        )
        explained = [unit for unit, _, _, done in result.order if done]
        sc = scorer(runner, means, ask.prompt, result.token_id, ask.position, explained)
        raw = sc.raw([[]])[0]
        cov = None if raw is None else min(raw, 1.0)
        founds.append(
            SimpleNamespace(
                result=result, planned=planned, coverage={"coverage": cov}, groups=groups
            )
        )
        scorers.append(sc)
    if sample is not None:
        leave_out_default_on(founds, runner, *sample, states, model)
    return founds, scorers


def _with_reserve_gains(chosen: list, scorers, plan, rest: list) -> list:
    """``chosen``, with each reserve's joint gain on top of the plan (#12924).

    Args:
        chosen: The run's targets.
        scorers: One coverage measure for each prompt.
        plan: The joint plan of :func:`joint_order`.
        rest: The unit experiments that the plan didn't pick.

    Returns:
        The targets, with ``reserve_gain`` set on each target of ``rest``.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> from openinterpretability.explain.explain_joint import greedy
        >>> from openinterpretability.planning.explanation_targets import Target
        >>> prompt = N(raw=lambda sets: [0.5 - 0.25 * ("b" in s) for s in sets])
        >>> plan = greedy([prompt], [], 0.9)
        >>> ts = [Target("x/L1/N1-positive", "x", 1, "", "L1/N1+"), Target("s", "x", 1, "", "S")]
        >>> [t.reserve_gain for t in _with_reserve_gains(ts, [prompt], plan,
        ...                                              [N(target="L1/N1+", units=["b"])])]
        [-0.25, None]
    """
    from dataclasses import replace

    from openinterpretability.explain.explain_joint import rest_gains

    gains = dict(zip((e.target for e in rest), rest_gains(scorers, plan, rest), strict=True))
    return [replace(t, reserve_gain=gains[t.label]) if t.label in gains else t for t in chosen]


def prepare_family(founds, asks, measure, wiki_dir: Path, target: float, scorers=None,
                   reserves: bool = False):  # fmt: skip
    """The family's run: the joint plan's targets, and a meter of every prompt (#7819).

    Args:
        founds: Each prompt's analysis (``analyse_family`` or ``cli_explain._analyse``).
        asks: Each prompt's question, in the same order.
        measure: ``(runner, means)``, which the joint plan and the meters run.
        wiki_dir: The registry.
        target: The coverage that each prompt must reach.
        scorers: Optional prebuilt :class:`~openinterpretability.explain.explain_batched.KeptSets`
            list, one per prompt, reused instead of re-running clean and ablated passes.
        reserves: Also measure the joint gain of each unit experiment that the plan didn't
            pick, as its target's ``reserve_gain`` (#12924). This costs one more scan.

    Returns:
        A :class:`~openinterpretability.explain.running.explain_run.Prepared` run.
    """
    import click

    from openinterpretability.circuit_draws.targets import family_prompts
    from openinterpretability.explain import registry_labels
    from openinterpretability.explain.explain_coverage import scorer
    from openinterpretability.explain.running.explain_run import Prepared, _meter
    from openinterpretability.planning.explanation_targets import standby_targets, targets

    runner, means = measure
    if scorers is None:
        scorers = [
            scorer(
                runner,
                means,
                ask.prompt,
                found.result.token_id,
                ask.position,
                [unit for unit, _, _, done in found.result.order if done],
            )  # fmt: skip
            for found, ask in zip(founds, asks, strict=True)
        ]
    plans = [found.planned for found in founds]
    order, plan = joint_order(scorers, plans, target)
    click.echo(f"The joint plan: {len(plan.chosen)} experiments bring {plan.reached} of "
               f"{len(founds)} prompts to {target:.0%}.")  # fmt: skip
    model = asks[0].model
    prompts = family_prompts(getattr(runner, "tokenizer", None), plans, asks)
    chosen = targets([*order, *groups_of(plans)], model, founds[0].groups, prompts)
    if reserves:
        chosen = _with_reserve_gains(chosen, scorers, plan, order[len(plan.chosen) :])
    labels = registry_labels(wiki_dir, model)
    standby: dict = {}
    for found in founds:
        for t in standby_targets(found.result.order, chosen, model, wiki_dir, labels):
            standby.setdefault(t.slug, t)
    pairs = zip(founds, asks, strict=True)
    meter = FamilyMeter([_meter(found, ask, measure, wiki_dir) for found, ask in pairs])
    before = min((f.coverage.get("coverage") or 0.0) for f in founds)
    return Prepared(chosen, target, meter, list(standby.values()), before)
