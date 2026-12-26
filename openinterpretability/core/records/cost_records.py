"""The cost records that experiments carry: stage times, LLM calls and an answerer's usage.

:mod:`openinterpretability.core.costs` measures them and exports every name here.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field

from openinterpretability.core.runtime import pricing
from openinterpretability.core.strict import StrictModel


class StageTiming(StrictModel):
    """Wall-clock seconds that one stage of a command took, and the memory it reached."""

    stage: str = Field(
        min_length=1,
        examples=["model_load", "scan", "lenses", "proposer", "probe_measurement", "gates"],
    )
    seconds: float = Field(ge=0.0)
    peak_rss_mb: int | None = Field(
        default=None,
        ge=0,
        description="The process's peak resident memory so far, when the stage ended. It "
        "never falls, so the stage that raises it set the peak. On Apple silicon it leaves "
        "out MPS memory. None in records from before it was measured.",
    )
    peak_cuda_mb: int | None = Field(
        default=None,
        ge=0,
        description="Peak CUDA memory that PyTorch allocated during the stage. None without CUDA.",
    )


class LLMCall(StrictModel):
    """One structured LLM request, counting every retry.

    Token counts and cost are what
    LiteLLM reported, or, for an external answerer, what its usage file says (priced from
    :mod:`openinterpretability.core.runtime.pricing`). ``None`` when nobody reported them.
    """

    agent: str = Field(min_length=1, examples=["proposer", "reviewer", "judge"])
    model: str = Field(min_length=1)
    external: bool = Field(
        default=False,
        description="Answered through a prompt file; the stage's time then runs from the "
        "prompt being written to the answer being written.",
    )
    attempts: int = Field(default=1, ge=0)
    prompt_chars: int | None = Field(default=None, ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    cached_tokens: int | None = Field(default=None, ge=0, description="Prompt tokens cached.")
    cache_write_tokens: int | None = Field(
        default=None, ge=0, description="Prompt tokens written to the cache."
    )
    cost_usd: float | None = Field(default=None, ge=0.0)
    price_table: str | None = Field(
        default=None,
        description="List-price table cost_usd was computed from (pricing.TABLE); None when "
        "the provider reported the cost.",
    )


class RequestUsage(StrictModel):
    """One API request's tokens. ``input_tokens`` excludes cache reads and writes."""

    at: datetime | None = Field(default=None, description="When it was made, if known.")
    input_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_5m_tokens: int = Field(default=0, ge=0)
    cache_write_1h_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class ExternalUsage(RequestUsage):
    """Tokens an external answerer used.

    ``open-interpretability usage`` writes it next to the answer as ``<answer>.usage.json``. It
    holds totals, plus each request when known,
    since prices can depend on a request's size and time. ``cost_usd`` is for a provider
    that reports its own cost; otherwise the requests are priced at list price for the
    model the command records.
    """

    model: str | None = Field(default=None, description="The model the transcript reports.")
    requests: int = Field(default=0, ge=0)
    per_request: list[RequestUsage] = Field(default_factory=list)
    cost_usd: float | None = Field(default=None, ge=0.0)
    source: str | None = Field(default=None, examples=["claude-code:agent-a1b2c3"])
    forbidden_reads: list[str] = Field(
        default_factory=list,
        description="Blocked paths that a reviewer's transcript shows it read "
        "(openinterpretability.core.isolation). `review --probes` refuses a probe set with any.",
    )

    @classmethod
    def of(cls, requests: list[RequestUsage], **kw: Any) -> ExternalUsage:
        """Totals over ``requests``, keeping each one.

        Args:
            requests: Per-request token records to sum.
            kw: Extra :class:`ExternalUsage` fields such as ``model`` or ``source``.

        Returns:
            The usage, with its totals and each request.

        Examples:
            >>> first, second = RequestUsage(input_tokens=10), RequestUsage(output_tokens=2)
            >>> usage = ExternalUsage.of([first, second], source="claude-code:a1")
            >>> usage.requests, usage.input_tokens, usage.output_tokens
            (2, 10, 2)
        """
        keys = [k for k in RequestUsage.model_fields if k != "at"]
        totals = {k: sum(getattr(r, k) for r in requests) for k in keys}
        return cls(requests=len(requests), per_request=requests, **totals, **kw)

    def call_fields(self, model: str) -> dict[str, Any]:
        """Token, cost and price-table fields of an :class:`LLMCall` answered by ``model``.

        Args:
            model: Recorded model name used to look up list prices when cost is unset.

        Returns:
            The fields, by name.

        Examples:
            >>> usage = ExternalUsage(input_tokens=10, cache_read_tokens=90, cost_usd=0.25)
            >>> fields = usage.call_fields("m")
            >>> fields["prompt_tokens"], fields["cached_tokens"], fields["cost_usd"]
            (100, 90, 0.25)
        """
        writes = self.cache_write_5m_tokens + self.cache_write_1h_tokens
        fields = {
            "prompt_tokens": self.input_tokens + self.cache_read_tokens + writes,
            "completion_tokens": self.output_tokens,
            "cached_tokens": self.cache_read_tokens,
            "cache_write_tokens": writes,
        }
        if self.cost_usd is not None:
            return {**fields, "cost_usd": self.cost_usd}
        if self.per_request:
            cost = pricing.cost_usd(model, self.per_request)
        else:  # totals only: made now, each request with the average prompt
            prompt = fields["prompt_tokens"] / max(self.requests, 1)
            cost = pricing.cost_usd(model, [self], prompt=prompt)
        table = pricing.TABLE if cost is not None else None
        return {**fields, "cost_usd": cost, "price_table": table}


class ExperimentCosts(StrictModel):
    """Wall time and LLM usage of the run that produced a record. Reported, never gated."""

    stages: list[StageTiming] = Field(default_factory=list)
    llm_calls: list[LLMCall] = Field(default_factory=list)

    @property
    def seconds(self) -> float:
        """Total seconds over every stage.

        Examples:
            >>> scan = StageTiming(stage="scan", seconds=90)
            >>> ExperimentCosts(stages=[scan, scan]).seconds
            180.0
        """
        return sum(s.seconds for s in self.stages)

    @property
    def cost_usd(self) -> float | None:
        """Total cost of the calls that report one, or ``None`` when none does.

        Examples:
            >>> priced = LLMCall(agent="judge", model="m", cost_usd=0.5)
            >>> ExperimentCosts(llm_calls=[priced, priced]).cost_usd
            1.0
            >>> ExperimentCosts().cost_usd is None
            True
        """
        known = [c.cost_usd for c in self.llm_calls if c.cost_usd is not None]
        return sum(known) if known else None

    def tokens(self) -> tuple[int, int]:
        """(prompt, completion) tokens over the calls that reported them.

        Returns:
            The two sums.

        Examples:
            >>> call = LLMCall(agent="judge", model="m", prompt_tokens=900, completion_tokens=100)
            >>> ExperimentCosts(llm_calls=[call, call]).tokens()
            (1800, 200)
        """
        return (
            sum(c.prompt_tokens or 0 for c in self.llm_calls),
            sum(c.completion_tokens or 0 for c in self.llm_calls),
        )

    def summary(self) -> str:
        """One line for experiment pages.

        For example ``24.5 min (scan 13.9) · peak 5.4 GB RAM · 4 LLM calls · $0.31``. The
        peak is the largest of the commands that made the record, each in its own process.

        Returns:
            The line.

        Examples:
            >>> scan = StageTiming(stage="scan", seconds=90)
            >>> call = LLMCall(agent="judge", model="m", prompt_tokens=900, cost_usd=0.5)
            >>> ExperimentCosts(stages=[scan], llm_calls=[call]).summary()
            '1.5 min (slowest: scan, 1.5 min) · 1 LLM call · 900 + 0 tokens · $0.50'
        """
        by_stage: dict[str, float] = {}
        for s in self.stages:
            by_stage[s.stage] = by_stage.get(s.stage, 0.0) + s.seconds
        parts = [f"{self.seconds / 60:.1f} min"]
        if by_stage:
            slowest = max(by_stage, key=by_stage.__getitem__)
            parts[0] += f" (slowest: {slowest}, {by_stage[slowest] / 60:.1f} min)"
        peak = max((s.peak_rss_mb for s in self.stages if s.peak_rss_mb), default=None)
        if peak:
            parts.append(f"peak {peak / 1024:.1f} GB RAM")
        if self.llm_calls:
            n = len(self.llm_calls)
            parts.append(f"{n} LLM call{'s' * (n != 1)}")
        prompt, completion = self.tokens()
        if prompt or completion:
            parts.append(f"{prompt:,} + {completion:,} tokens")
        if self.cost_usd is not None:
            parts.append(f"${self.cost_usd:.2f}")
        return " · ".join(parts)


def merge(*parts: ExperimentCosts | None) -> ExperimentCosts | None:
    """Join the costs of several commands of one experiment, or ``None`` when all are ``None``.

    Args:
        parts: Cost records from separate experiment commands, with None skipped.

    Returns:
        The joined costs, or ``None``.

    Examples:
        >>> scan = ExperimentCosts(stages=[StageTiming(stage="scan", seconds=90)])
        >>> merge(scan, None, scan).seconds
        180.0
        >>> merge(None, None) is None
        True
    """
    present = [p for p in parts if p is not None]
    if not present:
        return None
    return ExperimentCosts(
        stages=[s for p in present for s in p.stages],
        llm_calls=[c for p in present for c in p.llm_calls],
    )
