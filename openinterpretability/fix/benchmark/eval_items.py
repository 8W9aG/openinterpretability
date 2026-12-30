"""Data records for evaluation-mode fixing."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProxyItem:
    """One proxy prompt for a failing evaluation item."""

    prompt: str
    answer: str
    wrong: str = ""
    route: tuple[str, ...] = ()
    kind: str = "failure"
    options: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalItem:
    """One question from a user-supplied evaluation file."""

    item_id: str
    prompt: str
    answer: str
    wrong: str = ""
    route: tuple[str, ...] = ()
    proxies: tuple[ProxyItem, ...] = ()
    direct_answer: bool | None = None
    subject_enriched: bool | None = None
    answer_in_logit_lens: bool | None = None
    traffic: float = 0.0
    options: tuple[str, ...] = ()


@dataclass(frozen=True)
class ItemScore:
    """Baseline or post-fix score of one evaluation item."""

    item_id: str
    right: bool
    borderline: bool
    margin: float
    predicted: str


@dataclass(frozen=True)
class EvalFamily:
    """One failure family grouped by route overlap, with its validated proxies."""

    family_id: str
    items: tuple[EvalItem, ...]
    fit_proxies: tuple[ProxyItem, ...]
    heldout_proxies: tuple[ProxyItem, ...]
    hard_negatives: tuple[ProxyItem, ...]
    route: tuple[str, ...]
    kind: str
    singleton: bool
    overfit: bool
    traffic: float
