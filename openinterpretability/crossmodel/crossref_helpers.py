"""Private pole, alignment, cache, and HTTP fetch helpers for :mod:`.crossref`."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

from openinterpretability.core.runtime.cache_dirs import cache_root
from openinterpretability.core.schemas import AuditRecord, NeuronIdentifier


def _poles(records: Iterable[AuditRecord]) -> dict[str, tuple[NeuronIdentifier, Counter]]:
    """Each neuron pole in ``records``, with how often each model revision pinned it.

    Args:
        records: Audit records to scan for neuron pole identifiers.
    """
    poles: dict[str, tuple[NeuronIdentifier, Counter]] = {}
    for record in records:
        ident = record.submission.identifier
        if not isinstance(ident, NeuronIdentifier):
            continue
        prov = record.submission.provenance
        _, revisions = poles.setdefault(ident.slug, (ident, Counter()))
        revisions[prov.model_revision if prov else None] += 1
    return poles


def _todo(records: Iterable[AuditRecord], out: Path):
    """Return ``({(model, dictionary, layer): poles}, {model: revision})`` still to do.

    These are the pairs that ``out`` has no row for. A model is read at the revision that
    its records pin most often.

    Args:
        records: Audit records naming the neuron poles to cross-reference.
        out: Output JSONL path holding rows that already ran.
    """
    from openinterpretability.crossmodel import crossref

    done = {(r.slug, r.dictionary) for rows in crossref.load_rows(out).values() for r in rows}
    todo: dict[tuple[str, str, int], list[NeuronIdentifier]] = defaultdict(list)
    revisions: dict[str, Counter] = defaultdict(Counter)
    for slug, (ident, seen) in crossref._poles(records).items():
        revisions[ident.model_name].update(seen)
        for name in crossref.dictionaries_for(ident.model_name, ident.layer):
            if (slug, name) not in done:
                todo[(ident.model_name, name, ident.layer)].append(ident)
    return todo, {m: crossref._pinned(seen) for m, seen in revisions.items()}


def _pinned(revisions: Counter) -> str | None:
    """The revision most records pin; an unpinned record says nothing about which.

    Args:
        revisions: Counts of model revisions across a model's records.
    """
    pinned = Counter({r: n for r, n in revisions.items() if r is not None})
    return pinned.most_common()[0][0] if pinned else None


def _side(side):
    """Convert a harness alignment result into a rounded :class:`AlignmentSide`.

    Args:
        side: Harness alignment result with ``matches``, ``chance``, and ``percentile``.
    """
    from openinterpretability.crossmodel import crossref

    return crossref.AlignmentSide(
        matches=[
            crossref.LatentMatch(
                feature_idx=m.feature_idx, cosine=round(m.cosine, 4), channel=m.channel
            )
            for m in side.matches
        ],
        chance=round(side.chance, 4),
        percentile=round(side.percentile, 4),
    )


def _cache_path(url: str) -> Path | None:
    """Where the explanations fetched from ``url`` are kept; None if the cache is off.

    Args:
        url: Neuronpedia feature API URL for building the cache filename.
    """
    root = cache_root("OPENINTERPRETABILITY_NEURONPEDIA_CACHE", "neuronpedia")
    if root is None:
        return None
    return root / f"{url.split('/api/feature/', 1)[1]}.json"


def _get_json(url: str, *, timeout: float, retries: int, sleep: Callable, opener: Callable):
    """GET ``url`` as JSON. Wait and try again when the server says it is busy (429, 5xx).

    Return ``None`` if the request fails or the server stays busy.

    Args:
        url: HTTPS Neuronpedia API URL to fetch.
        timeout: Request timeout in seconds for each attempt.
        retries: Maximum number of retries on HTTP 429 or 5xx responses.
        sleep: Callable that waits between retry attempts.
        opener: URL opener callable that executes the request.
    """
    from openinterpretability.crossmodel import crossref

    # url is an https Neuronpedia endpoint from latent_url, never a file: URL.
    request = urllib.request.Request(url, headers={"User-Agent": crossref.user_agent()})  # noqa: S310
    for attempt in range(retries + 1):
        try:
            with opener(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as err:
            busy = err.code == 429 or err.code >= 500
            if not busy or attempt == retries:
                return None
            try:
                wait = float(err.headers.get("Retry-After"))
            except (TypeError, ValueError):
                wait = 2.0 * 2**attempt
            sleep(min(wait, crossref.MAX_WAIT))
        except (OSError, ValueError):
            return None
    return None
