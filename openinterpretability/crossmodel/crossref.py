"""Cross-reference neuron poles with published dictionaries (`open-interpretability crossref`).

This takes every neuron pole in the archive whose model has a dictionary preset for its
layer. It finds the latents whose decoder aligns with the pole's write, and whose encoder
aligns with its read (:mod:`openinterpretability.harness.crossref`). Rows go to
``docs/analyses/dictionary-alignment.jsonl``, one per pole and dictionary.

A row names only the dictionary and each latent's index. A latent's description is with
the dictionary's host, or in this registry if the latent was audited here. The host is
Neuronpedia, where :attr:`DictionarySpec.neuronpedia` says it has them. The description
is looked up when shown, and kept on disk so that each latent is fetched only once
(``$OPENINTERPRETABILITY_NEURONPEDIA_CACHE``, ``off`` to turn it off). A description from
Neuronpedia is credited to it and to the model that wrote it.

Agreement between a pole's explanation and an aligned latent's is supporting evidence.
Disagreement is something for the reviewer to probe (`open-interpretability review
--dictionary-latents`). Neither is gated.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path

from openinterpretability import DISTRIBUTION
from openinterpretability.core.fence import fence
from openinterpretability.core.schemas import AuditRecord
from openinterpretability.core.strict import StrictModel
from openinterpretability.crossmodel.alignment_rows import (  # noqa: F401  (re-exported)
    DEFAULT_PATH,
    AlignmentRow,
    AlignmentSide,
    LatentMatch,
    layer_of,
    load_rows,
    sort_rows,
)
from openinterpretability.crossmodel.crossref_helpers import (  # noqa: F401
    _cache_path,
    _get_json,
    _pinned,
    _poles,
    _side,
    _todo,
)

NEURONPEDIA = "https://www.neuronpedia.org"
MAX_WAIT = 60.0  # seconds: the longest wait before asking Neuronpedia again


def dictionaries_for(model_name: str, layer: int) -> list[str]:
    """The dictionary presets that cover ``layer`` of ``model_name``, sorted by name.

    Args:
        model_name: Model name to match against dictionary presets.
        layer: Layer index that each returned dictionary covers.

    Returns:
        The names.

    Examples:
        >>> dictionaries_for("no/such-model", 0)
        []
    """
    from openinterpretability.harness.dictionaries import DICTIONARIES

    return sorted(
        name
        for name, spec in DICTIONARIES.items()
        if spec.model_name == model_name and layer in spec.layers
    )


def crossref(
    records: Iterable[AuditRecord],
    load_runner: Callable[[str, str | None], object],
    out: Path,
    *,
    k: int = 5,
    echo: Callable[[str], None] = print,
) -> int:
    """Append a row to ``out`` for each pole and covering dictionary without one yet.

    Loads each model once. Returns how many rows it wrote.

    Args:
        records: Audit records naming the neuron poles to cross-reference.
        load_runner: Callable ``(model_name, revision) -> runner`` that loads each model.
        out: Output JSONL path where new :class:`AlignmentRow` records append.
        k: Number of top aligned latents to keep per side.
        echo: Callable that logs progress and skip messages.

    Returns:
        The number of rows.
    """
    from openinterpretability.core.exceptions import ArchitectureNotSupportedError
    from openinterpretability.harness.crossref import align_layer
    from openinterpretability.harness.dictionaries import dictionary_spec

    todo, revisions = _todo(records, out)
    out.parent.mkdir(parents=True, exist_ok=True)
    wrote, runner, loaded = 0, None, None
    for model_name, name, layer in sorted(todo):
        if loaded != model_name:
            runner, loaded = load_runner(model_name, revisions[model_name]), model_name
        spec, idents = dictionary_spec(name), todo[(model_name, name, layer)]
        try:
            found = align_layer(runner, spec, layer, [(i.neuron_idx, i.pole) for i in idents], k=k)
        except ArchitectureNotSupportedError as exc:
            echo(f"skip {name} L{layer}: {exc}")
            continue
        with out.open("a") as f:
            for ident in idents:
                write, read = found[(ident.neuron_idx, ident.pole)]
                row = AlignmentRow(
                    slug=ident.slug,
                    dictionary=name,
                    repo=spec.repo,
                    revision=spec.revision,
                    path=spec.file(layer),
                    model_revision=revisions[model_name],
                    writes=_side(write),
                    reads=_side(read) if read is not None else None,
                )
                f.write(row.model_dump_json() + "\n")
        wrote += len(idents)
        echo(f"{name} L{layer}: {len(idents)} poles")
    return wrote


def neuronpedia_url(row: AlignmentRow, feature_idx: int, *, api: bool = False) -> str | None:
    """The latent's Neuronpedia page (or API endpoint), where Neuronpedia hosts it.

    Args:
        row: Alignment row naming the dictionary and pole layer.
        feature_idx: Latent index within the dictionary.
        api: When True, return the API endpoint URL instead of the web page URL.

    Returns:
        The URL, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> row = SimpleNamespace(slug="m/L3/N7-positive", dictionary="d")
        >>> neuronpedia_url(row, 5) is None  # no preset has this name
        True
    """
    return latent_url(row.dictionary, layer_of(row), feature_idx, api=api)


def latent_url(dictionary: str, layer: int, feature_idx: int, *, api: bool = False) -> str | None:
    """The Neuronpedia page (or API endpoint) of a latent of a dictionary preset.

    ``None`` where Neuronpedia does not host that dictionary at ``layer``.

    Args:
        dictionary: Dictionary preset name in ``DICTIONARIES``.
        layer: Layer index of the latent.
        feature_idx: Latent index within the dictionary.
        api: When True, return the API endpoint URL instead of the web page URL.

    Returns:
        The URL, or ``None``.

    Examples:
        >>> latent_url("no-such-dictionary", 0, 5) is None
        True
    """
    from openinterpretability.harness.dictionaries import DICTIONARIES

    spec = DICTIONARIES.get(dictionary)
    source = spec and spec.neuronpedia_source(layer)
    if not source:
        return None
    return f"{NEURONPEDIA}{'/api/feature' if api else ''}/{source}/{feature_idx}"


class Explanation(StrictModel):
    """One Neuronpedia explanation of a latent, with who wrote it.

    ``explainer`` is the model that wrote it (e.g., ``gpt-4-turbo``), or ``"human"``.
    The author's account is not kept.
    """

    description: str
    explainer: str


def user_agent() -> str:
    """The User-Agent for requests to Neuronpedia: this package, its version and its repo.

    Returns:
        The header's value.

    Examples:
        >>> user_agent().split("/")[0]
        'openinterpretability'
    """
    from importlib.metadata import PackageNotFoundError, metadata

    from openinterpretability import __version__

    try:
        urls = metadata(DISTRIBUTION).get_all("Project-URL") or []
    except PackageNotFoundError:
        urls = []
    repo = next(
        (u.removeprefix("Repository, ") for u in urls if u.startswith("Repository, ")), None
    )
    return f"openinterpretability/{__version__}" + (f" (+{repo})" if repo else "")


def neuronpedia_explanations(
    row: AlignmentRow,
    feature_idx: int,
    timeout: float = 20,
    **kwargs,
) -> list[Explanation] | None:
    """Return the Neuronpedia explanations of latent ``feature_idx`` aligned in ``row``.

    Args:
        row: Alignment row naming the dictionary and pole layer.
        feature_idx: Latent index within the dictionary.
        timeout: Request timeout in seconds.
        **kwargs: Extra keyword arguments forwarded to :func:`latent_explanations`.

    Returns:
        The explanations, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> row = SimpleNamespace(slug="m/L3/N7-positive", dictionary="d")
        >>> neuronpedia_explanations(row, 5) is None  # no preset has this name
        True
    """
    return latent_explanations(row.dictionary, layer_of(row), feature_idx, timeout, **kwargs)


def latent_explanations(
    dictionary: str,
    layer: int,
    feature_idx: int,
    timeout: float = 20,
    *,
    retries: int = 3,
    sleep: Callable = time.sleep,
    opener: Callable = urllib.request.urlopen,  # noqa: S310  (opens NEURONPEDIA's https URLs)
) -> list[Explanation] | None:
    """Return the latent's Neuronpedia explanations, kept on disk after the first fetch.

    A latent is fetched once: later calls read the cache, also when it has no
    explanations. ``None`` if Neuronpedia does not host the latent or the request fails;
    a failure is not cached.

    Args:
        dictionary: Dictionary preset name in ``DICTIONARIES``.
        layer: Layer index of the latent.
        feature_idx: Latent index within the dictionary.
        timeout: Request timeout in seconds.
        retries: Maximum number of retries on HTTP 429 or 5xx responses.
        sleep: Callable that waits between retry attempts.
        opener: URL opener callable that executes the request.

    Returns:
        The explanations, or ``None``.

    Examples:
        >>> latent_explanations("no-such-dictionary", 0, 5) is None
        True
    """
    url = latent_url(dictionary, layer, feature_idx, api=True)
    if url is None:
        return None
    path = _cache_path(url)
    if path is not None and path.exists():
        return [Explanation.model_validate(e) for e in json.loads(path.read_text())]
    data = _get_json(url, timeout=timeout, retries=retries, sleep=sleep, opener=opener)
    if not isinstance(data, dict):
        return None
    found = [
        Explanation(
            description=text,
            explainer=e.get("explanationModelName")
            or ("human" if e.get("typeName") == "human" else "unknown"),
        )
        for e in data.get("explanations") or []
        if (text := (e.get("description") or "").strip())
    ]
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.part")  # reviews can run side by side
        partial.write_text(json.dumps([e.model_dump() for e in found]))
        partial.replace(path)
    return found


def neuronpedia_description(row: AlignmentRow, feature_idx: int, **kwargs) -> Explanation | None:
    """Return the latent's first machine-written Neuronpedia explanation, else its first.

    ``None`` if it has none or the request fails.

    Args:
        row: Alignment row naming the dictionary and pole layer.
        feature_idx: Latent index within the dictionary.
        **kwargs: Extra keyword arguments forwarded to :func:`neuronpedia_explanations`.

    Returns:
        The explanation, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> row = SimpleNamespace(slug="m/L3/N7-positive", dictionary="d")
        >>> neuronpedia_description(row, 5) is None  # no preset has this name
        True
    """
    found = neuronpedia_explanations(row, feature_idx, **kwargs) or []
    return machine_explanation(found) or next(iter(found), None)


def machine_explanation(found: Iterable[Explanation] | None) -> Explanation | None:
    """The first machine-written explanation of ``found``; ``None`` if there is none.

    Args:
        found: Explanations to search for a non-human explainer, or ``None``.

    Returns:
        The explanation, or ``None``.

    Examples:
        >>> human = Explanation(description="months", explainer="human")
        >>> model = Explanation(description="May", explainer="gpt-4")
        >>> machine_explanation([human, model]).explainer
        'gpt-4'
        >>> machine_explanation([human]) is None
        True
    """
    return next((e for e in found or [] if e.explainer != "human"), None)


def feature_slug(row: AlignmentRow, feature_idx: int) -> str:
    """The slug the latent would have in this registry, if audited here.

    Args:
        row: Alignment row naming the model slug, layer, and dictionary.
        feature_idx: Latent index within the dictionary.

    Returns:
        The slug.

    Examples:
        >>> from types import SimpleNamespace
        >>> row = SimpleNamespace(slug="m/L3/N7-positive", dictionary="d")
        >>> feature_slug(row, 5)
        'm/L3/d/F5'
    """
    model_slug = row.slug.split("/L")[0]
    return f"{model_slug}/L{layer_of(row)}/{row.dictionary}/F{feature_idx}"


def describe(
    rows: Iterable[AlignmentRow],
    registry: dict[str, str] | None = None,
    *,
    fetch: Callable = neuronpedia_description,
    min_percentile: float = 0.0,
) -> list[dict]:
    """Return each aligned latent of ``rows`` with its description.

    The description is the registry's explanation, where the latent was audited here
    (``registry`` maps feature slugs to it). Otherwise it is what ``fetch`` returns.
    ``source`` says where it came from. That is "this registry", or Neuronpedia and the
    model that wrote it.

    Args:
        rows: Alignment rows whose aligned latents to describe.
        registry: Optional mapping from feature slugs to explanations audited in this registry.
        fetch: Callable ``(row, feature_idx) -> Explanation | None`` for uncached latents.
        min_percentile: Minimum alignment percentile required to include a side's matches.

    Returns:
        One dictionary for each latent: its row, side, match, description and source.

    Examples:
        >>> match = LatentMatch(feature_idx=5, cosine=0.5)
        >>> side = AlignmentSide(matches=[match], chance=0.1, percentile=0.9)
        >>> row = AlignmentRow(slug="m/L3/N7-positive", dictionary="d", repo="r", revision="v",
        ...                    path="p", model_revision=None, writes=side)
        >>> found = describe([row], {"m/L3/d/F5": "Fires on months."})
        >>> found[0]["description"], found[0]["source"]
        ('Fires on months.', 'this registry')
    """
    registry = registry or {}
    out = []
    for row in rows:
        for side_name in ("writes", "reads"):
            side = getattr(row, side_name)
            if side is None or side.percentile < min_percentile:
                continue
            for m in side.matches:
                if abs(m.cosine) <= side.chance:
                    continue
                slug = feature_slug(row, m.feature_idx)
                text, source = registry.get(slug), "this registry"
                if text is None:
                    found = fetch(row, m.feature_idx)
                    text = found and found.description
                    source = found and f"Neuronpedia, {found.explainer}"
                out.append(
                    {
                        "row": row,
                        "side": side_name,
                        "match": m,
                        "description": text,
                        "source": source if text else None,
                    }
                )
    return out


def registry_explanations(records: Iterable[AuditRecord]) -> dict[str, str]:
    """The newest explanation of every dictionary latent audited here, by slug.

    Args:
        records: Audit records to scan for verified dictionary-feature explanations.

    Returns:
        Each explanation, keyed by its latent's slug.

    Examples:
        >>> from types import SimpleNamespace
        >>> from datetime import date
        >>> ident = SimpleNamespace(kind="dictionary_feature", slug="m/L3/d/F5")
        >>> record = SimpleNamespace(
        ...     submission=SimpleNamespace(identifier=ident, natural_language_explanation="May."),
        ...     verdict=SimpleNamespace(timestamp=date(2026, 1, 2)))
        >>> registry_explanations([record])
        {'m/L3/d/F5': 'May.'}
    """
    newest: dict[str, AuditRecord] = {}
    for record in records:
        ident = record.submission.identifier
        if ident.kind != "dictionary_feature" or record.verdict is None:
            continue
        old = newest.get(ident.slug)
        if old is None or record.verdict.timestamp > old.verdict.timestamp:
            newest[ident.slug] = record
    return {s: r.submission.natural_language_explanation for s, r in newest.items()}


def format_for_reviewer(described: list[dict]) -> str:
    """Return aligned latents for the reviewer's prompt.

    They say what published dictionaries think a latent with this pole's weights does.
    Only latents above chance are listed.

    Args:
        described: Latent description dictionaries returned by :func:`describe`.

    Returns:
        The text, or an empty string when no latent has a description.

    Examples:
        >>> match = LatentMatch(feature_idx=5, cosine=0.5)
        >>> side = AlignmentSide(matches=[match], chance=0.1, percentile=0.9)
        >>> row = AlignmentRow(slug="m/L3/N7-positive", dictionary="d", repo="r", revision="v",
        ...                    path="p", model_revision=None, writes=side)
        >>> text = format_for_reviewer(describe([row], {"m/L3/d/F5": "Fires on months."}))
        >>> "latent 5 writes along this pole (cosine +0.50; chance 0.10)" in text
        True
    """
    lines = []
    for d in described:
        if not d["description"]:
            continue
        row, m = d["row"], d["match"]
        what = "writes" if d["side"] == "writes" else f"reads (via {m.channel})"
        lines.append(
            f"- {row.dictionary} latent {m.feature_idx} {what} along this pole "
            f"(cosine {m.cosine:+.2f}; chance {getattr(row, d['side']).chance:.2f}): "
            f"{d['description']} [{d['source']}]"
        )
    if not lines:
        return ""
    return (
        "Sparse-dictionary latents whose weights align with this pole's, and what their "
        "authors' descriptions say they do. They are not measurements of this pole. Where "
        "a description disagrees with the hypothesis, write probes that tell them apart; "
        "where it agrees, the hypothesis may still be too broad or too narrow.\n"
        + fence("\n".join(lines))
        + "\n"
    )
