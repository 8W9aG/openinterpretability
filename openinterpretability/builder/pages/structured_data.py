"""Schema.org ``Dataset`` blocks of the registry's pages, for dataset search (#6667).

The home page describes the whole registry, a model's page the records on that model, and an
experiment's page its one record. Neuron, layer, circuit and agent pages get none. They are
views of the same experiment records. Thousands of near-copies would add noise to a
dataset search. labinacan's ``structured_data`` writes the blocks and the home page's
``WebSite``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from labinacan.config import config
from labinacan.site.structured_data import DOI, SCHEMA, project_doi

from openinterpretability.builder.export.parquet_export import LATEST
from openinterpretability.core.licenses import DATA_LICENSE_URL

if TYPE_CHECKING:
    from openinterpretability.core.schemas import VerificationVerdict

HUB = "https://huggingface.co/{}"  # a model's page on the Hugging Face Hub
RAW = "https://raw.githubusercontent.com/{repo}/main/{path}"  # a file of the repo, as it is
KEYWORDS = ["mechanistic interpretability", "neurons", "language models"]


def _creator() -> dict[str, str]:
    """The project, as the creator of the records."""
    return {"@type": "Organization", "name": config().name, "url": config().site_url}


def _registry_download() -> dict[str, str]:
    """The whole registry as one Parquet file (``parquet_export.LATEST``)."""
    return {
        "@type": "DataDownload",
        "contentUrl": config().site_url + LATEST,
        "encodingFormat": "application/vnd.apache.parquet",
    }


def _dataset(name: str, description: str, url: str, **extra: Any) -> dict[str, Any]:
    """A ``Dataset`` with the fields that every one of them has.

    Args:
        name: Its name.
        description: What it holds, in at least 50 characters, as Google asks.
        url: The page that shows it.
        **extra: Its own fields, such as ``distribution``.

    Returns:
        The JSON-LD object, with its ``@context``.
    """
    return {
        "@context": SCHEMA,
        "@type": "Dataset",
        "name": name,
        "description": description,
        "url": url,
        "license": DATA_LICENSE_URL,
        "isAccessibleForFree": True,
        "creator": _creator(),
        "keywords": KEYWORDS,
        **extra,
    }


def registry_dataset(experiments: int, models: int) -> dict[str, Any]:
    """The home page's ``Dataset``: the whole registry.

    Args:
        experiments: The experiments in the registry.
        models: The models that they study.

    Returns:
        The JSON-LD object, with the concept DOI of the root ``CITATION.cff`` when it names one.

    Examples:
        >>> registry_dataset(3, 2)["description"].split(".")[0]
        '3 experiments on the neurons and attention heads of 2 open-weight models'
    """
    c = config()
    extra: dict[str, Any] = {"distribution": [_registry_download()]}
    if doi := project_doi():
        extra["identifier"] = DOI.format(doi)
    return _dataset(
        f"{c.name} registry",
        f"{experiments} experiments on the neurons and attention heads of {models} open-weight "
        "models. Each record holds a hypothesis about one unit, the adversarial probes that "
        "tested it and the verdict that their measured activations gave.",
        c.site_url,
        **extra,
    )


def model_dataset(name: str, experiments: int, url: str) -> dict[str, Any]:
    """A model page's ``Dataset``: the records on that model.

    Args:
        name: The model's Hugging Face name, such as ``openai-community/gpt2``.
        experiments: The experiments on it.
        url: The model's page.

    Returns:
        The JSON-LD object. Its download is the whole registry, which has a column for the
        model.

    Examples:
        >>> model_dataset("openai-community/gpt2", 5, "https://u/")["isBasedOn"]
        'https://huggingface.co/openai-community/gpt2'
    """
    return _dataset(
        f"{name}: {config().name} records",
        f"{experiments} experiments on the units of {name}. Each record holds a hypothesis "
        "about one unit, the adversarial probes that tested it and the measured verdict.",
        url,
        isBasedOn=HUB.format(name),
        distribution=[_registry_download()],
    )


def experiment_dataset(
    model: str, unit: str, ident: str, path: str, verdict: VerificationVerdict | None, url: str
) -> dict[str, Any]:
    """An experiment page's ``Dataset``: its one record.

    Args:
        model: The model's Hugging Face name.
        unit: The unit, such as ``L3/N949+``.
        ident: The experiment's id.
        path: The record's file in the repository, such as ``wiki/experiments/m/x.json``.
        verdict: The record's verdict, or None while it has none.
        url: The experiment's page.

    Returns:
        The JSON-LD object. ``dateCreated`` is the verdict's time, when it has one.

    Examples:
        >>> d = experiment_dataset("m/x", "L0/N1+", "id", "wiki/x.json", None, "https://u/")
        >>> d["description"].endswith("no verdict yet."), "dateCreated" in d
        (True, False)
    """
    c = config()
    # A record waits for its verdict until the review runs, so it has no status or date yet.
    outcome = f"its verdict, {verdict.status}" if verdict else "no verdict yet"
    extra: dict[str, Any] = {}
    if verdict is not None:
        extra["dateCreated"] = verdict.timestamp.isoformat()
    return _dataset(
        f"{model} {unit} · {ident}",
        f"One {c.name} experiment on unit {unit} of {model}: its hypothesis, the adversarial "
        f"probes that tested it and {outcome}.",
        url,
        isBasedOn=HUB.format(model),
        isPartOf={"@type": "Dataset", "name": f"{c.name} registry", "url": c.site_url},
        # The record's file as it is, not GitHub's page that shows it.
        distribution=[
            {
                "@type": "DataDownload",
                "contentUrl": RAW.format(repo=c.repo, path=path),
                "encodingFormat": "application/json",
            }
        ],
        **extra,
    )
