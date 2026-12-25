"""What ``reproduce`` needs to measure an explanation again (issue #4793).

Split from :mod:`openinterpretability.core.records.explanation_records`, which re-exports it.
"""

from __future__ import annotations

from pydantic import Field

from openinterpretability.core.corpora import CorpusSource
from openinterpretability.core.runtime.run_environment import RunEnvironment
from openinterpretability.core.strict import StrictModel


class ExplanationInputs(StrictModel):
    """What ``reproduce`` needs to measure the explanation again, with no registry (#4793).

    The registry changes after a record is written. So the record keeps the unit sets as
    they stood, and the means' corpus and budget, which the attribution is measured against.
    """

    environment: RunEnvironment  # the device, dtype and model revision it was measured with
    token_id: int  # the answer's token id
    means_corpus_sha256: str  # the corpus of the means (explain.unit_means)
    means_corpus_source: CorpusSource | None = None  # how to build that corpus again
    means_tokens: int  # the corpus tokens that the means read
    means_window: int  # explain.WINDOW when it was written
    means_version: int  # explain.MEANS_VERSION when it was written
    top: int  # the top units listed (explain --top)
    edges: int  # the top units whose incoming paths are traced (explain --edges)
    explained: list[str]  # every explained unit's label, in attribution order
    blocked: list[str] = Field(default_factory=list)  # every blocked unit's label
    random_seed: int = 0  # the random baseline's seed (explain_coverage.prompt_coverage)
    random_draws: int = 4  # and its number of draws
    # Dtype of the attribution graph (explain.Graph). None in records before #9162, which ran
    # in the runner's dtype.
    attribution_dtype: str | None = None
    registry_commit: str | None = None  # the commit checked out at writing (#13678), or None
