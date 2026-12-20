"""Patch unit summaries: the heads and neurons that a patch's weight edits change (#15079).

A weight edit names a whole matrix, such as ``blocks.4.mlp.W_out``. Only its tensors say
which heads or neurons of that matrix it changes. The site build must not download tensors.
So the units are found once, when the patch is sealed (:mod:`openinterpretability.patches.units`),
and ``wiki/patch-units/<model slug>/<patch id>.json`` keeps them. The summary covers every
op that applying the patch installs, so it includes the ops of the patch's ancestors.

An edited unit is not a footprint unit. A footprint unit is one whose activation moves when
the patch is on (``open-interpretability interference``). Here a unit's own weights change.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

PATCH_UNITS_WIKI = "patch-units"  # the folder under the wiki
NEURON_SHARE = 0.5  # a neuron is listed from this share of the largest change in its op


class ChangedUnit(BaseModel):
    """One head or neuron, and the size of the change to its weights."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    size: float = Field(gt=0)  # the norm of the change to the unit's weights


class OpUnits(BaseModel):
    """The units that one weight op changes.

    ``changed`` lists each head whose weights change at all. A dense edit moves every neuron
    a little, so for neurons it lists those with at least :data:`NEURON_SHARE` of the
    largest change. ``touched`` always counts every unit that changes at all.
    """

    model_config = ConfigDict(extra="forbid")

    op: str  # the op's full reference, "<patch id>:<op id>"
    unit: Literal["head", "neuron"]
    total: int  # the units of the edited matrix
    touched: int  # the units whose weights change at all
    changed: list[ChangedUnit]  # largest change first


class PatchUnits(BaseModel):
    """The summary of one patch, with the size of its base model."""

    model_config = ConfigDict(extra="forbid")

    patch: str  # the patch's id
    layers: int = Field(gt=0)
    heads: int = Field(gt=0)  # of each layer
    neurons: int = Field(gt=0)  # of each layer
    ops: list[OpUnits] = Field(default_factory=list)
    kind: Literal["patch-units"] = "patch-units"

    def by_op(self) -> dict[str, OpUnits]:
        """The units of each weight op, by the op's full reference.

        Returns:
            The entries of :attr:`ops`, keyed by :attr:`OpUnits.op`.

        Examples:
            >>> PatchUnits(patch="a", layers=1, heads=1, neurons=4).by_op()
            {}
        """
        return {entry.op: entry for entry in self.ops}


def units_path(wiki_dir: Path | str, slug: str, patch_id: str) -> Path:
    """Where the summary of a patch is.

    Args:
        wiki_dir: Root wiki directory.
        slug: The base model's folder name.
        patch_id: The patch's id.

    Returns:
        ``patch-units/<slug>/<patch id>.json`` under ``wiki_dir``.

    Examples:
        >>> units_path("wiki", "org--m", "abc").as_posix()
        'wiki/patch-units/org--m/abc.json'
    """
    return Path(wiki_dir) / PATCH_UNITS_WIKI / slug / f"{patch_id}.json"


def read_units(wiki_dir: Path | str, slug: str, patch_id: str) -> PatchUnits | None:
    """The stored summary of a patch, or None when there is none that is valid.

    Args:
        wiki_dir: Root wiki directory.
        slug: The base model's folder name.
        patch_id: The patch's id.

    Returns:
        The summary, or None. ``open-interpretability check`` reports a bad one.

    Examples:
        >>> read_units("no-such-wiki", "org--m", "abc") is None
        True
    """
    path = units_path(wiki_dir, slug, patch_id)
    try:
        return PatchUnits.model_validate_json(path.read_bytes())
    except (FileNotFoundError, ValidationError):
        return None
