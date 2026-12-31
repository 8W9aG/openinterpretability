"""The sealed patches as the patch pages read them (#15079, ``builder/pages/patch_pages.py``)."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from openinterpretability.builder.hrefs import patch_href
from openinterpretability.builder.registry.record_text import scalars_of, signature_of, signers_of
from openinterpretability.core.analysis.patch_units import PatchUnits, read_units
from openinterpretability.core.records.explanation_records import MODEL_NAME
from openinterpretability.patches.schema import Patch, PatchError, read_patch
from openinterpretability.patches.store import model_slug, patches_dir


@dataclass
class PatchView:
    """One sealed patch, with its source, its signature and its stored units."""

    patch: Patch
    source: str  # its path in the repository, for the source link
    signature: str = "Unsigned"
    units: PatchUnits | None = None

    @property
    def slug(self) -> str:
        """The folder of the base model.

        Examples:
            >>> PatchView(Patch(base="org/m@r"), "s").slug
            'org--m'
        """
        return model_slug(self.patch.base)

    @property
    def href(self) -> str:
        """Its page.

        Examples:
            >>> PatchView(Patch(base="org/m@r", id="abc"), "s").href
            'patches/org--m/abc.html'
        """
        return patch_href(self.slug, self.patch.id)

    @property
    def short(self) -> str:
        """The first 12 characters of the id, as the commands accept it.

        Examples:
            >>> PatchView(Patch(base="org/m@r", id="a" * 64), "s").short
            'aaaaaaaaaaaa'
        """
        return self.patch.id[:12]

    @property
    def model(self) -> str:
        """The base model's name.

        Examples:
            >>> PatchView(Patch(base="org/m@r"), "s").model
            'org/m'
        """
        return self.patch.base.partition("@")[0]

    @property
    def revision(self) -> str:
        """The base model's revision.

        Examples:
            >>> PatchView(Patch(base="org/m@r"), "s").revision
            'r'
        """
        return self.patch.base.partition("@")[2]

    @property
    def arm(self) -> str | None:
        """The fix setting that made the patch, or None when the record has none.

        Examples:
            >>> PatchView(Patch(base="m@r", message={"arm": "B-r1"}), "s").arm
            'B-r1'
        """
        return self.patch.message.get("arm")

    @property
    def settings(self) -> list[tuple[str, object]]:
        """The method's settings in the record, with the number of prompts it trained on.

        Examples:
            >>> m = {"settings": {"rank": 1}, "train": ["a", "b"]}
            >>> PatchView(Patch(base="m@r", message=m), "s").settings
            [('rank', 1), ('training prompts', 2)]
        """
        message = self.patch.message
        found = scalars_of(message.get("settings"))
        train = message.get("train")
        return [*found, ("training prompts", len(train))] if train else found

    @property
    def scalars(self) -> list[tuple[str, object]]:
        """The plain values of its interference summary, as a fix's page shows them.

        Examples:
            >>> e = {"interference": {"footprint": 3, "flipped": []}}
            >>> PatchView(Patch(base="m@r", evidence=e), "s").scalars
            [('footprint', 3)]
        """
        return scalars_of(self.patch.evidence.get("interference"))


def _read_site_patch(path: Path) -> Patch:
    """Read one patch record and verify that its base model matches ``MODEL_NAME``.

    Args:
        path: Path to the patch JSON file.

    Returns:
        Validated :class:`Patch`.

    Raises:
        PatchError: When the file is not a valid patch or its base model name is invalid.
    """
    # Python reads UTF-8 by default on every platform here (PEP 538, 540).
    patch = read_patch(path.read_text(encoding="utf-8"))  # pragma: no mutate, equivalent
    model = patch.base.partition("@")[0]
    if not re.match(MODEL_NAME, model):
        raise PatchError(f"base model {model!r} is not a valid model name")
    return patch


def load_patches(wiki_dir: Path) -> list[PatchView]:
    """Every sealed patch, by base model and then by id; none without ``wiki/patches/``.

    A record that can't be read is left out with a warning, so one bad file can't stop the
    build. ``open-interpretability check`` rejects it.

    Args:
        wiki_dir: Root wiki directory that holds ``patches/``.

    Returns:
        One view for each valid record.

    Examples:
        >>> load_patches(Path("no-such-wiki"))
        []
    """
    from labinacan.site.pii import scrub

    signers = signers_of(wiki_dir.parent / ".github" / "allowed_signers")
    views = []
    for path in sorted(patches_dir(wiki_dir).glob("*/*.json")):
        try:
            patch = _read_site_patch(path)
        except PatchError as exc:
            print(f"warning: skipping an invalid patch: {path}: {exc}", file=sys.stderr)
            continue
        # The ops hold hashes and numbers. Only the free text can hold personal data.
        shown = patch.model_copy(
            update={
                "message": scrub(patch.message),
                "evidence": scrub(patch.evidence),
                "provenance": scrub(patch.provenance),
            }
        )
        source = path.relative_to(wiki_dir.parent).as_posix()
        views.append(PatchView(shown, source, signature_of(path, signers),
                               read_units(wiki_dir, path.parent.name, patch.id)))  # fmt: skip
    return views
