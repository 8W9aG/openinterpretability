"""Patch pages: one page for each sealed patch, and an index by base model (#15079).

A patch is a record of its own (:mod:`openinterpretability.patches.schema`), in
``wiki/patches/<model slug>/<patch id>.json``. ``open-interpretability build`` writes
``patches/index.html`` and ``patches/<model slug>/<patch id>.html``. A patch's page shows
what it builds on, what it changes in the model as a diagram and as a table, the summary of
its interference report, the fixes that chose it, and how to use it.

**Lineage.** Only ``parents`` in the record is a recorded parent. The stacks sealed before
#15079 have no parents, although each of them is a first patch with more operations. For those the
page shows *Built from*, which it works out from the record's ``message.stack`` and the equal
operations of another sealed patch. It says so, and never calls it a parent.

The build reads the patch records and their stored unit summaries. It downloads no tensor.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from openinterpretability.builder.fix_pages import (
    Choice,
    FixView,
    scalars_of,
    signature_of,
    signers_of,
)
from openinterpretability.builder.hrefs import head_href, neuron_href, patch_href
from openinterpretability.builder.patch_changes import (
    Change,
    Scope,
    before_of,
    own_changes,
    tally,
    total_changes,
)
from openinterpretability.builder.patch_diagram import drawing
from openinterpretability.core.patch_units import NEURON_SHARE, PatchUnits, read_units
from openinterpretability.patches.schema import Op, Patch, PatchError, read_patch
from openinterpretability.patches.store import model_slug, patches_dir

PATCHES_INDEX = "patches/index.html"
LISTED_UNITS = 8  # a change with more units folds the list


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
            patch = read_patch(path.read_text(encoding="utf-8"))
        except PatchError as exc:
            print(f"warning: skipping an invalid patch: {path}: {exc}", file=sys.stderr)
            continue
        # The ops hold hashes and numbers. Only the free text can hold personal data.
        shown = patch.model_copy(update={"message": scrub(patch.message),
                                         "provenance": scrub(patch.provenance)})  # fmt: skip
        source = path.relative_to(wiki_dir.parent).as_posix()
        views.append(PatchView(shown, source, signature_of(path, signers),
                               read_units(wiki_dir, path.parent.name, patch.id)))  # fmt: skip
    return views


@dataclass(frozen=True)
class Part:
    """One part of a stack that recorded no parent, and the sealed patch equal to it."""

    arm: str
    view: PatchView | None  # None when the part was never sealed on its own


@dataclass(frozen=True)
class Use:
    """A fix with a version that chose the patch."""

    fix: FixView
    choice: Choice
    latest: bool  # the fix's newest version chose it


@dataclass
class Section:
    """One set of changes, with its title, its diagram and its table's rows."""

    key: str
    title: str
    changes: list[Change]
    diagram: dict
    note: str = ""

    @property
    def tally(self) -> str:
        """The number of changes of each kind, in words.

        Examples:
            >>> Section("own", "t", [], {}).tally
            'no change'
        """
        return tally(self.changes)


@dataclass
class PatchSet:
    """The site's patches, with the links between them and to the fixes."""

    views: Sequence[PatchView] = ()
    fixes: Sequence[FixView] = ()
    studied: Collection[str] = ()  # the unit pages that the build writes
    layers: Mapping[str, int] = field(default_factory=dict)  # by model, from the models' configs

    def __post_init__(self) -> None:
        """Index the views by patch id."""
        self.by_id = {v.patch.id: v for v in self.views}

    def lookup(self, patch_id: str) -> Patch:
        """The patch of an id.

        Args:
            patch_id: The patch's full id.

        Returns:
            The patch.

        Raises:
            KeyError: When the site has no such patch.

        Examples:
            >>> p = Patch(base="m@r").sealed()
            >>> PatchSet([PatchView(p, "s")]).lookup(p.id) is p
            True
        """
        return self.by_id[patch_id].patch

    def href(self, patch_id: str | None) -> str | None:
        """The page of a patch, or None when the site has no such patch.

        Args:
            patch_id: The patch's full id, or None.

        Returns:
            The page's path from the site's root, or None.

        Examples:
            >>> PatchSet().href("abc")
        """
        return self.by_id[patch_id].href if patch_id in self.by_id else None

    @staticmethod
    def parent_name(index: int) -> str:
        """The short name of one parent of a merge, in its diagram, its table and its list.

        Args:
            index: The parent's place in the record.

        Returns:
            The name.

        Examples:
            >>> PatchSet.parent_name(1)
            'parent B'
        """
        return f"parent {chr(ord('A') + index)}"

    def by_model(self) -> dict[str, list[PatchView]]:
        """The patches of each base model, by the model's name.

        Returns:
            The views by model.

        Examples:
            >>> list(PatchSet([PatchView(Patch(base="org/m@r"), "s")]).by_model())
            ['org/m']
        """
        groups: dict[str, list[PatchView]] = {}
        for view in self.views:
            groups.setdefault(view.model, []).append(view)
        return groups

    def children(self, view: PatchView) -> list[PatchView]:
        """The patches that record this one as a parent.

        Args:
            view: The patch.

        Returns:
            Its children.

        Examples:
            >>> a = Patch(base="m@r").sealed()
            >>> b = Patch(base="m@r", parents=[a.id]).sealed()
            >>> views = [PatchView(a, "a"), PatchView(b, "b")]
            >>> [c.source for c in PatchSet(views).children(views[0])]
            ['b']
        """
        return [v for v in self.views if view.patch.id in v.patch.parents]

    def built_from(self, view: PatchView) -> list[Part]:
        """The parts of a stack that recorded no parent, worked out from its operations.

        A part is a sealed patch only when that patch has the part's name as its arm, the same
        base, and operations that the stack holds unchanged and in a row.

        Args:
            view: The patch.

        Returns:
            One part for each name in ``message.stack``. Empty for a patch with parents, and
            for a patch that is not a stack.

        Examples:
            >>> PatchSet().built_from(PatchView(Patch(base="m@r"), "s"))
            []
        """
        stack = view.patch.message.get("stack") or []
        if view.patch.parents:
            return []
        parts = []
        for name in stack:
            arm = str(name).removesuffix(".json")
            same = (v for v in self.views if v is not view and v.arm == arm
                    and v.patch.base == view.patch.base
                    and _holds(view.patch.ops, v.patch.ops))  # fmt: skip
            parts.append(Part(arm, next(same, None)))
        return parts

    def same_ops(self, view: PatchView) -> list[PatchView]:
        """The other records of the same change: equal base, parents and operations.

        Args:
            view: The patch.

        Returns:
            The other records, which differ only in their message, evidence or provenance.

        Examples:
            >>> a, b = (Patch(base="m@r", message={"n": n}).sealed() for n in (1, 2))
            >>> views = [PatchView(a, "a"), PatchView(b, "b")]
            >>> [v.source for v in PatchSet(views).same_ops(views[0])]
            ['b']
        """
        p = view.patch
        return [v for v in self.views if v is not view and v.patch.base == p.base
                and v.patch.parents == p.parents and v.patch.ops == p.ops]  # fmt: skip

    def uses(self, view: PatchView) -> list[Use]:
        """The fixes with a version that chose the patch, each with its newest such version.

        Args:
            view: The patch.

        Returns:
            One use for each fix.

        Examples:
            >>> PatchSet().uses(PatchView(Patch(base="m@r"), "s"))
            []
        """
        found = []
        for fix in self.fixes:
            choice = next((c for c in fix.choices if c.patch_id == view.patch.id), None)
            if choice is not None:
                chosen = fix.record.chosen
                latest = chosen is not None and chosen.patch_id == view.patch.id
                found.append(Use(fix, choice, latest))
        return found

    def sections(self, view: PatchView) -> list[Section]:
        """The changes to show: from the parent and from the base, or only from the base.

        Args:
            view: The patch.

        Returns:
            One section for a root or a merge, and two for a patch with one parent. When the
            history can't be replayed, one section with the patch's own operations and a note.

        Examples:
            >>> p = Patch(base="m@r").sealed()
            >>> sites = PatchSet([PatchView(p, "s")])
            >>> [s.title for s in sites.sections(sites.views[0])]
            ['What the patch changes']
        """
        patch, scope = view.patch, Scope(view.units.by_op() if view.units else {}, self._unit(view))
        names = {p: self.parent_name(i) for i, p in enumerate(patch.parents)}
        try:
            before = before_of(patch, self.lookup)
            total = total_changes(patch, self.lookup, scope)
        except (KeyError, PatchError):
            note = ("An earlier patch of this one's history can't be read. So this shows only the "
                    "operations of this patch.")  # fmt: skip
            own = own_changes(patch, {}, scope)
            return [self._section(view, "own", "The operations of this patch", own, names, note)]
        if not patch.parents:
            return [self._section(view, "total", "What the patch changes", total, names)]
        if len(patch.parents) > 1:
            title = "The total change from the base model, with the parent of each change"
            return [self._section(view, "total", title, total, names)]
        own = own_changes(patch, before, scope)
        return [self._section(view, "own", "The change from the parent patch", own, names),
                self._section(view, "total", "The total change from the base model", total,
                              names)]  # fmt: skip

    def _section(self, view: PatchView, key: str, title: str, changes: list[Change],
                 names: Mapping[str, str], note: str = "") -> Section:  # fmt: skip
        """One section, with its diagram.

        Args:
            view: The patch.
            key: The section's name in the page's ids.
            title: The section's heading.
            changes: The changes to show.
            names: The short name of each parent by its id.
            note: What the reader must know about the section, or "".
        """
        units = view.units
        layers = units.layers if units else self.layers.get(view.model) or 1
        picture = drawing(changes, layers, units.heads if units else 0, names)
        return Section(key, title, changes, picture, note)

    def _unit(self, view: PatchView) -> Callable[[str, int, int], str | None]:
        """What gives the page of a head or a neuron of the base model, or None.

        Args:
            view: The patch.
        """

        def page(unit: str, layer: int, index: int) -> str | None:
            """The page of one unit, when the build writes it.

            Args:
                unit: ``"head"`` or ``"neuron"``.
                layer: The unit's layer.
                index: Its index in the layer.
            """
            href = (head_href if unit == "head" else neuron_href)(view.slug, layer, index)
            return href if href in self.studied else None

        return page


def _holds(ops: Sequence[Op], part: Sequence[Op]) -> bool:
    """Return True when ``part`` is not empty and is in ``ops``, unchanged and in a row.

    Args:
        ops: The operations of the stack.
        part: The operations of the part.

    Examples:
        >>> a, b = (Op(op_id=i, type="scale", params={"factor": 1}) for i in "ab")
        >>> _holds([a, b], [b]), _holds([a, b], [b, a]), _holds([a], [])
        (True, False, False)
    """
    n = len(part)
    return n > 0 and any(ops[i : i + n] == part for i in range(len(ops) - n + 1))


def layers_of(facts: Mapping[str, object]) -> dict[str, int]:
    """The number of layers of each model whose config gives it.

    Args:
        facts: The models' facts (``builder.model_facts.load_model_facts``).

    Returns:
        The layer counts by model name.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> layers_of({"a": N(layers=6), "b": N(layers=None)})
        {'a': 6}
    """
    found = {name: getattr(f, "layers", None) for name, f in facts.items()}
    return {name: n for name, n in found.items() if n}


def render_patches(render, patches: PatchSet, model_pages: Iterable[str] = ()) -> None:
    """Write the Patches index and one page for each patch. With no patch, write nothing.

    Args:
        render: The site's renderer. Its templates read the patches from the site's context
            (``common["patches"]``, ``compiler.compile_site``).
        patches: The site's patches.
        model_pages: The models that have a page on the site.

    Examples:
        >>> render_patches(lambda *a, **k: print("written"), PatchSet())  # no patch: no page
    """
    if not patches.views:
        return
    pages = set(model_pages)
    render(PATCHES_INDEX, "patches.html")
    for view in patches.views:
        render(view.href, "patch.html", view=view,
               sections=patches.sections(view), has_model=view.model in pages,
               neuron_share=NEURON_SHARE, listed_units=LISTED_UNITS)  # fmt: skip
