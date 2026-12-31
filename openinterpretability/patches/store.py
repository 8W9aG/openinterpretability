"""Patch records and branch refs in the wiki (issue #5229).

``wiki/patches/<model slug>/<id>.json`` holds each patch, beside the explanations of its
base model. It is signed as experiment records are (``signing.auto_sign``). A record is
write-once, because its name is its content's hash. ``refs/<name>`` holds a branch: the id
of the patch it points at. Each base model's ``main`` branch only moves to a patch whose
verdict is ``fixed`` (#5220 §9.1). So ``main`` is the accepted set of fixes for that base.
"""

from __future__ import annotations

import re
from pathlib import Path

from openinterpretability.patches.schema import ENCODING, Patch, PatchError, read_patch

MAIN = "main"
_BRANCH = re.compile(r"^[\w][\w./-]*$")


REFS = "refs"  # the folder of the branches, in each base model's folder


def patches_dir(wiki_dir: Path | str) -> Path:
    """Every base model's patches: ``patches/<model slug>/``.

    Args:
        wiki_dir: Root wiki directory that stores patch records.

    Returns:
        Path to the ``patches`` directory under ``wiki_dir``.

    Examples:
        >>> patches_dir("wiki").as_posix()
        'wiki/patches'
    """
    return Path(wiki_dir) / "patches"


def model_slug(base: str) -> str:
    """The folder of a base model, from ``<model>@<revision>``.

    Args:
        base: Base model specifier formatted as ``<model>@<revision>``.

    Returns:
        Model name before ``@`` with slashes replaced by ``--``.

    Examples:
        >>> model_slug("openai-community/gpt2@abc")
        'openai-community--gpt2'
    """
    return base.partition("@")[0].replace("/", "--")


class PatchStore:
    """The patches and branches of one base model.

    Args:
        wiki_dir: Root wiki directory that stores patch records.
        base: Base model specifier (``<model>@<revision>``) for this store.
    """

    def __init__(self, wiki_dir: Path | str, base: str):
        self.base, self.wiki_dir = base, Path(wiki_dir)
        self.folder = patches_dir(wiki_dir) / model_slug(base)

    def path(self, patch_id: str) -> Path:
        """Where the record of ``patch_id`` is.

        Args:
            patch_id: Full content hash of the patch record.

        Returns:
            JSON file path for ``patch_id`` inside this store's folder.

        Examples:
            >>> PatchStore("wiki", "org/m@r").path("abc").as_posix()
            'wiki/patches/org--m/abc.json'
        """
        return self.folder / f"{patch_id}.json"

    def write(self, patch: Patch, sign: bool = True) -> Path:
        """Write a sealed patch once, and sign it when this machine holds a trusted key.

        It also writes the summary of the units that the patch changes
        (:mod:`openinterpretability.core.analysis.patch_units`), when the tensors are here.

        Args:
            patch: Sealed patch record whose parents already exist in this store.
            sign: Whether to sign the written record with ``auto_sign``.

        Returns:
            Path to the written or existing patch JSON file.

        Raises:
            PatchError: When ``patch`` targets another model or misses a parent in the store.

        Examples:
            >>> import tempfile
            >>> with tempfile.TemporaryDirectory() as d:
            ...     p = Patch(base="m@r").sealed()
            ...     PatchStore(d, "m@r").write(p, sign=False).name == f"{p.id}.json"
            True
        """
        from openinterpretability.checking.signing import auto_sign
        from openinterpretability.patches.units import write_units

        patch.check_id()
        if model_slug(patch.base) != model_slug(self.base):
            raise PatchError(f"patch on {patch.base} doesn't belong in {self.folder}")
        for parent in patch.parents:
            if not self.path(parent).exists():
                raise PatchError(f"parent {parent[:12]} is not in the store")
        path = self.path(patch.id)
        if path.exists():
            return path  # the same content, already written
        path.parent.mkdir(parents=True, exist_ok=True)
        text = patch.model_dump_json(indent=2) + "\n"
        # Python reads and writes UTF-8 by default on every platform here (PEP 538, 540).
        # A mutant that drops ENCODING changes nothing that a test can see.
        path.write_text(text, encoding=ENCODING)  # pragma: no mutate, equivalent: see above
        if sign:
            # Silent: `patch seal` prints the patch id alone, and scripts read it. A missing
            # key is reported once by `fix record`, for the fix record (#13618).
            auto_sign(path)
        # The heads and neurons that it changes, for the site (#15079). `open-interpretability
        # check` reports a patch with no summary.
        write_units(self.wiki_dir, model_slug(self.base), patch, self.get)
        return path

    def get(self, patch_id: str) -> Patch:
        """Read one patch, checking its hash. A unique prefix of the id is enough.

        Args:
            patch_id: Full content hash or unique prefix of the stored patch.

        Returns:
            Validated :class:`Patch` loaded from disk.

        Raises:
            PatchError: When zero or more than one stored patch matches ``patch_id``.

        Examples:
            >>> import tempfile
            >>> with tempfile.TemporaryDirectory() as d:
            ...     store, p = PatchStore(d, "m@r"), Patch(base="m@r").sealed()
            ...     _ = store.write(p, sign=False)
            ...     store.get(p.id[:8]).id == p.id
            True
        """
        path = self.path(patch_id)
        if not path.exists():
            found = sorted(self.folder.glob(f"{patch_id}*.json"))
            if len(found) != 1:
                raise PatchError(f"no single patch {patch_id!r} in {self.folder}")
            path = found[0]
        # Python reads and writes UTF-8 by default on every platform here (PEP 538, 540).
        # A mutant that drops ENCODING changes nothing that a test can see.
        text = path.read_text(encoding=ENCODING)  # pragma: no mutate, equivalent: see above
        return read_patch(text)

    def _ref(self, name: str) -> Path:
        """Validate branch ``name`` and return its ref file path.

        Args:
            name: Branch name to validate and resolve under ``refs/``.
        """
        if not _BRANCH.match(name) or ".." in name:
            raise PatchError(f"not a branch name: {name!r}")
        return self.folder / REFS / name

    def branches(self) -> dict[str, str]:
        """Each branch and the patch id it points at.

        Returns:
            Mapping from branch name to target patch id, or empty when no refs exist.

        Examples:
            >>> import tempfile
            >>> with tempfile.TemporaryDirectory() as d:
            ...     PatchStore(d, "m@r").branches()
            {}
        """
        root = self.folder / REFS
        if not root.is_dir():
            return {}
        return {p.relative_to(root).as_posix(): p.read_text().strip()
                for p in sorted(root.rglob("*")) if p.is_file()}  # fmt: skip

    def head(self, name: str) -> str:
        """The patch id that branch ``name`` points at.

        Args:
            name: Branch name to read.

        Returns:
            Stored patch id string for branch ``name``.

        Raises:
            PatchError: When branch ``name`` does not exist.

        Examples:
            >>> import tempfile
            >>> with tempfile.TemporaryDirectory() as d:
            ...     store, p = PatchStore(d, "m@r"), Patch(base="m@r").sealed()
            ...     _ = store.write(p, sign=False)
            ...     store.move("dev", p.id, create=True)
            ...     store.head("dev") == p.id
            True
        """
        path = self._ref(name)
        if not path.exists():
            raise PatchError(f"no branch {name!r}")
        return path.read_text().strip()

    def move(self, name: str, patch_id: str, create: bool = False) -> None:
        """Point branch ``name`` at ``patch_id``. ``main`` takes only a fixed patch.

        Args:
            name: Branch name to create or update.
            patch_id: Full hash or unique prefix of the target patch.
            create: True to create a new branch, or False to move an existing one.

        Raises:
            PatchError: When branch existence mismatches ``create``, or ``main`` is not fixed.

        Examples:
            >>> import tempfile
            >>> with tempfile.TemporaryDirectory() as d:
            ...     store, p = PatchStore(d, "m@r"), Patch(base="m@r").sealed()
            ...     _ = store.write(p, sign=False)
            ...     store.move("dev", p.id, create=True)
            ...     list(store.branches())
            ['dev']
        """
        path = self._ref(name)
        if path.exists() == create:
            raise PatchError(f"branch {name!r} {'exists' if create else 'does not exist'}")
        patch = self.get(patch_id)
        if name == MAIN and patch.verdict != "fixed":
            short = patch.id[:12]
            raise PatchError(f"main only moves to a fixed patch; {short} is {patch.verdict}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(patch.id + "\n")

    def delete(self, name: str) -> None:
        """Remove branch ``name``. Its patches stay, as commits do.

        Args:
            name: Branch name to delete.

        Raises:
            PatchError: When branch ``name`` does not exist.

        Examples:
            >>> import tempfile
            >>> with tempfile.TemporaryDirectory() as d:
            ...     store, p = PatchStore(d, "m@r"), Patch(base="m@r").sealed()
            ...     _ = store.write(p, sign=False)
            ...     store.move("dev", p.id, create=True)
            ...     store.delete("dev")
            ...     store.branches()
            {}
        """
        path = self._ref(name)
        if not path.exists():
            raise PatchError(f"no branch {name!r}")
        path.unlink()
