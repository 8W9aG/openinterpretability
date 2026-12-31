"""Keep the old import paths of moved modules for one minor release (#15585, #15582).

A package that moves its modules into subpackages calls :func:`register_moves` with one table.
One shim file for each module would keep the package's folder at its old size.
"""

import sys
import warnings
from collections.abc import Mapping, Sequence
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType


class MovedModules(MetaPathFinder, Loader):
    """Resolve old imports lazily, sharing state with the canonical module."""

    def __init__(self, package: str, moves: Mapping[str, str]) -> None:
        """Hold the full old and new name of each moved module.

        Args:
            package: The package that the modules moved inside, such as ``a.b``.
            moves: The new path of each old module name, both relative to ``package``.
        """
        self.moves = {f"{package}.{old}": f"{package}.{new}" for old, new in moves.items()}

    def find_spec(
        self, fullname: str, _path: Sequence[str] | None, _target: ModuleType | None = None
    ) -> ModuleSpec | None:
        """Handle only imports listed in the migration table.

        Args:
            fullname: Fully qualified module name.
            _path: Parent search path, unused for exact names.
            _target: Reload target, unused for aliases.

        Returns:
            A spec for a moved module, or None to leave other imports alone.

        Examples:
            >>> finder = MovedModules("a.b", {"old": "group.old"})
            >>> finder.find_spec("a.b.old", None).name
            'a.b.old'
            >>> finder.find_spec("a.b.other", None) is None
            True
        """
        if fullname in self.moves:
            return ModuleSpec(fullname, self)
        return None

    def exec_module(self, module: ModuleType) -> None:
        """Replace the temporary module with the canonical module.

        Args:
            module: Placeholder created by the import system for the old path.

        Examples:
            >>> finder = MovedModules("json", {"old_decoder": "decoder"})
            >>> with warnings.catch_warnings(record=True) as caught:
            ...     warnings.simplefilter("always")
            ...     finder.exec_module(ModuleType("json.old_decoder"))
            >>> str(caught[0].message)
            'json.old_decoder is deprecated. Import json.decoder instead.'
            >>> sys.modules.pop("json.old_decoder").__name__
            'json.decoder'
        """
        name = module.__name__
        destination = self.moves[name]
        warnings.warn(
            f"{name} is deprecated. Import {destination} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        sys.modules[name] = import_module(destination)


def register_moves(package: str, moves: Mapping[str, str]) -> None:
    """Make each old import path in ``package`` reach the moved module, with a warning.

    Args:
        package: The package that the modules moved inside.
        moves: The new path of each old module name, both relative to ``package``.

    Examples:
        >>> register_moves("json", {"old_scanner": "scanner"})
        >>> sys.meta_path.pop().moves
        {'json.old_scanner': 'json.scanner'}
    """
    sys.meta_path.append(MovedModules(package, moves))
