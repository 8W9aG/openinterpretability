"""Schemas, identifiers and statistics that every record and command depends on."""

import sys
import warnings
from collections.abc import Sequence
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType

from openinterpretability.core.exceptions import (
    AgentError,
    ArchitectureNotSupportedError,
    OpenInterpretabilityError,
    PatchingError,
    RegistryError,
    ShapeMismatchError,
    SyncError,
)
from openinterpretability.core.schemas import (
    ActivatingExample,
    AdversarialTestResult,
    AuditRecord,
    CausalMetrics,
    ComponentIdentifier,
    CounterfactualPair,
    DictionaryProfile,
    ExperimentProvenance,
    FeatureIdentifier,
    HeadIdentifier,
    HeadProfile,
    Histogram,
    LookaheadProfile,
    NeuronAuditSubmission,
    NeuronIdentifier,
    ReviewMetrics,
    ReviewPolicy,
    VerificationVerdict,
)

__all__ = [
    "ActivatingExample",
    "AdversarialTestResult",
    "AgentError",
    "ArchitectureNotSupportedError",
    "AuditRecord",
    "CausalMetrics",
    "ComponentIdentifier",
    "CounterfactualPair",
    "DictionaryProfile",
    "ExperimentProvenance",
    "FeatureIdentifier",
    "HeadIdentifier",
    "HeadProfile",
    "Histogram",
    "LookaheadProfile",
    "NeuronAuditSubmission",
    "NeuronIdentifier",
    "OpenInterpretabilityError",
    "PatchingError",
    "RegistryError",
    "ReviewMetrics",
    "ReviewPolicy",
    "ShapeMismatchError",
    "SyncError",
    "VerificationVerdict",
]


# Remove these aliases after one minor release (#15585).
_MOVED = {
    "openinterpretability.core.answer_reading_records": "records.answer_reading_records",
    "openinterpretability.core.answer_records": "records.answer_records",
    "openinterpretability.core.answer_rules": "analysis.answer_rules",
    "openinterpretability.core.attribution": "analysis.attribution",
    "openinterpretability.core.cache_dirs": "runtime.cache_dirs",
    "openinterpretability.core.capability_records": "records.capability_records",
    "openinterpretability.core.causal": "analysis.causal",
    "openinterpretability.core.circuit_records": "records.circuit_records",
    "openinterpretability.core.claim_tests": "analysis.claim_tests",
    "openinterpretability.core.confounds": "analysis.confounds",
    "openinterpretability.core.cost_records": "records.cost_records",
    "openinterpretability.core.draws": "analysis.draws",
    "openinterpretability.core.evidence": "records.evidence",
    "openinterpretability.core.examples": "analysis.examples",
    "openinterpretability.core.explanation": "analysis.explanation",
    "openinterpretability.core.explanation_inputs": "records.explanation_inputs",
    "openinterpretability.core.explanation_records": "records.explanation_records",
    "openinterpretability.core.fix_records": "records.fix_records",
    "openinterpretability.core.hub_download": "runtime.hub_download",
    "openinterpretability.core.isolation_paths": "runtime.isolation_paths",
    "openinterpretability.core.ledger": "records.ledger",
    "openinterpretability.core.manifold": "analysis.manifold",
    "openinterpretability.core.patch_units": "analysis.patch_units",
    "openinterpretability.core.patchscope": "analysis.patchscope",
    "openinterpretability.core.pricing": "runtime.pricing",
    "openinterpretability.core.probing": "analysis.probing",
    "openinterpretability.core.rivals": "analysis.rivals",
    "openinterpretability.core.run_environment": "runtime.run_environment",
    "openinterpretability.core.self_check": "runtime.self_check",
    "openinterpretability.core.specificity": "analysis.specificity",
    "openinterpretability.core.steering": "analysis.steering",
    "openinterpretability.core.token_change": "analysis.token_change",
    "openinterpretability.core.transcripts": "records.transcripts",
    "openinterpretability.core.vocabulary_lens": "analysis.vocabulary_lens",
}


class _MovedModules(MetaPathFinder, Loader):
    """Resolve old imports lazily, sharing state with the canonical module."""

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
        """
        if fullname in _MOVED:
            return ModuleSpec(fullname, self)
        return None

    def exec_module(self, module: ModuleType) -> None:
        """Replace the temporary module with the canonical module.

        Args:
            module: Placeholder created by the import system for the old path.
        """
        name = module.__name__
        destination = f"{__name__}.{_MOVED[name]}"
        warnings.warn(
            f"{name} is deprecated. Import {destination} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        sys.modules[name] = import_module(destination)


sys.meta_path.append(_MovedModules())
