"""The measurement harness: hooks, scans, patching and readouts on the model itself."""

import sys
import warnings
from collections.abc import Sequence
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType

from openinterpretability.harness.hooks import (
    NeuronHookRunner,
    activation_histogram,
    isolate_pole,
    pole_strength,
    replace_pole,
)
from openinterpretability.harness.patching.attribution import (
    attribution_patching,
    top_attributed_neurons,
)
from openinterpretability.harness.patching.patcher import (
    AblationResult,
    ActivationPatcher,
    PatchResult,
    logit_diff_metric,
    token_logit_metric,
)
from openinterpretability.harness.readouts.lookahead import (
    measure_lookahead,
    output_token_projection,
)
from openinterpretability.harness.scanning.scan import top_activating_examples

__all__ = [
    "AblationResult",
    "ActivationPatcher",
    "NeuronHookRunner",
    "PatchResult",
    "activation_histogram",
    "attribution_patching",
    "isolate_pole",
    "logit_diff_metric",
    "measure_lookahead",
    "output_token_projection",
    "pole_strength",
    "replace_pole",
    "token_logit_metric",
    "top_activating_examples",
    "top_attributed_neurons",
]


# Remove these aliases after one minor release (#15583).
_MOVED: dict[str, str] = {
    "openinterpretability.harness.annotations": "scanning.annotations",
    "openinterpretability.harness.attribution": "patching.attribution",
    "openinterpretability.harness.causal": "patching.causal",
    "openinterpretability.harness.circuit_measures": "patching.circuit_measures",
    "openinterpretability.harness.confounds": "scanning.confounds",
    "openinterpretability.harness.covariance": "readouts.covariance",
    "openinterpretability.harness.cpu_speed": "runtime.cpu_speed",
    "openinterpretability.harness.crossref": "readouts.crossref",
    "openinterpretability.harness.cuda_devices": "runtime.cuda_devices",
    "openinterpretability.harness.dead": "readouts.dead",
    "openinterpretability.harness.device_helpers": "runtime.device_helpers",
    "openinterpretability.harness.device_plan": "runtime.device_plan",
    "openinterpretability.harness.device_retry": "runtime.device_retry",
    "openinterpretability.harness.devices": "runtime.devices",
    "openinterpretability.harness.downstream": "patching.downstream",
    "openinterpretability.harness.dreaming": "patching.dreaming",
    "openinterpretability.harness.environment": "runtime.environment",
    "openinterpretability.harness.explanation_scores": "scoring.explanation_scores",
    "openinterpretability.harness.first_position": "scanning.first_position",
    "openinterpretability.harness.float32_floor": "runtime.float32_floor",
    "openinterpretability.harness.head_clusters": "readouts.head_clusters",
    "openinterpretability.harness.head_program": "patching.head_program",
    "openinterpretability.harness.head_sisters": "readouts.head_sisters",
    "openinterpretability.harness.heldout_windows": "scoring.heldout_windows",
    "openinterpretability.harness.importance_sampling": "scoring.importance_sampling",
    "openinterpretability.harness.input_attribution": "patching.input_attribution",
    "openinterpretability.harness.input_attribution_helpers": "patching.input_attribution_helpers",
    "openinterpretability.harness.jlens": "readouts.jlens",
    "openinterpretability.harness.joint_contrast": "patching.joint_contrast",
    "openinterpretability.harness.judge_scores": "scoring.judge_scores",
    "openinterpretability.harness.kl_steering": "patching.kl_steering",
    "openinterpretability.harness.label_spans": "scanning.label_spans",
    "openinterpretability.harness.layer_cache": "scanning.layer_cache",
    "openinterpretability.harness.layer_cache_entry": "scanning.layer_cache_entry",
    "openinterpretability.harness.layer_major": "runtime.layer_major",
    "openinterpretability.harness.lookahead": "readouts.lookahead",
    "openinterpretability.harness.manifold": "scoring.manifold",
    "openinterpretability.harness.memory": "runtime.memory",
    "openinterpretability.harness.memory_helpers": "runtime.memory_helpers",
    "openinterpretability.harness.moe": "runtime.moe",
    "openinterpretability.harness.n2g": "scanning.n2g",
    "openinterpretability.harness.ov_lens": "readouts.ov_lens",
    "openinterpretability.harness.patcher": "patching.patcher",
    "openinterpretability.harness.patcher_helpers": "patching.patcher_helpers",
    "openinterpretability.harness.patchscope": "patching.patchscope",
    "openinterpretability.harness.prepare": "runtime.prepare",
    "openinterpretability.harness.probe_gradients": "scoring.probe_gradients",
    "openinterpretability.harness.probe_scores": "scoring.probe_scores",
    "openinterpretability.harness.probe_steering": "scoring.probe_steering",
    "openinterpretability.harness.probing": "scoring.probing",
    "openinterpretability.harness.probing_scores": "scoring.probing_scores",
    "openinterpretability.harness.random_init": "runtime.random_init",
    "openinterpretability.harness.relp": "patching.relp",
    "openinterpretability.harness.rule_baseline": "scoring.rule_baseline",
    "openinterpretability.harness.scan": "scanning.scan",
    "openinterpretability.harness.scan_backend": "scanning.scan_backend",
    "openinterpretability.harness.scan_pieces": "scanning.scan_pieces",
    "openinterpretability.harness.scrubbing": "patching.scrubbing",
    "openinterpretability.harness.sister_math": "readouts.sister_math",
    "openinterpretability.harness.sister_pass_helpers": "readouts.sister_pass_helpers",
    "openinterpretability.harness.sister_passes": "readouts.sister_passes",
    "openinterpretability.harness.sister_reference": "readouts.sister_reference",
    "openinterpretability.harness.sisters": "readouts.sisters",
    "openinterpretability.harness.specificity": "scoring.specificity",
    "openinterpretability.harness.steering": "patching.steering",
    "openinterpretability.harness.steering_fluency": "patching.steering_fluency",
    "openinterpretability.harness.token_change": "patching.token_change",
    "openinterpretability.harness.weak_band": "scanning.weak_band",
    "openinterpretability.harness.wiring": "readouts.wiring",
    "openinterpretability.harness.wiring_activations": "readouts.wiring_activations",
    "openinterpretability.harness.wiring_helpers": "readouts.wiring_helpers",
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
