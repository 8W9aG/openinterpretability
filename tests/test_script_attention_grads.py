"""Scripts that take gradients through a model must use exact attention gradients (#8789)."""

from __future__ import annotations

import re
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
GRADIENT = re.compile(r"\.backward\(|autograd\.grad\(")

# Scripts whose gradient graph holds no attention: they fit probes, heads or weights.
NO_ATTENTION = {
    "copy_gate.py": "a probe on stored activations",
    "copy_bonus_gate_stats.py": "a logistic fit on stored features",
    "copy_bonus_benefit_stats.py": "a shifted-NLL gate fit on stored features",
    "copy_bonus_nonlinear_mlp.py": "a two-layer MLP gate fit on stored features",
    "copy_bonus_nonlinear_stats.py": "a jointly scaled linear gate fit on stored features",
    "verify_predictor.py": "a logistic fit on stored rows",
    "addition_skill_parts.py": "a linear probe",
    "toy_superposition.py": "a toy model with no attention",
    "rotate_pursuit.py": "weight vectors only",
    "proxy_checks.py": "heads on stored states",
    "train_transcoders.py": "transcoders on stored activations",
    "resting_modules.py": "the gradient of an activation function",
    "train_spd_helpers.py": "the faithfulness loss, on weights only",
    "attention_grad_check.py": "it compares both kernels on purpose",
}


def test_gradient_scripts_use_exact_attention_grads():
    """Each script with a gradient pass names the helper, or is exempt with a reason."""
    missing = [
        path.name
        for path in sorted(SCRIPTS.glob("*.py"))
        if GRADIENT.search(path.read_text())
        and path.name not in NO_ATTENTION
        and "exact_attention_grads(" not in path.read_text()
    ]
    assert not missing, f"gradient passes without exact_attention_grads: {missing}"


def test_exempt_scripts_exist_and_take_gradients():
    """A stale exemption would hide a script that no longer needs it."""
    for name in NO_ATTENTION:
        text = (SCRIPTS / name).read_text()
        assert GRADIENT.search(text) or name == "attention_grad_check.py", name
