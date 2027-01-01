"""The environment a scan ran in, recorded with each submission."""

from __future__ import annotations

import os
import platform
import subprocess
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from openinterpretability.core.agent_names import PRODUCT_ENV
from openinterpretability.core.schemas import RunEnvironment
from openinterpretability.harness.runtime import devices
from openinterpretability.harness.runtime.memory import is_streamed
from openinterpretability.harness.runtime.moe import experts_implementation

if TYPE_CHECKING:
    from openinterpretability.harness.hooks import NeuronHookRunner


# A hosted environment, by the environment variable that it sets. The first one set wins.
HOSTS = (
    ("COLAB_RELEASE_TAG", "colab"),
    ("KAGGLE_KERNEL_RUN_TYPE", "kaggle"),
    ("GITHUB_ACTIONS", "github-actions"),
    ("CI", "ci"),
)


def host() -> str | None:
    """The hosted environment the run is in, or None on a local machine.

    Returns:
        Hosted environment name, or None when no known host variable is set.

    Examples:
        >>> mp = getfixture("monkeypatch")
        >>> for var, _ in HOSTS:
        ...     mp.delenv(var, raising=False)
        >>> mp.setenv("GITHUB_ACTIONS", "true")
        >>> host()
        'github-actions'
    """
    return next((name for var, name in HOSTS if os.environ.get(var)), None)


def agent_product() -> str | None:
    """The agent product that drove the run.

    ``$OPENINTERPRETABILITY_AGENT_PRODUCT`` wins when set. Else ``claude-code`` when Claude Code
    runs the command (it sets ``CLAUDECODE=1``). Else None.

    Returns:
        Active agent product name, or None when none is configured.

    Examples:
        >>> mp = getfixture("monkeypatch")
        >>> mp.setenv(PRODUCT_ENV, "demo-agent")
        >>> agent_product()
        'demo-agent'
    """
    if named := os.environ.get(PRODUCT_ENV, "").strip():
        return named
    return "claude-code" if os.environ.get("CLAUDECODE") == "1" else None


def run_environment(runner: NeuronHookRunner) -> RunEnvironment:
    """Return where ``runner`` measures: hardware, versions, and device choice.

    Args:
        runner: Hook runner holding the loaded model and device.

    Returns:
        Recorded :class:`RunEnvironment` metadata for ``runner``.

    Examples:
        >>> from types import SimpleNamespace
        >>> runner = SimpleNamespace(model=torch.nn.Linear(2, 2), device=torch.device("cpu"))
        >>> env = run_environment(runner)
        >>> (env.device, env.dtype)
        ('cpu', 'float32')
    """
    from openinterpretability import __version__

    try:
        import transformers

        transformers_version = transformers.__version__
    except ImportError:
        transformers_version = None
    # Read the Hub commit hash from model config when the runner does not pin a revision.
    config = getattr(runner.model, "config", None)
    return RunEnvironment(
        device=str(runner.device),
        dtype=str(next(runner.model.parameters()).dtype).removeprefix("torch."),
        model_revision=getattr(runner, "model_revision", None)
        or getattr(config, "_commit_hash", None),
        openinterp_version=__version__,
        torch_version=torch.__version__,
        transformers_version=transformers_version,
        streamed=True if is_streamed(runner.model) else None,
        experts_implementation=experts_implementation(runner.model),
        device_name=device_name(runner.device),
        os=platform.platform(terse=True),
        device_choice=devices.choice(),
        cpu_threads=torch.get_num_threads() if runner.device.type == "cpu" else None,
        host=host(),
        agent_product=agent_product(),
    )


def device_name(device: torch.device) -> str | None:
    """Return the hardware behind ``device``: CUDA GPU name, else chip or CPU name.

    Args:
        device: PyTorch device whose underlying hardware name to read.

    Returns:
        Hardware name string for ``device``, or None when unavailable.
    """
    if device.type == "cuda":
        with suppress(Exception):
            return torch.cuda.get_device_name(device)
    if platform.system() == "Darwin":  # one chip serves the CPU and MPS
        with suppress(OSError, subprocess.SubprocessError):
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
            )
            return out.stdout.strip() or None
    with suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None
