"""Run settings, progress and checkpoints for ``train_transcoders.py``.

A Colab session can disconnect. So the training writes ``<out>/checkpoint.pt`` at an
interval, and ``--resume`` continues from it (#6042). The checkpoint holds the
transcoders, the Adam states, the progress through the data and the random states. The
data order needs no file: ``sequences`` gives the same order from the same seed, and the
checkpoint holds the index of the next row.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import torch

# Recorded in each layer's statistics, in this order.
HYPERPARAMETERS = (
    "width", "k", "k_aux", "aux_coef", "dead_after", "lr", "batch", "seq_len", "seed",
)  # fmt: skip

# A resume must have these settings as the checkpoint has them. Each one changes the
# data order, the shapes or the learning-rate schedule. The device and TF32 can change.
RESUME_KEYS = ("model_name", "revision", "layers", "tokens", "forward_rows", "dtype",
               *HYPERPARAMETERS)  # fmt: skip


@dataclass
class Progress:
    """How far the training is: the optimizer step, the tokens, the next row and the time.

    ``seconds`` is the wall time of the training, summed over all its sessions.
    """

    step: int = 0
    seen: int = 0
    row: int = 0
    seconds: float = 0.0


def set_tf32(enabled: bool, device: torch.device) -> bool:
    """Let float32 matrix products use TF32 on a CUDA device. Return True if they do.

    On another device, the precision stays at the full float32 default.

    Args:
        enabled: The value of ``--tf32``.
        device: The device that the model and the transcoders are on.

    Returns:
        True when TF32 is active on CUDA, else False.
    """
    on = enabled and device.type == "cuda"
    torch.set_float32_matmul_precision("high" if on else "highest")
    return on


def device_name(device: torch.device) -> str:
    """The GPU's name on a CUDA device, else the device type, for example ``cpu``.

    Args:
        device: The device that the training runs on.

    Returns:
        The CUDA device name, or the device type string.
    """
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return device.type


def _random_states() -> dict:
    """The CPU random state and, when CUDA is present, each GPU's random state."""
    states = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def save_checkpoint(cfg, tcs: dict, opts: dict, progress: Progress) -> None:
    """Write ``<out>/checkpoint.pt``. An interrupted write leaves the last one whole.

    Args:
        cfg: The run's ``Settings``.
        tcs: Map from layer index to its ``TopKTranscoder``.
        opts: Map from layer index to the Adam optimizer of its transcoder.
        progress: How far the training is.
    """
    state = {
        "settings": {key: getattr(cfg, key) for key in RESUME_KEYS},
        "progress": asdict(progress),
        "transcoders": {layer: tc.state_dict() for layer, tc in tcs.items()},
        "optimizers": {layer: opt.state_dict() for layer, opt in opts.items()},
        "random": _random_states(),
    }
    tmp = cfg.out / "checkpoint.pt.tmp"
    torch.save(state, tmp)
    os.replace(tmp, cfg.out / "checkpoint.pt")


def load_checkpoint(cfg, tcs: dict, opts: dict) -> Progress:
    """Load ``cfg.resume`` into the transcoders and optimizers. Return its progress.

    Args:
        cfg: The run's ``Settings``, with ``resume`` set.
        tcs: Map from layer index to its ``TopKTranscoder``.
        opts: Map from layer index to the Adam optimizer of its transcoder.

    Returns:
        The training progress saved in ``cfg.resume``.

    Raises:
        ValueError: When a setting in ``RESUME_KEYS`` is missing or differs from ``cfg``.
    """
    # Map to CPU so RNG ByteTensors stay on CPU; load_state_dict moves weights to their device.
    state = torch.load(cfg.resume, map_location="cpu", weights_only=True)
    saved_settings = state["settings"]
    differ = {
        key: (saved_settings.get(key), getattr(cfg, key))
        for key in RESUME_KEYS
        if key not in saved_settings or saved_settings[key] != getattr(cfg, key)
    }
    if differ:
        raise ValueError(f"{cfg.resume} has other settings (saved, now): {differ}")
    for layer, tc in tcs.items():
        tc.load_state_dict(state["transcoders"][layer])
        opts[layer].load_state_dict(state["optimizers"][layer])
    torch.set_rng_state(state["random"]["cpu"])
    if "cuda" in state["random"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["random"]["cuda"])
    return Progress(**state["progress"])
