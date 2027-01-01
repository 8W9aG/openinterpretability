"""Registry coverage with simulated activations, which tests the explanations (#3487).

The real-activation run keeps each VERIFIED pole's real activations, so it tests the units.
This run replaces them with what a simulator predicts from the explanation alone:

1. ``coverage --emit-simulation DIR`` writes one prompt for each VERIFIED pole. A prompt has
   the pole's explanation and the test windows, with each token numbered. It never has an
   activation.
2. A simulator (the ``explanation-judge`` subagent) writes the answer that the prompt names.
   The answer lists each token where the pole fires, with a value from 1 to 10.
3. ``coverage --simulation DIR`` reads the answers. A pole's simulated value at a token is
   ``value / 10 * max_activation``, with the pole's sign. It is 0 at every token that the
   answer does not list. With ``--simulation-typical``, a left-out token takes the pole's
   median activation on the fit windows instead. ``--simulation-extra DIR`` adds answer
   folders and averages them per token. Then each VERIFIED pole gets its simulated value,
   and every other pole is ablated as in the real-activation run.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import torch

from openinterpretability.core.fence import fence

SCALE = 10  # the simulator's top value: a value of SCALE is the record's max_activation


def pole_name(layer: int, idx: int, pole: str) -> str:
    """The file stem of one pole's prompt and answer.

    Args:
        layer: The MLP layer.
        idx: The neuron's index in the layer.
        pole: ``"positive"`` or ``"negative"``.

    Returns:
        The stem, such as ``L3-N117-positive``.

    >>> pole_name(3, 117, "positive")
    'L3-N117-positive'
    """
    return f"L{layer}-N{idx}-{pole}"


def verified_explanations(model_name: str, wiki_dir: Path) -> dict:
    """Each VERIFIED pole's explanation and maximum activation, from its lead record.

    Args:
        model_name: The Hugging Face model ID.
        wiki_dir: The registry folder that holds the experiment records.

    Returns:
        ``{(layer, neuron_idx, pole): (explanation, max_activation)}``. ``max_activation``
        is None when the record has none.
    """
    from openinterpretability.coverage import verified_standings

    out = {}
    for layer, idx, side, standing in verified_standings(model_name, wiki_dir):
        sub = standing.lead.record.submission
        out[(layer, idx, side)] = (sub.natural_language_explanation, sub.max_activation)
    return out


def show_window(tokens: list[str]) -> str:
    """One window's tokens, each after its number in brackets, with newlines shown as ⏎.

    Args:
        tokens: The window's tokens, as text.

    Returns:
        The tokens on one line.

    >>> show_window(["The", " cat", "\\n"])
    '[0]The[1] cat[2]⏎'
    """
    return "".join(f"[{i}]{t}" for i, t in enumerate(tokens)).replace("\n", "⏎")


def simulation_prompt(explanation: str, pole: str, windows: list[list[str]], answer: str) -> str:
    """The prompt that asks the simulator to predict one pole on the test windows.

    Args:
        explanation: The pole's explanation.
        pole: ``"positive"`` or ``"negative"``. A negative pole fires where the neuron's
            activation is far below zero.
        windows: The tokens of each test window.
        answer: The path of the answer file, as the simulator must write it.

    Returns:
        The prompt, in Markdown. It has no activation.

    >>> prompt = simulation_prompt("Fires on cats.", "positive", [["a", " cat"]], "a.json")
    >>> "[0]a[1] cat" in prompt and "`a.json`" in prompt
    True
    """
    texts = "\n\n".join(f"Text {w}:\n{fence(show_window(t))}" for w, t in enumerate(windows))
    # The texts and the explanation are fenced, so that they can't close the prompt's Markdown.
    return f"""# Simulate one neuron pole (registry coverage, #3487)

Below is an explanation of one {pole} pole of a neuron in a language model. Predict, from
the explanation alone, how strongly the pole fires at each token of the texts. Apply the
explanation literally, as written.

Explanation: {fence(explanation)}

Each token is shown after its number in brackets, such as `[4] cat`. A newline shows as ⏎.

Give a value from 1 (fires weakly) to {SCALE} (fires as strongly as it ever does) to each
token where the explanation says the pole fires. Leave out every other token: a token that
you leave out has the value 0. Most tokens are usually left out.

Write one JSON object to `{answer}`, and nothing else:

```json
{{"activations": [{{"text": 0, "token": 4, "value": 7}}]}}
```

`text` is the text's number, `token` the token's number in that text, and `value` an
integer from 1 to {SCALE}. An empty list means the pole fires on no token.

{texts}
"""


def emit_prompts(tokens: list[list[str]], explanations: dict, layers, folder: Path) -> int:
    """Write one simulation prompt for each VERIFIED pole in ``layers``.

    Args:
        tokens: The tokens of each test window.
        explanations: The output of :func:`verified_explanations`.
        layers: The layers to write prompts for.
        folder: Each prompt goes to ``folder / "<pole name>.prompt.md"``.

    Returns:
        The number of prompts written.
    """
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for (layer, idx, pole), (text, _) in sorted(explanations.items()):
        if layer not in layers:
            continue
        name = pole_name(layer, idx, pole)
        answer = folder / f"{name}.json"
        prompt = simulation_prompt(text, pole, tokens, str(answer))
        (folder / f"{name}.prompt.md").write_text(prompt)
        count += 1
    return count


def read_answer(path: Path, windows: int, tokens: int) -> torch.Tensor:
    """Read one simulator answer.

    Args:
        path: The answer file.
        windows: The number of test windows.
        tokens: The number of tokens in each window.

    Returns:
        A ``[windows, tokens]`` tensor of values from 0 to ``SCALE``. A token that the answer
        does not list is 0.

    Raises:
        ValueError: The answer is missing, is not valid JSON, or names a text, token or
            value out of range.
    """
    if not path.exists():
        raise ValueError(f"{path}: no answer")
    try:
        rows = json.loads(path.read_text())["activations"]
    except (json.JSONDecodeError, KeyError, TypeError) as err:
        raise ValueError(f"{path}: not an answer ({err})") from err
    out = torch.zeros(windows, tokens)
    for row in rows:
        w, t, v = row.get("text"), row.get("token"), row.get("value")
        if not all(isinstance(x, int) for x in (w, t, v)):
            raise ValueError(f"{path}: {row} needs integer text, token and value")
        if not (0 <= w < windows and 0 <= t < tokens and 0 <= v <= SCALE):
            raise ValueError(f"{path}: {row} is out of range")
        out[w, t] = v
    return out


def typical_activations(runner, fit: torch.Tensor, layer: int, explanations: dict, batch: int):
    """The median activation magnitude of each pole over the fit windows.

    A positive pole's magnitude is the positive part of its activations. A negative pole's
    magnitude is the absolute value of its negative part. The median includes every token
    position of the fit windows.

    Args:
        runner: Model hook runner used to record MLP activations.
        fit: Fit-split token windows of shape ``[windows, tokens]``.
        layer: Zero-based MLP layer index to measure.
        explanations: The output of :func:`verified_explanations`.
        batch: Number of windows per forward pass.

    Returns:
        ``{(layer, neuron_idx, pole): median_activation}`` for the poles of ``layer``.

    Examples:
        >>> from types import SimpleNamespace
        >>> acts = torch.tensor([[[1.0, -2.0], [3.0, -4.0]]])
        >>> runner = SimpleNamespace(layer_activations=lambda ids, layers: {0: acts})
        >>> found = {(0, 0, "positive"): ("", 1.0), (0, 1, "negative"): ("", 1.0)}
        >>> typical_activations(runner, torch.tensor([[5, 6]]), 0, found, 1)
        {(0, 0, 'positive'): 2.0, (0, 1, 'negative'): 3.0}
    """
    from openinterpretability.coverage import fit_rows

    rows = fit_rows(runner, fit, layer, batch)
    out = {}
    for lay, idx, pole in sorted(explanations):
        if lay != layer:
            continue
        column = rows[:, idx]
        magnitude = column.clamp(min=0) if pole == "positive" else -column.clamp(max=0)
        out[(lay, idx, pole)] = float(torch.quantile(magnitude, 0.5))
    return out


def simulated_layer(
    folder: Path | Sequence[Path],
    layer: int,
    explanations: dict,
    shape,
    typical: dict | None = None,
) -> torch.Tensor:
    """The simulated value of each VERIFIED pole of ``layer``, as ``[windows, tokens, width]``.

    When ``folder`` is a sequence, each token value is the mean over the answer folders.
    A neuron with no VERIFIED pole is 0. A neuron with both poles VERIFIED has the sum.

    Args:
        folder: The folder of the answers, or one folder for each answer to average.
        layer: The layer.
        explanations: The output of :func:`verified_explanations`.
        shape: ``(windows, tokens, width)``.
        typical: Optional output of :func:`typical_activations`. A token that an answer
            leaves out takes this magnitude instead of 0.

    Returns:
        A ``[windows, tokens, width]`` float tensor. A positive pole adds its value and a
        negative pole subtracts it.

    Raises:
        ValueError: An answer is missing or bad, a pole's record has no max_activation, or
            ``typical`` has no value for a pole.
    """
    folders = [folder] if isinstance(folder, (str, Path)) else list(folder)
    windows, tokens, width = shape
    out = torch.zeros(windows, tokens, width)
    for (lay, idx, pole), (_, peak) in sorted(explanations.items()):
        if lay != layer:
            continue
        name = pole_name(lay, idx, pole)
        if peak is None:
            raise ValueError(f"{name}: the record has no max_activation")
        fill = None
        if typical is not None:
            if (lay, idx, pole) not in typical:
                raise ValueError(f"{name}: no typical activation")
            fill = typical[(lay, idx, pole)]
        # Each answer scales its values, fills what it leaves out, and the folders average.
        values = None
        for answer_folder in folders:
            raw = read_answer(Path(answer_folder) / f"{name}.json", windows, tokens)
            magnitude = raw / SCALE * peak
            if fill is not None:
                magnitude = torch.where(raw > 0, magnitude, torch.full_like(magnitude, fill))
            values = magnitude if values is None else values + magnitude
        values = values / len(folders)
        out[..., idx] += values if pole == "positive" else -values
    return out


def with_simulated(ablate, simulated: torch.Tensor, keep: set, width: int):
    """An intervention that gives each pole in ``keep`` its simulated value.

    The kept neurons' activations are first set to ``simulated``. Then ``ablate``, which
    keeps the poles in ``keep`` and ablates the rest, runs on the result. So a kept pole
    takes its simulated value, and the other pole of the same neuron is ablated unless it is
    kept too.

    The hook runs once for each batch of the test windows, in order, so each call takes the
    next rows of ``simulated``.

    Args:
        ablate: An intervention from ``keep_poles`` or ``resample_poles`` with ``keep``.
        simulated: The output of :func:`simulated_layer`.
        keep: The kept poles, as ``{(neuron_idx, pole)}``.
        width: The number of neurons in the layer.

    Returns:
        An intervention for ``NeuronHookRunner.run_with_interventions``. It raises
        ValueError when it is called on more windows than ``simulated`` has.

    >>> hook = with_simulated(lambda a: a, torch.ones(1, 1, 1), {(0, "positive")}, 1)
    >>> hook(torch.zeros(1, 1, 1)).tolist()
    [[[1.0]]]
    """
    kept = torch.zeros(width, dtype=torch.bool)
    # A neuron with a kept pole takes its simulated value. ``ablate`` then resets each pole
    # that is not kept, so a neuron's other pole is ablated unless it is kept too.
    for idx, _ in keep:
        kept[idx] = True
    start = 0

    def intervene(act: torch.Tensor) -> torch.Tensor:
        """Set the kept neurons to their simulated values, then ablate the other poles.

        Args:
            act: The layer's activations for one batch of windows, as
                ``[windows, tokens, width]``.

        Returns:
            The activations after the intervention.

        Raises:
            ValueError: The hook has seen more windows than ``simulated`` has.
        """
        nonlocal start
        end = start + act.shape[0]
        if end > len(simulated):
            raise ValueError(f"the hook saw {end} windows; the simulation has {len(simulated)}")
        values = simulated[start:end].to(act.device, act.dtype)
        start = end
        return ablate(torch.where(kept.to(act.device), values, act))

    return intervene
