"""How much of each GPT-2 MLP layer the audited units explain (issue #3769, part 2).

A VERIFIED unit has one accurate explanation. That does not say how much of its layer's
output the unit accounts for. This script measures that for the 80 units of the paper's
two GPT-2 arms, in ``transcoder-baseline-reevaluated.jsonl``. They are 40 transcoder
latents and 40 positive neuron poles.

The target is the layer's true MLP output ``y``, for both arms. A unit's write is its
activation times its output vector:

* a positive pole of neuron ``i``: ``max(a_i, 0) · W_out[i]``;
* latent ``j`` of the transcoder: ``f_j(x) · W_dec[j]``.

A set ``S`` of units writes ``ŷ_S``, the sum of their writes. Over the held-out tokens,
with each vector centred on its mean:

    share(S) = E[⟨ŷ_S, y⟩] / E‖y‖²
    fve(S)   = 1 − E‖y − ŷ_S‖² / E‖y‖²

``share`` is linear in ``S``, so a set's share is the sum of its units' shares. The shares
of all of a layer's neurons, with their whole activations, sum to 1. That lets the two
arms compare at an equal number of audits. ``fve`` is the reconstruction that the set
gives alone. It is below ``share`` when the writes are too large or overlap.

The held-out text is pile-10k's documents 501–1,000. The scan corpus, ``corpus.jsonl``,
is its first 500 documents, so no scanned token is measured here. Build the text with
``open-interpretability corpus --dataset pile-10k --first --ascii --docs 1000``. Then:

    uv run python scripts/native_vs_learned_coverage.py --corpus pile1000.jsonl \
        --out docs/analyses/transcoder-baseline-coverage.jsonl

``--rows`` and ``--dictionary`` measure the arms of another model (#12943). The model is
the one that the dictionary was trained on:

    uv run python scripts/native_vs_learned_coverage.py --corpus pile1000.jsonl \
        --rows docs/analyses/transcoder-baseline-qwen.jsonl \
        --dictionary qwen2.5-0.5b-transcoders \
        --out docs/analyses/transcoder-baseline-qwen-coverage.jsonl

Each window's first token is left out. The transcoders were not trained on that
attention sink (``harness/features.py``). ``scripts/native_vs_learned.py`` reads the rows.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import click
import torch

REEVALUATED_ROWS = Path("docs/analyses/transcoder-baseline-reevaluated.jsonl")
DICTIONARY = "gpt2-small-transcoders"
SCANNED_DOCUMENTS = 500  # corpus.jsonl is pile-10k's first 500 documents
UNIT = re.compile(r"^L(?P<layer>\d+)/(?P<kind>[FN])(?P<idx>\d+)(?P<pole>[+-]?)$")


@dataclass(frozen=True)
class Unit:
    """One audited unit: a latent, or a neuron's positive pole."""

    arm: str
    name: str
    layer: int
    idx: int
    verified: bool


def parse_unit(row: dict) -> Unit:
    """The :class:`Unit` of one row of ``transcoder-baseline-reevaluated.jsonl``.

    Args:
        row: The row. Its ``unit`` is ``L<layer>/F<latent>`` or ``L<layer>/N<neuron>+``.

    Raises:
        ValueError: If the name has no layer and index, or if its kind does not match
            the row's arm.

    >>> parse_unit({"arm": "latent", "unit": "L6/F502", "verdict_after": "VERIFIED"})
    Unit(arm='latent', name='L6/F502', layer=6, idx=502, verified=True)
    """
    match = UNIT.match(row["unit"])
    expected = ("F", "") if row["arm"] == "latent" else ("N", "+")
    if match is None or (match["kind"], match["pole"]) != expected:
        raise ValueError(f"{row['unit']} is not a unit of arm {row['arm']}")
    verdict = row["verdict_after"] if "verdict_after" in row else row["verdict"]
    return Unit(row["arm"], row["unit"], int(match["layer"]), int(match["idx"]),
                verdict == "VERIFIED")  # fmt: skip


def audited_units(rows: list[dict]) -> list[Unit]:
    """The units of a draw log that were audited. A dead draw has no audit, so it is left out.

    Args:
        rows: The rows of a draw log, or of ``transcoder-baseline-reevaluated.jsonl``.

    >>> audited_units([{"arm": "latent", "unit": "L1/F2", "outcome": "dead"}])
    []
    """
    return [parse_unit(r) for r in rows if r.get("outcome", "live") == "live"]


@dataclass
class Fit:
    """Running sums for the share and the FVE of one set's write ``ŷ`` against ``y``.

    The sums are in float64, so 300,000 tokens add up without loss.
    """

    tokens: int = 0
    yy: float = 0.0  # Σ‖y‖²
    hy: float = 0.0  # Σ⟨ŷ, y⟩
    hh: float = 0.0  # Σ‖ŷ‖²
    y_sum: torch.Tensor | None = field(default=None, repr=False)
    h_sum: torch.Tensor | None = field(default=None, repr=False)

    def update(self, h: torch.Tensor, y: torch.Tensor) -> None:
        """Add one batch.

        Args:
            h: The set's write ``[tokens, d]``.
            y: The layer's MLP output ``[tokens, d]``.
        """
        h, y = h.double(), y.double()
        self.tokens += y.shape[0]
        self.yy += float((y * y).sum())
        self.hy += float((h * y).sum())
        self.hh += float((h * h).sum())
        ys, hs = y.sum(0), h.sum(0)
        self.y_sum = ys if self.y_sum is None else self.y_sum + ys
        self.h_sum = hs if self.h_sum is None else self.h_sum + hs

    def stats(self) -> dict[str, float]:
        """``share`` and ``fve``, centred on the means over all the tokens."""
        n = self.tokens
        var = self.yy - float(self.y_sum @ self.y_sum) / n
        cov = self.hy - float(self.h_sum @ self.y_sum) / n
        var_h = self.hh - float(self.h_sum @ self.h_sum) / n
        return {"share": round(cov / var, 8), "fve": round((2 * cov - var_h) / var, 8)}


def write_matrix(runner, layer: int) -> torch.Tensor:
    """The output vectors of ``layer``'s neurons as ``[neurons, d_model]``, in float32.

    Args:
        runner: The model's hook runner.
        layer: Zero-based layer index.
    """
    from openinterpretability.harness.runtime.memory import loaded

    proj = runner.down_proj(layer)
    with loaded(proj):
        w = proj.weight.detach().float()
        return (w.T if hasattr(proj, "in_features") else w).clone()


def windows(runner, texts: list[str], tokens: int) -> list[list[int]]:
    """Every whole window of ``tokens`` tokens, in order, with no overlap.

    Args:
        runner: The model's hook runner, whose tokenizer splits ``texts``.
        texts: The held-out documents.
        tokens: Tokens per window.
    """
    out = []
    for text in texts:
        ids = runner.tokenizer(text)["input_ids"]
        out.extend(ids[i : i + tokens] for i in range(0, len(ids) - tokens + 1, tokens))
    return out


def layer_sets(units: list[Unit]) -> dict[str, list[Unit]]:
    """The unit sets of one layer whose writes are measured as one.

    Each unit is a set of its own. Each arm's VERIFIED units and its audited units are a
    set each.

    Args:
        units: The audited units of one layer.
    """
    sets: dict[str, list[Unit]] = {u.name: [u] for u in units}
    for arm in sorted({u.arm for u in units}):
        sets[f"{arm}:verified"] = [u for u in units if u.arm == arm and u.verified]
        sets[f"{arm}:audited"] = [u for u in units if u.arm == arm]
    return sets


def set_write(members: list[Unit], poles: torch.Tensor, latents: torch.Tensor,
              w_out: torch.Tensor, w_dec: torch.Tensor) -> torch.Tensor:  # fmt: skip
    """The summed write of one set of units on one batch.

    Args:
        members: The set's units.
        poles: Each neuron's positive part ``[tokens, neurons]``.
        latents: Each latent's activation ``[tokens, latents]``.
        w_out: The neurons' output vectors ``[neurons, d]``.
        w_dec: The latents' output vectors ``[latents, d]``.
    """
    out = torch.zeros(poles.shape[0], w_out.shape[1], dtype=w_out.dtype, device=w_out.device)
    for u in members:
        acts, vectors = (latents, w_dec) if u.arm == "latent" else (poles, w_out)
        out += acts[:, u.idx, None] * vectors[u.idx]
    return out


def measure_layer(runner, dictionary, layer: int, units: list[Unit], batches,
                  site: str) -> dict[str, dict]:  # fmt: skip
    """The ``share`` and ``fve`` of each set of :func:`layer_sets`, and of the two bases.

    The two bases are every neuron's positive part (``neurons:positive``) and every
    latent (``latents:all``). ``neurons:whole`` is every neuron with its whole activation.
    Its share is 1 when the writes and ``y`` line up, so it checks the measure.

    Args:
        runner: The model's hook runner.
        dictionary: The layer's transcoder.
        layer: Zero-based layer index.
        units: The audited units of the layer.
        batches: Token-id tensors ``[windows, tokens]``.
        site: The transcoder's input site.
    """
    from openinterpretability.harness.sites import dictionary_io

    sets = layer_sets(units)
    names = [*sets, "neurons:positive", "neurons:whole", "latents:all"]
    fits = {name: Fit() for name in names}
    w_out = write_matrix(runner, layer).to(dictionary.w_dec.device)
    for ids in batches:
        x, y = dictionary_io(runner, ids, layer, site)
        hidden = runner.layer_activations(ids, [layer])[layer]
        # Not each window's first token: the transcoders were not trained on it.
        x, y, hidden = (t[:, 1:].flatten(0, 1) for t in (x, y, hidden))
        y = y.float().to(w_out.device)
        hidden = hidden.float().to(w_out.device)
        latents = dictionary.encode(x)
        poles = hidden.clamp(min=0)
        for name, members in sets.items():
            fits[name].update(set_write(members, poles, latents, w_out, dictionary.w_dec), y)
        fits["neurons:positive"].update(poles @ w_out, y)
        fits["neurons:whole"].update(hidden @ w_out, y)
        fits["latents:all"].update(latents @ dictionary.w_dec, y)
    return {name: fits[name].stats() | {"tokens": fits[name].tokens} for name in names}


def layer_rows(layer: int, units: list[Unit], measured: dict[str, dict],
               widths: dict[str, int]) -> list[dict]:  # fmt: skip
    """The output rows of one layer: one per unit, and one per arm.

    Args:
        layer: Zero-based layer index.
        units: The audited units of the layer.
        measured: The result of :func:`measure_layer`.
        widths: The number of units in each basis, by arm.
    """
    rows = [
        {"kind": "unit", "arm": u.arm, "unit": u.name, "layer": layer,
         "verified": u.verified, "share": measured[u.name]["share"]}
        for u in units
    ]  # fmt: skip
    basis = {"latent": "latents:all", "positive_pole": "neurons:positive"}
    for arm in sorted({u.arm for u in units}):
        arm_units = [u for u in units if u.arm == arm]
        rows.append({
            "kind": "layer", "arm": arm, "layer": layer, "audited": len(arm_units),
            "verified": sum(u.verified for u in arm_units),
            "share_verified": measured[f"{arm}:verified"]["share"],
            "fve_verified": measured[f"{arm}:verified"]["fve"],
            "share_audited": measured[f"{arm}:audited"]["share"],
            "basis_share": measured[basis[arm]]["share"], "width": widths[arm],
            "tokens": measured[f"{arm}:audited"]["tokens"],
        })  # fmt: skip
    rows.append({"kind": "check", "layer": layer,
                 "neurons_whole_share": measured["neurons:whole"]["share"],
                 "latents_fve": measured["latents:all"]["fve"]})  # fmt: skip
    return rows


@click.command()
@click.option("--corpus", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              required=True, help="pile-10k's first 1,000 documents.")  # fmt: skip
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--rows", "rows_path", default=REEVALUATED_ROWS, show_default=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="The audited units: a draw log, or its re-evaluated rows.")  # fmt: skip
@click.option("--dictionary", "dictionary_name", default=DICTIONARY, show_default=True,
              help="The transcoders that the latents come from.")  # fmt: skip
@click.option("--window-tokens", default=128, show_default=True)
@click.option("--batch", default=32, show_default=True, help="Windows per forward pass.")
@click.option("--layers", default=None, help="Comma-separated layers. Default: every audited one.")
@click.option("--device", default="auto", show_default=True)
@click.option("--dtype", default="float32", show_default=True)
def main(corpus: Path, out: Path, rows_path: Path, dictionary_name: str, window_tokens: int,
         batch: int, layers: str | None, device: str, dtype: str) -> None:  # fmt: skip
    """Measure each layer that holds an audited unit, and append its rows to ``out``.

    A layer that ``out`` has already is skipped, so a run can go in parts. The meta row
    is written once, when ``out`` is new.

    Args:
        corpus: JSONL of pile-10k's first 1,000 documents. The first 500 are skipped.
        out: JSONL path to append the rows to.
        rows_path: JSONL of the audited units.
        dictionary_name: Preset name of the transcoders, which also names the model.
        window_tokens: Tokens per window.
        batch: Windows per forward pass.
        layers: Comma-separated layers to measure, or ``None`` for every audited layer.
        device: Target device name or ``auto``.
        dtype: Weight precision mode such as ``float32``.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.harness.dictionaries import DICTIONARIES, load_spec

    rows = [json.loads(line) for line in rows_path.open(encoding="utf-8")]
    units = audited_units(rows)
    raw = corpus.read_bytes()
    texts = [json.loads(line)["text"] for line in raw.decode("utf-8").splitlines()]
    if len(texts) <= SCANNED_DOCUMENTS:
        raise click.UsageError(f"{corpus} has no document after the first {SCANNED_DOCUMENTS}")
    spec = DICTIONARIES[dictionary_name]
    runner = _load_runner(spec.model_name, device, dtype)
    ids = torch.tensor(windows(runner, texts[SCANNED_DOCUMENTS:], window_tokens))
    batches = [chunk.to(runner.device) for chunk in ids.split(batch)]
    meta = {"kind": "meta", "model": spec.model_name, "dictionary": dictionary_name,
            "corpus_sha256": hashlib.sha256(raw).hexdigest(),
            "documents": [SCANNED_DOCUMENTS + 1, len(texts)], "windows": len(ids),
            "window_tokens": window_tokens, "dtype": dtype}  # fmt: skip
    old = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] \
        if out.exists() else []  # fmt: skip
    done = {r["layer"] for r in old if r["kind"] == "check"}
    chosen = {int(x) for x in layers.split(",")} if layers else {u.layer for u in units}
    out.parent.mkdir(parents=True, exist_ok=True)
    if not old:
        out.write_text(json.dumps(meta) + "\n", encoding="utf-8")
    elif old[0] != meta:
        raise click.UsageError(f"{out} was measured with other settings: {old[0]}")
    for layer in sorted(chosen & {u.layer for u in units} - done):
        dictionary = load_spec(spec, layer, runner.device)
        widths = {"latent": dictionary.n_features, "positive_pole": runner.mlp_width(layer)}
        here = [u for u in units if u.layer == layer]
        measured = measure_layer(runner, dictionary, layer, here, batches, spec.input_site)
        new = layer_rows(layer, here, measured, widths)
        with out.open("a", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in new))
        click.echo(f"L{layer}: " + json.dumps([r for r in new if r["kind"] != "unit"]), err=True)


if __name__ == "__main__":
    main()
