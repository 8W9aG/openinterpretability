"""Which VERIFIED poles have a transcoder latent that is the same neuron? (issue #3218).

A latent is a *neuron feature* of a pole when its read and its write both align with the
pole's neuron. :mod:`neuron_features` gives the score, after Shabalin and Piotrowski
(arXiv 2610.24521).
For each VERIFIED neuron pole of the dictionary's model, this script lists the latents
whose score toward that pole is at least :data:`MIN_SCORE`.

The registry has audited no latent of these transcoders, so no latent has an explanation
of its own. The script runs each latent on the probes of the pole's lead record, its
hard negatives and positive holdouts. This shows whether the latent agrees with the pole's
explanation. Each probe's label is what our explanation predicts. A latent is active on a
probe when its peak is at least a share of its largest activation over the scan corpus.
The share is the record's ``activation_threshold``. The latent agrees when it passes the record's
``min_specificity`` and ``min_sensitivity``. A random latent of the same layer is a
control. The script also gives the Pearson correlation of the pole's strength and the
latent's activation over the scan.

The transcoders were trained without each piece's first token, so the first token of a
text is left out everywhere here.

It also counts, over the whole dictionary, the neuron features whose best pole the
registry has not studied.

    uv run python scripts/pole_features.py --corpus corpus.jsonl \\
        --out docs/analyses/pole-features-qwen.jsonl
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neuron_features import (  # noqa: E402  (a script beside this one)
    POLES,
    load_runner,
    orientation,
    pole_reads,
    scores,
    vectors,
)

from openinterpretability.harness.dictionaries import DICTIONARIES, load_spec  # noqa: E402
from openinterpretability.harness.hooks import pole_strength  # noqa: E402

DICTIONARY = "qwen2.5-0.5b-transcoders"
MIN_SCORE = 0.6  # the paper's lowest threshold; rows keep the score, so 0.7 is a filter
STRICT = 0.7  # the paper's threshold in its Section 3.2 and Table 9
SAMPLE_TOKENS, SAMPLE_SEED = 200_000, 0  # the default scan's corpus sample
WINDOW, STRIDE = 512, 256  # the default scan's windows
BATCH_TOKENS = 4096


def toward_pole(reads, writes, n_in: dict, n_out, neuron: int, pole: str) -> torch.Tensor:
    """Every latent's score toward one neuron pole, ``[n]``.

    Args:
        reads: The latents' unit reads, ``[n, d]``.
        writes: The latents' unit writes, ``[n, d]``.
        n_in: Each input channel's unit neuron reads, ``[width, d]``.
        n_out: The neurons' unit writes, ``[width, d]``.
        neuron: The neuron's index.
        pole: "positive" or "negative".
    """
    r = pole_reads({c: reads @ rows[neuron] for c, rows in n_in.items()}, pole)
    return torch.minimum(r, orientation("out", pole) * (writes @ n_out[neuron]))


def probe_agreement(peaks: list[float], expected: list[bool], line: float) -> dict:
    """How well the explanation's probe labels fit a unit's peaks.

    Args:
        peaks: The unit's peak on each probe.
        expected: For each probe, True when the explanation predicts it active.
        line: The activation at or above which the unit counts as active.
    """
    active = [p >= line for p in peaks]
    negatives = [not a for a, e in zip(active, expected, strict=True) if not e]
    positives = [a for a, e in zip(active, expected, strict=True) if e]
    spec = sum(negatives) / len(negatives) if negatives else None
    sens = sum(positives) / len(positives) if positives else None
    both = None if spec is None or sens is None else (spec + sens) / 2
    return {"specificity": spec, "sensitivity": sens, "balanced_accuracy": both}


def pole_fit(expected: list[bool], passed: list[bool]) -> dict:
    """The pole's own :func:`probe_agreement`, from whether it passed each probe.

    Args:
        expected: For each probe, True when the explanation predicts it active.
        passed: For each probe, True when the pole did what the label says.
    """
    active = [float(e == ok) for e, ok in zip(expected, passed, strict=True)]
    return probe_agreement(active, expected, 0.5)


def passes(fit: dict, policy) -> bool:
    """True when ``fit`` clears the policy's specificity and sensitivity gates.

    Args:
        fit: A :func:`probe_agreement` result.
        policy: The record's verdict policy.
    """
    spec, sens = fit["specificity"], fit["sensitivity"]
    if spec is None or sens is None:
        return False
    return spec >= policy.min_specificity and sens >= policy.min_sensitivity


def pearson(x: torch.Tensor, y: torch.Tensor) -> float | None:
    """The Pearson correlation of two ``[tokens]`` series; None when one is constant.

    Args:
        x: The first series.
        y: The second series.
    """
    x, y = x.double() - x.double().mean(), y.double() - y.double().mean()
    denom = float(x.norm() * y.norm())
    return None if denom == 0 else float((x * y).sum()) / denom


def studied(model_name: str) -> dict[tuple[int, int, str], object]:
    """Each studied neuron pole of the model, ``(layer, neuron, pole)``, to its standing.

    Args:
        model_name: The Hugging Face model.
    """
    from openinterpretability.builder.compiler import load_records
    from openinterpretability.builder.registry.standing import native_standings
    from openinterpretability.builder.registry.tree import build_tree
    from openinterpretability.core.errata import load_errata

    models = build_tree(load_records(Path("wiki/experiments")), load_errata(Path("wiki")))
    return {(n.layer, n.idx, side): st for n, side, st in native_standings(models)
            if n.model == model_name and n.kind == "mlp_neuron_pole"}  # fmt: skip


def body(runner):
    """The model without its unembedding, whose logits the hooks don't need.

    Args:
        runner: The model's hook runner.
    """
    return getattr(runner.model, "model", runner.model)


class Capture:
    """Forward pre-hooks that keep the MLP input and the neuron activations of some layers.

    Args:
        runner: The model's hook runner.
        layers: The layers to keep.
    """

    def __init__(self, runner, layers):
        self.x: dict[int, torch.Tensor] = {}
        self.h: dict[int, torch.Tensor] = {}
        self.handles = []
        for layer in layers:
            self.handles += [
                runner.mlp(layer).register_forward_pre_hook(self._keep(self.x, layer)),
                runner.down_proj(layer).register_forward_pre_hook(self._keep(self.h, layer)),
            ]

    @staticmethod
    def _keep(store: dict, layer: int):
        """A hook that stores its module's first input under ``layer``.

        Args:
            store: Where to keep it.
            layer: The key.
        """

        def hook(_module, args):
            """Keep the module's first input.

            Args:
                _module: The module, not used.
                args: The module's positional inputs.
            """
            store[layer] = args[0].detach().float()

        return hook

    def remove(self) -> None:
        """Remove the hooks."""
        for handle in self.handles:
            handle.remove()


def scan(runner, texts, wanted: dict[int, dict]) -> dict[int, dict]:
    """Each wanted latent's max, and its correlation with its pole, over the scan corpus.

    Args:
        runner: The model's hook runner.
        texts: The corpus sample's documents.
        wanted: By layer, ``{"dictionary": d, "latents": [f], "pairs": [(f, neuron, pole)]}``.
    """
    from openinterpretability.harness.scan import batches, cut_pieces

    pieces = list(cut_pieces(runner.tokenizer, texts, WINDOW, STRIDE))
    out = {layer: {"max": torch.zeros(len(w["latents"])), "acts": [], "poles": []}
           for layer, w in wanted.items()}  # fmt: skip
    capture = Capture(runner, wanted)
    try:
        with torch.no_grad():
            for batch in batches(runner, pieces, BATCH_TOKENS):
                body(runner)(**batch.encoded)
                keep = (batch.counted & (batch.positions > 0)).to(runner.device)
                for layer, w in wanted.items():
                    idx = torch.tensor(w["latents"], device=runner.device)
                    acts = w["dictionary"].feature(capture.x[layer][keep], idx).cpu()
                    o = out[layer]
                    o["max"] = torch.maximum(o["max"], acts.amax(0))
                    o["acts"].append(acts)
                    o["poles"].append(capture.h[layer][keep].cpu()[:, w["neurons"]])
    finally:
        capture.remove()
    for layer, w in wanted.items():
        o = out[layer]
        acts, hidden = torch.cat(o["acts"]), torch.cat(o["poles"])
        col = {f: i for i, f in enumerate(w["latents"])}
        ncol = {n: i for i, n in enumerate(w["neurons"])}
        o["corr"] = {(f, n, p): pearson(acts[:, col[f]], pole_strength(hidden[:, ncol[n]], p))
                     for f, n, p in w["pairs"]}  # fmt: skip
        o["max"] = {f: float(o["max"][i]) for f, i in col.items()}
    return out


def probe_peaks(runner, d, layer: int, latent: int, prompts: list[str]) -> list[float]:
    """The latent's peak on each prompt, without the first token.

    Args:
        runner: The model's hook runner.
        d: The layer's dictionary.
        layer: The layer.
        latent: The latent's index.
        prompts: The probe texts.
    """
    capture = Capture(runner, [layer])
    try:
        peaks = []
        with torch.no_grad():
            for prompt in prompts:
                body(runner)(**runner.encode(prompt))
                acts = d.feature(capture.x[layer][0, 1:], latent)
                peaks.append(float(acts.max()) if acts.numel() else 0.0)
        return peaks
    finally:
        capture.remove()


def probes(record) -> tuple[list[str], list[bool], list[bool]]:
    """The record's hard negatives and positive holdouts.

    Returns their prompts, the label our explanation gives each, and whether the pole
    passed it.

    Args:
        record: The pole's lead record.
    """
    kept = [r for r in record.verdict.adversarial_test_results
            if r.kind in ("hard_negative", "positive_holdout")]  # fmt: skip
    return [r.prompt for r in kept], [r.expected_active for r in kept], [r.passed for r in kept]


def layer_row(runner, spec, name: str, layer: int, poles: dict, found: list, wanted: dict):
    """The layer's row. Adds its VERIFIED poles' latents to ``found`` and ``wanted``.

    Args:
        runner: The model's hook runner.
        spec: The dictionary's preset.
        name: The dictionary preset's name, which seeds the controls.
        layer: The layer.
        poles: The output of :func:`studied`.
        found: ``(layer, neuron, pole, standing, [(latent, score)])`` for each VERIFIED pole.
        wanted: The ``wanted`` argument of :func:`scan`, by layer.
    """
    d = load_spec(spec, layer, runner.device)
    reads, writes, n_in, n_out = vectors(runner, spec, layer, d)
    best, neuron, pole, _ = scores(reads, writes, n_in, n_out)
    strict = (best >= STRICT).nonzero().flatten().tolist()
    hit = [(layer, int(neuron[f]), POLES[int(pole[f])]) for f in strict]
    verified = [(n, p, st) for (lay, n, p), st in poles.items() if lay == layer and st.verified]
    pairs = []
    for n, p, st in verified:
        s = toward_pole(reads, writes, n_in, n_out, n, p)
        hits = (s >= MIN_SCORE).nonzero().flatten().tolist()
        found.append((layer, n, p, st, [(f, float(s[f])) for f in hits]))
        pairs += [(f, n, p) for f in hits]
    if pairs:
        gen = random.Random(f"{name} {layer}")
        controls = [gen.randrange(d.n_features) for _ in pairs]
        wanted[layer] = {"dictionary": d, "pairs": pairs,
                         "latents": sorted({f for f, _, _ in pairs} | set(controls)),
                         "neurons": sorted({n for _, n, _ in pairs}),
                         "controls": dict(zip(pairs, controls, strict=True))}  # fmt: skip
    return {"kind": "layer", "layer": layer, "neuron_features": len(strict),
            "distinct_poles": len(set(hit)), "on_studied_poles": sum(h in poles for h in hit),
            "verified_poles": len(verified)}  # fmt: skip


def pole_row(runner, found: tuple, wanted: dict, scanned: dict) -> dict:
    """One VERIFIED pole's row: how each of its latents, and each control, fits its probes.

    Args:
        runner: The model's hook runner.
        found: One entry of :func:`layer_row`'s ``found``.
        wanted: The ``wanted`` argument of :func:`scan`, by layer.
        scanned: The output of :func:`scan`.
    """
    layer, n, p, st, hits = found
    record = st.lead.record
    prompts, expected, pole_passed = probes(record)
    policy = record.verdict.policy
    row = {"kind": "pole", "unit": f"L{layer}/N{n}-{p}", "probes": len(prompts),
           "pole_fit": pole_fit(expected, pole_passed), "latents": []}  # fmt: skip
    for f, score in hits:
        fits = {}
        for label, latent in (("latent", f), ("control", wanted[layer]["controls"][(f, n, p)])):
            line = policy.activation_threshold * scanned[layer]["max"][latent]
            peaks = probe_peaks(runner, wanted[layer]["dictionary"], layer, latent, prompts)
            fit = probe_agreement(peaks, expected, line) if line > 0 else None
            fits[label] = {"index": latent, "scan_max": scanned[layer]["max"][latent],
                           "fit": fit, "agrees": bool(fit) and passes(fit, policy)}  # fmt: skip
        corr = scanned[layer]["corr"][(f, n, p)]
        row["latents"].append({"score": round(score, 4), "correlation": corr, **fits})
    return row


@click.command()
@click.option("--corpus", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              required=True, help="The scan corpus, corpus.jsonl.")  # fmt: skip
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--dictionary", "name", default=DICTIONARY, show_default=True,
              type=click.Choice(sorted(DICTIONARIES)), help="The transcoder preset.")  # fmt: skip
def main(corpus: Path, out: Path, name: str) -> None:
    """Write a row for each VERIFIED pole's neuron features, and one for each layer.

    Args:
        corpus: The scan corpus.
        out: The JSON Lines file to write.
        name: The dictionary preset.
    """
    from openinterpretability.corpora.corpus import sample_tokens
    from openinterpretability.scans.evidence import read_corpus

    spec = DICTIONARIES[name]
    runner = load_runner(spec.model_name)
    if torch.cuda.is_available():
        runner.model.to("cuda")
    poles = studied(spec.model_name)
    rows, wanted, found = [], {}, []
    for layer in spec.layers:
        rows.append(layer_row(runner, spec, name, layer, poles, found, wanted))
        click.echo(json.dumps(rows[-1]), err=True)
    texts, _, _, _ = read_corpus(corpus)
    drawn, _ = sample_tokens(runner.tokenizer, texts, SAMPLE_TOKENS, SAMPLE_SEED)
    scanned = scan(runner, drawn, wanted)
    for entry in found:
        rows.append(pole_row(runner, entry, wanted, scanned))
        click.echo(json.dumps(rows[-1]), err=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
