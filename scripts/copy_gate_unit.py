"""Make #5233's late copy gate an auditable unit, so `score` and the reviewer take it (#5462).

A gate is a linear read of the residual stream and a threshold: it opens where
``w · x + b > t``. One latent of a residual-stream SAE with a ReLU reads
``relu(w · x + b − t)``. That latent is above zero exactly where the gate opens, and its
size is how far past the threshold the gate is. So the gate needs no new unit kind. It
is latent 0 of the one-latent dictionary that this script writes. The preset
``pythia-70m-copy-gate`` (``openinterpretability/harness/dictionary_presets.py``) reads it.

The probe is #5233's ``logistic_corpus`` probe after layer 5. ``scripts/copy_gate.py``'s
functions fit it again, with that script's data, folds, seed and threshold rule. It
reads the harness's ``resid_post`` hook, the block's output. #5233 read Hugging Face's
last hidden state, which is after the final LayerNorm. A LayerNorm isn't linear, so that
probe can't be one latent at a hook site.

The script also writes the scan corpus. ``corpus.jsonl`` alone shows the gate nothing: it
opens on none of its tokens. So the corpus holds the copy family's held-out prompts, wrong
and right copies, and corpus documents that the fit didn't read.

    uv run python scripts/copy_gate_unit.py
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import click
import numpy as np
import torch

_SPEC = importlib.util.spec_from_file_location(
    "copy_gate", Path(__file__).with_name("copy_gate.py")
)
gate = importlib.util.module_from_spec(_SPEC)
sys.modules.setdefault("copy_gate", gate)
_SPEC.loader.exec_module(gate)

LAYER = 5  # #5233's operating point: the gate for a module after the last layer
OUT = Path("docs/analyses/copy-gate-unit")
PRESET = "pythia-70m-copy-gate"
CORPUS_DOCS = 400  # corpus documents in the scan corpus, after the ones the fit read
SEED = gate.SEED


def fold(w: torch.Tensor, b: float, mean: torch.Tensor, std: torch.Tensor, cut: float):
    """Fold the scaler and the threshold into one encoder row and bias.

    The probe scores ``((x − mean) / std) · w + b`` and opens above ``cut``. The latent
    reads ``x · w_raw + b_raw``, which is the score less ``cut``.

    Args:
        w: The probe's weights on standardised features.
        b: The probe's bias.
        mean: The scaler's mean.
        std: The scaler's spread.
        cut: The threshold.

    Returns:
        ``(w_raw, b_raw)``: the encoder column and its bias.

    Examples:
        >>> w, mean = torch.tensor([2.0, -1.0]), torch.tensor([1.0, 0.0])
        >>> std = torch.tensor([2.0, 1.0])
        >>> w_raw, b_raw = fold(w, 0.5, mean, std, 1.0)
        >>> x = torch.tensor([3.0, 1.0])
        >>> float(x @ w_raw + b_raw) == float(((x - mean) / std) @ w + 0.5 - 1.0)
        True
    """
    w_raw = w / std
    return w_raw, b - float(mean @ w_raw) - cut


def weights(w_raw: torch.Tensor, b_raw: float) -> dict[str, np.ndarray]:
    """The one-latent dictionary's arrays, in ``dictionaries.py``'s layout.

    The decoder row is the gate's unit direction. A gate writes nothing, so the decoder
    only serves the harness's ablation, which removes ``a · ŵ`` from the residual stream.

    Args:
        w_raw: The encoder column ``[d]``.
        b_raw: The encoder bias.

    Returns:
        ``W_enc`` ``[d, 1]``, ``b_enc`` ``[1]``, ``W_dec`` ``[1, d]`` and ``b_dec`` ``[d]``.

    Examples:
        >>> arrays = weights(torch.tensor([3.0, 4.0]), -1.0)
        >>> {k: v.shape for k, v in arrays.items()}
        {'W_enc': (2, 1), 'b_enc': (1,), 'W_dec': (1, 2), 'b_dec': (2,)}
        >>> arrays["W_dec"].tolist()
        [[0.6000000238418579, 0.800000011920929]]
    """
    return {
        "W_enc": w_raw[:, None].numpy().astype(np.float32),
        "b_enc": np.array([b_raw], dtype=np.float32),
        "W_dec": (w_raw / w_raw.norm())[None, :].numpy().astype(np.float32),
        "b_dec": np.zeros(len(w_raw), dtype=np.float32),
    }


def states(runner, text: str) -> torch.Tensor:
    """The layer's ``resid_post`` states of one text, ``[seq, d]``, as the harness reads them.

    Args:
        runner: The loaded pythia-70m.
        text: The text.
    """
    from openinterpretability.harness.sites import dictionary_io

    x, _ = dictionary_io(runner, runner.encode(text), LAYER, "resid_post")
    return x[0].float()


def corpus_tokens(runner, texts: list[str], tokens: int) -> tuple[torch.Tensor, int]:
    """Corpus states past each text's first token, as ``copy_gate.corpus_states`` reads them.

    Args:
        runner: The loaded pythia-70m.
        texts: Corpus documents.
        tokens: How many tokens to read.

    Returns:
        The states ``[tokens, d]`` and how many documents they came from.
    """
    out, seen = [], 0
    for i, text in enumerate(texts):
        s = states(runner, text[:2000])
        if s.shape[0] < 3:
            continue
        out.append(s[1:])
        seen += s.shape[0] - 1
        if seen >= tokens:
            return torch.cat(out)[:tokens], i + 1
    return torch.cat(out)[:tokens], len(texts)


def scan_corpus(test: list[dict], docs: list[str]) -> list[str]:
    """The scan corpus: the held-out family prompts and corpus documents, in a seeded order.

    Args:
        test: The held-out family prompts.
        docs: Corpus documents that the fit didn't read.

    Returns:
        One JSON line per document, with a ``text`` field.

    Examples:
        >>> lines = scan_corpus([{"prompt": "A b"}], ["c d"])
        >>> sorted(json.loads(x)["text"] for x in lines)
        ['A b', 'c d']
    """
    texts = [r["prompt"] for r in test] + list(docs)
    random.Random(SEED).shuffle(texts)
    return [json.dumps({"text": t}) for t in texts]


def rates(opened: list[bool], wrong: list[bool]) -> dict:
    """Recall on wrong copies and false opens on right copies.

    Args:
        opened: True where the gate opened.
        wrong: True where the prompt is a wrong copy.

    Examples:
        >>> rates([True, False, True], [True, True, False])
        {'recall': 0.5, 'right_fpr': 1.0}
    """
    pos = [o for o, w in zip(opened, wrong, strict=True) if w]
    neg = [o for o, w in zip(opened, wrong, strict=True) if not w]
    return {"recall": round(sum(pos) / len(pos), 4), "right_fpr": round(sum(neg) / len(neg), 4)}


def fit_gate(xf: torch.Tensor, y_fit: torch.Tensor, c_fit: torch.Tensor):
    """Fit #5233's ``logistic_corpus`` probe and set its threshold by ``copy_gate``'s rule.

    Args:
        xf: The fitted prompts' states.
        y_fit: 1 for a wrong copy, 0 for a right copy.
        c_fit: The corpus states that the fit takes as right answers.

    Returns:
        ``(scale, w, b, cut)``: the scaler, the weights, the bias and the threshold.
    """
    x = torch.cat([xf, c_fit])
    y = torch.cat([y_fit, torch.zeros(len(c_fit))])
    oof = gate._out_of_fold("logistic", x, y)  # copy_gate.text_rows' threshold rule
    cut = gate.threshold(oof[y == 0][: int((y_fit == 0).sum())].tolist())
    cut = max(cut, gate.threshold(oof[len(y_fit) :].tolist()))
    scale = gate.Scaler(x)
    w, b = gate.logistic(scale(x), y)
    return scale, w, b, cut


def disagreements(runner, test: list[dict], opened: list[bool]) -> int:
    """How many prompts the written latent and the probe disagree on, read by the harness.

    Args:
        runner: The loaded pythia-70m.
        test: The held-out family prompts.
        opened: True where the probe opens on each prompt.
    """
    from openinterpretability.core.schemas import FeatureIdentifier
    from openinterpretability.harness.dictionaries import dictionary_spec, spec_profile
    from openinterpretability.harness.units import FeatureUnit

    spec = dictionary_spec(PRESET)
    ident = FeatureIdentifier(model_name=gate.MODEL, layer=LAYER, dictionary=PRESET, feature_idx=0)
    unit = FeatureUnit(ident, spec_profile(spec, LAYER, n_features=1, density=0.0, tokens=1))
    latent = [float(unit.strengths(runner, r["prompt"])[0, -1]) for r in test]
    return sum((a > 0) != o for a, o in zip(latent, opened, strict=True))


@click.command()
@click.option("--corpus", type=click.Path(path_type=Path), default=Path("corpus.jsonl"))
@click.option("--out", type=click.Path(path_type=Path), default=OUT)
def main(corpus: Path, out: Path) -> None:  # long-function: one study's steps in order
    """Fit the gate, write it as a one-latent dictionary and check it through the harness.

    Args:
        corpus: The corpus whose text gives the fit's right answers and the false opens.
        out: The folder for the weights, the scan corpus and the fit's numbers.
    """
    from openinterpretability.cli import _load_runner
    from openinterpretability.scans.evidence import read_corpus

    runner = _load_runner(gate.MODEL, "cpu", "float32")
    rows = gate.family()
    fit = [r for r in rows if (r["kind"], r["split"]) in {("wrong_copy", "train"),
                                                           ("right_copy", "retain")}]  # fmt: skip
    test = [r for r in rows if r["split"] == "heldout"]
    xf = torch.stack([states(runner, r["prompt"])[-1] for r in fit])
    xt = torch.stack([states(runner, r["prompt"])[-1] for r in test])
    y_fit = torch.tensor([float(r["kind"] == "wrong_copy") for r in fit])
    wrong_t = [r["kind"] == "wrong_copy" for r in test]
    texts = read_corpus(corpus)[0]
    c, used = corpus_tokens(runner, texts, gate.CORPUS_TOKENS)
    c_fit, c_test = c[: gate.CORPUS_FIT], c[gate.CORPUS_FIT :]
    scale, w, b, cut = fit_gate(xf, y_fit, c_fit)
    score_t = scale(xt) @ w + b
    pos_t, neg_t = gate._split(score_t, [{"wrong": v} for v in wrong_t])
    low, high = gate.interval(pos_t, neg_t)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"layer_{LAYER}.npz", **weights(*fold(w, b, scale.mean, scale.std, cut)))
    probe_open = [s > cut for s in score_t.tolist()]
    disagree = disagreements(runner, test, probe_open)
    docs = [t for t in texts[used : used + CORPUS_DOCS] if t.strip()]
    (out / "scan-corpus.jsonl").write_text(
        "".join(line + "\n" for line in scan_corpus(test, docs)), encoding="utf-8"
    )
    result = {"issue": 5462, "after": 5233, "model": gate.MODEL, "layer": LAYER,
              "site": "resid_post", "probe": "logistic_corpus", "seed": SEED,
              "fit": gate._counts([{"wrong": bool(v)} for v in y_fit.tolist()]),
              "corpus_fit_tokens": len(c_fit), "corpus_test_tokens": len(c_test),
              "threshold": round(cut, 4),
              "auroc": round(gate.auroc(pos_t, neg_t), 4), "low": round(low, 4),
              "high": round(high, 4), **rates(probe_open, wrong_t),
              "corpus_fpr": gate._share(scale(c_test) @ w + b > cut),
              "latent_disagreements": disagree,
              "scan_corpus": {"family_prompts": len(test), "corpus_documents": len(docs),
                              "first_document": used}}  # fmt: skip
    (out / "fit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    click.echo(json.dumps(result))
    if disagree:
        raise click.ClickException(f"the latent and the probe disagree on {disagree} prompts")


if __name__ == "__main__":
    main()
