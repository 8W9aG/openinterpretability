"""Sister neurons: the poles of another model whose activity tracks a pole's.

Both models read the same corpus. They are compared where both have just read the same
text: at *shared boundaries*. These are character offsets where a token ends in both
models' tokenizations. Models that share a tokenizer share every boundary. Across
tokenizers (GPT-2 and Qwen2.5), most word ends are shared. Both models are causal, so
each sees exactly the same text up to a shared boundary. So a pole of one and a pole of
the other give two series over the same positions.

Their Pearson correlation says how far they fire together. Take a pole whose best match
correlates strongly, and is in turn that match's best partner in the first model (a
*mutual* best match). It is a candidate for the same feature in both models. Gurnee et
al. (2024, "Universal Neurons in GPT2 Language Models") match neurons across seeds this
way.

Each series is a pole strength (:func:`~openinterpretability.harness.hooks.pole_strength`), so a
neuron's two poles are matched separately. A text's first token is left out. Attention
there sees only the token itself, and many units take extreme values on it that would
dominate the correlation.

``rotated`` puts a match in context. It is the best correlation that the pole reaches
with any unit of a Haar-random rotation of the match's layer.
(``docs/analyses/null-calibration.md`` rotates a basis in the same way.) That is the same
number of candidates, mixing the same activations, but not the model's own neurons. A
sister well above it is a fact about the other model's neuron basis, not only about what
the layer can represent.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from openinterpretability.core.legacy_names import LEGACY
from openinterpretability.core.legacy_names import cache_base as _cache_base
from openinterpretability.core.schemas import Pole
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.scan import BATCH_TOKENS, plan_batches

POLES: tuple[Pole, Pole] = ("positive", "negative")

# A unit: (layer, neuron, pole).
Unit = tuple[int, int, Pole]


@dataclass(frozen=True)
class Match:
    """One pole of the other model and its Pearson correlation with the source pole."""

    layer: int
    neuron_idx: int
    pole: Pole
    pearson: float


def pole_columns(acts: torch.Tensor) -> torch.Tensor:
    """``[n, w]`` signed activations → ``[n, 2w]`` pole strengths, positive poles first."""
    return torch.cat([acts.clamp(min=0), (-acts).clamp(min=0)], dim=1)


def _unit(layer: int, column: int, width: int) -> Unit:
    return layer, column % width, POLES[column // width]


class Correlations:
    """Streaming Pearson correlation between ``P`` source series and target columns.

    The targets are every column of some matrices, one per layer. Each batch's sums are
    taken on the device in the inputs' dtype (MPS has no float64). The running totals are
    float64 on the CPU.
    """

    def __init__(self, n_sources: int) -> None:
        self.n = 0
        self.sx = torch.zeros(n_sources, dtype=torch.float64)
        self.sxx = torch.zeros(n_sources, dtype=torch.float64)
        self.sy: dict[int, torch.Tensor] = {}
        self.syy: dict[int, torch.Tensor] = {}
        self.sxy: dict[int, torch.Tensor] = {}

    def add_sources(self, x: torch.Tensor) -> None:
        """Count one batch's ``[n, P]`` source rows; call once per batch."""
        self.n += x.shape[0]
        self.sx += x.sum(0).cpu().double()
        self.sxx += (x * x).sum(0).cpu().double()

    def add_targets(self, key: int, x: torch.Tensor, y: torch.Tensor) -> None:
        """Pair the batch's ``[n, P]`` sources with target ``key``'s ``[n, C]`` columns."""
        xy = (x.to(y.dtype).T @ y).cpu().double()
        if key not in self.sxy:
            self.sxy[key] = torch.zeros_like(xy)
            self.sy[key] = torch.zeros(y.shape[1], dtype=torch.float64)
            self.syy[key] = torch.zeros(y.shape[1], dtype=torch.float64)
        self.sxy[key] += xy
        self.sy[key] += y.sum(0).cpu().double()
        self.syy[key] += (y * y).sum(0).cpu().double()

    def pearson(self, key: int) -> torch.Tensor:
        """``[P, C]`` correlations with target ``key``; 0 where either side is constant."""
        n = max(self.n, 1)
        mx, my = self.sx / n, self.sy[key] / n
        cov = self.sxy[key] / n - mx[:, None] * my[None, :]
        var = (self.sxx / n - mx**2)[:, None] * (self.syy[key] / n - my**2)[None, :]
        denom = var.clamp(min=0).sqrt()
        return torch.where(denom > 1e-12, cov / denom, torch.zeros_like(cov)).clamp(-1, 1)


ROTATION_CACHE_ENV = "OPENINTERPRETABILITY_ROTATION_CACHE"  # a folder, or "0" to turn the cache off


# The prefix of the string that seeds each rotation, by seed name. Issue #3699 changed the
# prefix on 2026-11-14. Sister rows written before it have ``rotation_seed: legacy`` (#9040).
ROTATION_SEEDS = {"current": "open-interpretability sisters", "legacy": f"{LEGACY} sisters"}


def _seed(model_name: str, layer: int, seed: str = "current") -> int:
    text = ROTATION_SEEDS[seed]
    digest = hashlib.sha256(f"{text} {model_name} {layer}".encode()).digest()
    return int.from_bytes(digest[:8])


def rotation(model_name: str, layer: int, width: int, seed: str = "current") -> torch.Tensor:
    """Return a Haar-random orthogonal ``[width, width]`` matrix.

    It is the QR of a Gaussian, with signs fixed. It is seeded by model and layer, so a
    rerun draws the same one. ``seed`` names the seed's prefix in :data:`ROTATION_SEEDS`.
    The float64 QR takes minutes for a wide layer, so the result is cached on disk
    (:func:`rotation_cache`, issue #3646).
    """
    path = rotation_cache(model_name, layer, width, seed)
    if path is not None and path.exists():
        return torch.load(path, weights_only=True)
    generator = torch.Generator().manual_seed(_seed(model_name, layer, seed))
    q, r = torch.linalg.qr(torch.randn(width, width, generator=generator, dtype=torch.float64))
    signs = torch.sign(torch.diagonal(r))
    matrix = (q * signs).float()  # pragma: no mutate, equivalent: signs are 1 or -1
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save(matrix, tmp)
        tmp.replace(path)  # atomic: a reader sees no file or a whole one
    return matrix


def rotation_cache(model_name: str, layer: int, width: int, seed: str = "current") -> Path | None:
    """Where :func:`rotation` caches a matrix, or ``None`` when the cache is off.

    The folder is ``$OPENINTERPRETABILITY_ROTATION_CACHE``, else
    ``~/.cache/openinterpretability/rotations``. The value ``0`` turns the cache off. The name holds
    the torch version, because the QR's result could change with it. A float32 rotation takes width²
    × 4 bytes.
    """
    folder = os.environ.get(ROTATION_CACHE_ENV)
    if folder == "0":
        return None
    root = Path(folder) if folder else _cache_base() / "rotations"
    number = _seed(model_name, layer, seed)
    name = f"{model_name.replace('/', '--')}--L{layer}--w{width}--seed{number}"
    return root / f"{name}--torch{torch.__version__}.pt"


@dataclass(frozen=True)
class Tokens:
    """One text as one model reads it: token ids, and where each token ends.

    ``ends`` is the character offset that each token ends at. It is -1 for a token that
    covers no characters, such as a special token.
    """

    ids: list[int]
    ends: list[int]


def _context(runner: NeuronHookRunner) -> int | None:
    config = getattr(runner.model, "config", None)
    return getattr(config, "n_positions", None) or getattr(config, "max_position_embeddings", None)


def tokenize(runner: NeuronHookRunner, text: str) -> Tokens:
    """``text`` as ``runner`` reads it, cut at the model's context length."""
    enc = runner.tokenizer(text, return_offsets_mapping=True)
    ends = [end if end > start else -1 for start, end in enc["offset_mapping"]]
    limit = _context(runner)
    return Tokens(list(enc["input_ids"])[:limit], ends[:limit])


def shared_boundaries(a: Sequence[int], b: Sequence[int]) -> tuple[list[int], list[int]]:
    """Return the positions in two tokenizations where both have just read the same text.

    ``a`` and ``b`` are token end offsets. The positions are tokens that end at the same
    character. Where several tokens end at one character, the last counts. Each text's
    first token is left out.
    """
    last_a = {end: i for i, end in enumerate(a) if end >= 0 and i > 0}
    last_b = {end: i for i, end in enumerate(b) if end >= 0 and i > 0}
    shared = sorted(last_a.keys() & last_b.keys())
    return [last_a[e] for e in shared], [last_b[e] for e in shared]


def paired_rows(
    a: NeuronHookRunner,
    b: NeuronHookRunner,
    texts: Sequence[str],
    layers_a: Iterable[int],
    layers_b: Iterable[int],
    batch_tokens: int = BATCH_TOKENS,
) -> Iterator[tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]]:
    """Yield both models' activations ``{layer: [n, width]}``, row for row.

    The rows are the shared boundaries of each group of documents. Each document is one
    forward pass of each model.
    """
    docs = [(tokenize(a, t), tokenize(b, t)) for t in texts]
    docs = [(x, y) for x, y in docs if x.ids and y.ids]
    lengths = [max(len(x.ids), len(y.ids)) for x, y in docs]
    layers_a, layers_b, start = sorted(set(layers_a)), sorted(set(layers_b)), 0
    for size in plan_batches(lengths, batch_tokens):
        group, start = docs[start : start + size], start + size
        pairs = [shared_boundaries(x.ends, y.ends) for x, y in group]
        yield (
            _gather(a, [x.ids for x, _ in group], [p[0] for p in pairs], layers_a),
            _gather(b, [y.ids for _, y in group], [p[1] for p in pairs], layers_b),
        )


def _gather(runner: NeuronHookRunner, seqs, positions, layers) -> dict[int, torch.Tensor]:
    """Run ``seqs`` (right-padded) and take ``layers``' activations at ``positions``."""
    width = max(map(len, seqs))
    pad = getattr(runner.tokenizer, "pad_token_id", None) or 0
    ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs])
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs])
    _, cache = runner.run_with_cache({"input_ids": ids, "attention_mask": mask}, layers)
    rows = [(row, p) for row, pos in enumerate(positions) for p in pos]
    index = torch.tensor(rows, dtype=torch.long).reshape(-1, 2).to(runner.device)
    return {layer: cache[layer][index[:, 0], index[:, 1]].float() for layer in layers}


def _source_rows(
    rows: dict[int, torch.Tensor],
    units: Sequence[Unit],
    directions: Sequence[torch.Tensor] | None = None,
) -> torch.Tensor:
    """``[n, len(units)]`` strengths of ``units``.

    With ``directions``, a unit ``(layer, j, pole)`` is the superposition whose unit
    vector is ``directions[j]``, and its strength is ``max(0, ŵ · a)`` (#4439).
    """
    cols = []
    for layer, idx, pole in units:
        if directions is not None:
            cols.append((rows[layer].float() @ directions[idx].to(rows[layer].device)).clamp(min=0))
            continue
        act = rows[layer][:, idx]
        cols.append(act.clamp(min=0) if pole == "positive" else (-act).clamp(min=0))
    return torch.stack(cols, dim=1)


def _top(corr: Correlations, keys: Iterable[int], widths: dict[int, int], k: int):
    """Each source's ``k`` best target units over ``keys``, by Pearson."""
    best: list[list[Match]] = [[] for _ in range(corr.sx.shape[0])]
    for key in keys:
        r = corr.pearson(key)
        values, cols = r.topk(min(k, r.shape[1]))
        for i in range(r.shape[0]):
            vs, cs = values[i].tolist(), cols[i].tolist()
            for value, col in zip(vs, cs, strict=True):  # pragma: no mutate, equivalent: same len
                layer, idx, pole = _unit(key, col, widths[key])
                best[i].append(Match(layer, idx, pole, value))
    return [sorted(m, key=lambda m: -m.pearson)[:k] for m in best]


@dataclass(frozen=True)
class Sisters:
    """One source pole's best matches in the other model.

    ``back`` is each match's own best partner back in the source model. ``rotated`` is the
    rotated-basis reference, measured or, when ``estimate`` is set, estimated (#8284).
    """

    matches: list[Match]
    back: list[Match]  # per match: its best partner among the source model's units
    rotated: float  # best Pearson with a unit of a rotated basis of matches[0]'s layer
    estimate: bool = False  # True: from the formula (harness/sister_reference.py), no rotation


def find_sisters(
    source: NeuronHookRunner,
    other: NeuronHookRunner,
    units: Sequence[Unit],
    texts: Sequence[str],
    *,
    other_name: str,
    k: int = 5,
    batch_tokens: int = BATCH_TOKENS,
    progress=None,
    directions: Sequence[torch.Tensor] | None = None,
    seed: str = "current",
) -> tuple[dict[Unit, Sisters], int]:
    """Return each of ``units`` (in ``source``) with its sisters in ``other``, over ``texts``.

    Also returns how many token positions were paired. There are two passes over the
    corpus. The first finds each unit's ``k`` best poles over all of ``other``'s layers.
    The second finds each of those poles' best partner over all of ``source``'s layers,
    and the rotated reference.

    With ``directions``, each unit ``(layer, j, pole)`` is a superposition: the unit
    vector ``directions[j]`` over that layer's MLP hidden activations (#4439).

    ``seed`` names the rotations' seed in :data:`ROTATION_SEEDS`. Use ``legacy`` to search
    a row with ``rotation_seed: legacy`` again (#9040).
    """
    units = list(dict.fromkeys(units))
    pair = _Pair(source, other, texts, batch_tokens, progress)
    matches = _forward(pair, units, k, directions)
    back_of, rotated, tokens = _backward(pair, units, matches, other_name, directions, seed)
    out = {}
    for i, unit in enumerate(units):
        back = [back_of[(m.layer, m.neuron_idx, m.pole)] for m in matches[i]]
        out[unit] = Sisters(matches[i], back, rotated[i])
    return out, tokens


@dataclass(frozen=True)
class _Pair:
    source: NeuronHookRunner
    other: NeuronHookRunner
    texts: Sequence[str]
    batch_tokens: int
    progress: Callable[[str, int], None] | None

    def tick(self, stage: str, n: int) -> None:
        """Report progress for ``stage`` if a callback was given.

        Args:
            stage: Stage name.
            n: Paired token count so far.
        """
        if self.progress is not None:
            self.progress(stage, n)

    def rows(self, source_layers: Iterable[int], other_layers: Iterable[int]):
        return paired_rows(
            self.source, self.other, self.texts, source_layers, other_layers, self.batch_tokens
        )

    @staticmethod
    def widths(runner: NeuronHookRunner) -> dict[int, int]:
        return {layer: runner.mlp_width(layer) for layer in range(runner.n_layers)}


def _forward(pair: _Pair, units: Sequence[Unit], k: int, directions=None) -> list[list[Match]]:
    """Pass 1: each unit's ``k`` best poles over every layer of the other model."""
    every = range(pair.other.n_layers)
    corr = Correlations(len(units))
    for src, oth in pair.rows({layer for layer, _, _ in units}, every):
        x = _source_rows(src, units, directions)
        corr.add_sources(x)
        for layer, acts in oth.items():
            corr.add_targets(layer, x.to(acts.device), pole_columns(acts))
        pair.tick("forward", corr.n)
    return _top(corr, every, _Pair.widths(pair.other), k)


def _backward(
    pair: _Pair,
    units: Sequence[Unit],
    matches: list[list[Match]],
    name: str,
    directions,
    seed: str,
):
    """Run pass 2, and return its three results.

    The first is each match's best pole over every source layer (``{unit: Match}``). The
    second is each unit's rotated reference at its top match's layer (``{unit index: r}``).
    The third is how many positions were paired.
    """
    found = list(dict.fromkeys((m.layer, m.neuron_idx, m.pole) for ms in matches for m in ms))
    by_layer: dict[int, list[int]] = {}
    for i, ms in enumerate(matches):  # k >= 1, so every unit has a match
        by_layer.setdefault(ms[0].layer, []).append(i)
    widths = _Pair.widths(pair.other)
    device = pair.other.device
    turns = {layer: rotation(name, layer, widths[layer], seed).to(device) for layer in by_layer}
    back = Correlations(len(found))
    rotated = {layer: Correlations(len(idx)) for layer, idx in by_layer.items()}
    every = range(pair.source.n_layers)
    other_layers = {layer for layer, _, _ in found} | set(by_layer)
    for src, oth in pair.rows(every, other_layers):
        x = _source_rows(oth, found)
        back.add_sources(x)
        for layer, acts in src.items():
            back.add_targets(layer, x.to(acts.device), pole_columns(acts))
        own = _source_rows(src, units, directions)
        for layer, idx in by_layer.items():
            xs = own[:, idx]
            rotated[layer].add_sources(xs)
            rotated[layer].add_targets(
                layer, xs.to(device), pole_columns(oth[layer] @ turns[layer])
            )
        pair.tick("backward", back.n)
    src_widths = _Pair.widths(pair.source)
    best = _top(back, every, src_widths, 1)  # pragma: no mutate, only m[0] is read
    reference = {}
    for layer, idx in by_layer.items():
        r = rotated[layer].pearson(layer).amax(dim=1)
        pairs = zip(idx, r.tolist(), strict=True)  # pragma: no mutate, equivalent: same len
        reference.update({i: float(v) for i, v in pairs})
    matched = zip(found, best, strict=True)  # pragma: no mutate, equivalent: same len
    return {unit: m[0] for unit, m in matched}, reference, back.n
