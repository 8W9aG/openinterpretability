"""Held-out windows and the arithmetic of detection, fuzzing and embedding scores.

The judge only ever sees a window's text. So each window is measured on its own, as
probes are, not inside the snippet that it was cut from. Labels always come from a new
measurement. So a task handed to a judge carries no activations, and a stored score can
be checked again (`open-interpretability reproduce`).
"""

from __future__ import annotations

import bisect
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import torch

from openinterpretability.core.explanation import (
    ControlScore,
    ExplanationScores,
    JudgeScore,
    ScoredWindow,
)
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.units import Unit

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class Window:
    """One held-out window: its text, tokens, strengths and marked tokens."""

    text: str
    tokens: list[str]
    activations: list[float]
    highlighted: tuple[int, ...] = ()
    start: int = 0  # 1 for a unit with a first-token floor (protocol 0.8)
    weight: float | None = None  # u/q of an importance-sampled inactive window (#3595)

    @property
    def peak(self) -> float:
        """Over the measured tokens."""
        return max(self.activations[self.start :], default=0.0)

    def hot(self, threshold: float) -> list[int]:
        """Return measured token positions at or above ``threshold``.

        Args:
            threshold: Activation floor at or above which a token counts as active.
        """
        return [i for i, a in enumerate(self.activations) if i >= self.start and a >= threshold]

    def cold(self, threshold: float) -> list[int]:
        """Return measured token positions below ``threshold``.

        Args:
            threshold: Activation ceiling below which a token counts as inactive.
        """
        return [i for i, a in enumerate(self.activations) if i >= self.start and a < threshold]


@dataclass(frozen=True)
class HeldOutSample:
    """The detection and fuzzing windows, and how many windows they were drawn from."""

    detection: list[Window]
    fuzzing: list[Window]
    quantile_edges: list[float]
    candidate_windows: int
    active_windows: int
    inactive_sampling: str = "uniform"


def cut_windows(runner: NeuronHookRunner, texts: Sequence[str], window_tokens: int) -> list[str]:
    """Split each text into consecutive ``window_tokens``-token pieces, decoded back to text.

    A trailing piece shorter than half a window is dropped, as are blank pieces.

    Args:
        runner: Hook runner providing the tokenizer.
        texts: Source documents to slice into fixed-length token windows.
        window_tokens: Number of tokens in each window.
    """
    tok = runner.tokenizer
    pieces = []
    for text in texts:
        ids = tok.encode(text, add_special_tokens=False)
        for start in range(0, len(ids), window_tokens):
            chunk = ids[start : start + window_tokens]
            if len(chunk) * 2 < window_tokens and start > 0:
                continue
            piece = tok.decode(chunk)
            if piece.strip():
                pieces.append(piece)
    return pieces


@torch.no_grad()
def measure_windows(
    runner: NeuronHookRunner,
    texts: Sequence[str],
    unit: Unit,
    *,
    batch_size: int = 16,
) -> list[Window]:
    """Measure per-token strengths of each text on its own, without surrounding context.

    Args:
        runner: Hook runner holding the target model and tokenizer.
        texts: Window texts to run independently through the model.
        unit: Audited unit whose per-token activation strengths to record.
        batch_size: Number of windows scored in one forward pass.
    """
    windows = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        encoded = runner.encode(batch)
        strengths = unit.strengths(runner, encoded).float()
        ids = encoded["input_ids"]
        mask = encoded.get("attention_mask", torch.ones_like(ids)).bool()
        for row, text in enumerate(batch):
            keep = mask[row]
            windows.append(
                Window(
                    text=text,
                    tokens=[runner.tokenizer.decode([i]) for i in ids[row][keep].tolist()],
                    activations=[round(v, 5) for v in strengths[row][keep].cpu().tolist()],
                    start=int(unit.skip_first),
                )
            )
    return windows


# How sample_heldout marks fuzzing decoys; recorded in each ExplanationScores.
DECOYS = "matched-shape"


def placed(rng: random.Random, shape: Sequence[int], free: Sequence[int]) -> list[int]:
    """Move ``shape``'s offsets to a random position where every mark lands in ``free``.

    A decoy that copies the real marks' count and spacing gives a judge no cue from them
    ("Scoring Explanations Without Reading Them", arXiv 2610.37676). If the shape fits
    nowhere, it falls back to as many marks drawn at random from ``free``.

    Args:
        rng: Random generator used to pick the shifted start position or fallback marks.
        shape: Token indices defining the count and relative spacing to preserve.
        free: Allowed candidate token indices where decoy marks may land.
    """
    if not shape:
        return []
    offsets = [i - shape[0] for i in sorted(shape)]
    allowed = set(free)
    starts = [s for s in sorted(allowed) if all(s + o in allowed for o in offsets)]
    if starts:
        start = rng.choice(starts)
        return [start + o for o in offsets]
    return rng.sample(list(free), min(len(free), len(shape)))


# The mix of the model-guided draw in "Beyond Top Activations" (arXiv 2506.07985): 20% of
# the proposal is uniform, so every inactive window keeps a chance to be drawn.
IMPORTANCE_GAMMA = 0.2
# Softmax temperature for the proxy scores. Sentence-encoder cosines of related and
# unrelated texts differ by about 0.3, so T = 0.1 gives related windows ~20 times the mass.
IMPORTANCE_TEMPERATURE = 0.1


def importance_sampling(model_name: str) -> str:
    """Return the ``inactive_sampling`` label of an importance draw with ``model_name``.

    Args:
        model_name: The sentence encoder that gives the proxy scores.
    """
    return f"importance:{model_name},gamma={IMPORTANCE_GAMMA},T={IMPORTANCE_TEMPERATURE}"


def importance_draw(
    rng: random.Random,
    proxy: Sequence[float],
    n: int,
    *,
    gamma: float = IMPORTANCE_GAMMA,
    temperature: float = IMPORTANCE_TEMPERATURE,
) -> list[tuple[int, float]]:
    """Draw ``n`` distinct indices from a mix of ``softmax(proxy / T)`` and uniform.

    The proposal is q = (1 − gamma)·softmax(proxy / temperature) + gamma·uniform. Each
    drawn index gets the weight u/q, with u = 1/N, so a weighted mean over the drawn
    windows estimates the mean over all N windows. The draw is without replacement, so
    that the judge never sees a window twice. The weights are those of the first draw,
    which is a good approximation while n is much smaller than N.

    Args:
        rng: Random generator for the draw.
        proxy: One score for each candidate. A higher score is more likely to be drawn.
        n: Number of indices to draw. At most ``len(proxy)`` are returned.
        gamma: Share of the proposal that is uniform.
        temperature: Softmax temperature applied to ``proxy``.

    Returns:
        ``(index, weight)`` pairs, in the order of the draw.
    """
    total = len(proxy)
    if total == 0:
        return []
    top = max(proxy)
    expo = [math.exp((p - top) / temperature) for p in proxy]
    norm = sum(expo)
    q = [(1 - gamma) * e / norm + gamma / total for e in expo]
    left, drawn = list(range(total)), []
    for _ in range(min(n, total)):
        pick = rng.choices(range(len(left)), weights=[q[i] for i in left])[0]
        index = left.pop(pick)
        drawn.append((index, 1 / (total * q[index])))
    return drawn


def _draw_inactive(
    rng: random.Random,
    inactive: Sequence[Window],
    n: int,
    proxy: Callable[[Sequence[str]], Sequence[float]] | None,
) -> list[Window]:
    """Draw ``n`` inactive windows: uniformly, or by ``proxy`` with their weights.

    Args:
        rng: Random generator for the draw.
        inactive: Candidate inactive windows.
        n: Number of windows to draw.
        proxy: Scores each window's text for the explanation, or ``None`` for a uniform draw.
    """
    if proxy is None:
        return rng.sample(list(inactive), min(len(inactive), n))
    scores = proxy([w.text for w in inactive])
    return [replace(inactive[i], weight=w) for i, w in importance_draw(rng, scores, n)]


def sample_heldout(
    runner: NeuronHookRunner,
    texts: Sequence[str],
    unit: Unit,
    threshold: float,
    *,
    seed: int,
    exclude: Sequence[str] = (),
    window_tokens: int = 32,
    max_windows: int = 4000,
    quantiles: int = 5,
    per_quantile: int = 5,
    inactive_proxy: Callable[[Sequence[str]], Sequence[float]] | None = None,
    inactive_sampling: str = "uniform",
) -> HeldOutSample:
    """Draw detection and fuzzing windows from ``texts`` containing no ``exclude``.

    Active windows (peak ≥ ``threshold``) are sorted by peak and split into ``quantiles``
    equal bins. Each bin gives ``per_quantile`` windows to detection and as many to
    fuzzing. So the weakest activations count as much as the top ones. Detection gets as
    many inactive windows as active ones. In half its active windows, fuzzing marks the
    active tokens. In the other half, it marks inactive tokens in the same shape: the same
    count and spacing, moved (:func:`placed`). It also adds half as many inactive windows,
    each marked in the shape of a random active window's tokens. With no active window at all,
    detection gets ``quantiles × per_quantile`` inactive ones and fuzzing none.

    With ``inactive_proxy``, detection's inactive windows come from :func:`importance_draw`
    and carry their weights, so that detection meets more of the windows that the
    explanation can wrongly call active (#3595). Fuzzing's inactive windows stay uniform.

    Args:
        runner: Hook runner holding the target model and tokenizer.
        texts: Corpus documents to cut into held-out candidate windows.
        unit: Audited unit whose activation strengths define active windows.
        threshold: Peak activation threshold separating active and inactive windows.
        seed: Random seed for shuffling candidates and drawing window samples.
        exclude: Substrings (such as top examples) whose containing documents are skipped.
        window_tokens: Number of tokens per cut window.
        max_windows: Maximum number of shuffled candidate windows to measure.
        quantiles: Number of equal-count peak-activation bins for stratified sampling.
        per_quantile: Target number of active windows per quantile for each task.
        inactive_proxy: Scores window texts for the explanation, or ``None`` to draw
            detection's inactive windows uniformly.
        inactive_sampling: The label recorded for the draw of the inactive windows.
    """
    rng = random.Random(seed)
    # A top example may be a window of a longer document: leave out the whole document.
    held_out = [t for t in texts if not any(e in t for e in exclude)]
    candidates = cut_windows(runner, held_out, window_tokens)
    rng.shuffle(candidates)
    measured = measure_windows(runner, candidates[:max_windows], unit)
    active = sorted((w for w in measured if w.peak >= threshold), key=lambda w: w.peak)
    inactive = [w for w in measured if w.peak < threshold]
    if not measured:
        raise ValueError("no held-out windows: every corpus snippet is a top example")
    if not active:  # the explanation can still be scored on false positives
        drawn = _draw_inactive(rng, inactive, quantiles * per_quantile, inactive_proxy)
        return HeldOutSample(drawn, [], [], len(measured), 0, inactive_sampling)
    n = len(active)
    bins = [active[i * n // quantiles : (i + 1) * n // quantiles] for i in range(quantiles)]
    edges = [b[0].peak for b in bins[1:] if b]

    detect_active, fuzz_active = [], []
    for members in bins:
        drawn = rng.sample(members, min(len(members), 2 * per_quantile))
        half = (len(drawn) + 1) // 2
        detect_active += drawn[:half]
        fuzz_active += drawn[half:]
    detection = detect_active + _draw_inactive(
        rng, inactive, len(detect_active), inactive_proxy
    )
    chosen = {w.text for w in detection}

    fuzzing = []
    shapes = [w.hot(threshold) for w in fuzz_active]
    for n, w in enumerate(fuzz_active):
        hot, cold = w.hot(threshold), w.cold(threshold)
        marks = hot if n % 2 == 0 or len(cold) < len(hot) else placed(rng, hot, cold)
        fuzzing.append(replace(w, highlighted=tuple(sorted(marks))))
    rest = [w for w in inactive if w.text not in chosen]
    for w in rng.sample(rest, min(len(rest), len(fuzz_active) // 2)):
        cold = list(range(w.start, len(w.tokens)))
        marks = placed(rng, rng.choice(shapes), cold)
        fuzzing.append(replace(w, highlighted=tuple(sorted(marks))))
    rng.shuffle(detection)
    rng.shuffle(fuzzing)
    return HeldOutSample(
        detection, fuzzing, edges, len(measured), len(active), inactive_sampling
    )


def label_windows(
    windows: Sequence[Window],
    threshold: float,
    edges: Sequence[float],
    *,
    fuzzing: bool,
    judged: Sequence[bool | None] | None = None,
    similarities: Sequence[float | None] | None = None,
    weights: Sequence[float | None] | None = None,
) -> list[ScoredWindow]:
    """Label each window as the judge should answer it, attaching answers if given.

    Args:
        windows: Measured windows to label.
        threshold: Activation threshold defining hot tokens.
        edges: Quantile boundary peaks used to assign each active window's quantile.
        fuzzing: Whether labels test exact highlight matches rather than window activity.
        judged: Optional judge decisions aligned with ``windows``.
        similarities: Optional embedding similarities aligned with ``windows``.
        weights: Optional importance weights aligned with ``windows``.
    """
    out = []
    for n, w in enumerate(windows):
        hot = set(w.hot(threshold))
        label = bool(hot) and set(w.highlighted) == hot if fuzzing else bool(hot)
        out.append(
            ScoredWindow(
                text=w.text,
                tokens=w.tokens,
                activations=w.activations,
                quantile=bisect.bisect_right(edges, w.peak) if hot else None,
                highlighted=list(w.highlighted),
                label=label,
                judged=judged[n] if judged is not None else None,
                similarity=similarities[n] if similarities is not None else None,
                weight=weights[n] if weights is not None else None,
            )
        )
    return out


def judge_score(windows: Sequence[ScoredWindow], quantiles: int) -> JudgeScore | None:
    """Return balanced accuracy of the judge's answers, or ``None`` if nothing was judged.

    Args:
        windows: Labeled windows carrying optional judge predictions.
        quantiles: Number of activation quantiles for per-quantile recall breakdown.
    """
    judged = [w for w in windows if w.judged is not None]
    pos = [w.judged for w in judged if w.label]
    neg = [w.judged for w in judged if not w.label]
    if not judged:
        return None
    tpr = sum(pos) / len(pos) if pos else None
    fpr = sum(neg) / len(neg) if neg else None
    rates = [r for r in (tpr, None if fpr is None else 1 - fpr) if r is not None]
    by_q: list[float | None] = []
    for q in range(quantiles):
        hits = [w.judged for w in judged if w.label and w.quantile == q]
        by_q.append(sum(hits) / len(hits) if hits else None)
    return JudgeScore(
        balanced_accuracy=sum(rates) / len(rates),
        true_positive_rate=tpr,
        false_positive_rate=fpr,
        recall_by_quantile=by_q,
        weighted_specificity=weighted_specificity(judged),
    )


def weighted_specificity(windows: Sequence[ScoredWindow]) -> float | None:
    """Return the importance-weighted share of inactive windows that the judge got right.

    The estimate is self-normalised: 1 − Σ w·judged / Σ w over the judged negative windows
    that have a weight. It estimates the specificity of a uniform draw (#3595).

    Args:
        windows: Labeled windows. Only judged negatives with a ``weight`` count.

    Returns:
        The weighted specificity, or ``None`` when no judged negative window has a weight.
    """
    neg = [w for w in windows if not w.label and w.judged is not None and w.weight is not None]
    if not neg:
        return None
    total = sum(w.weight for w in neg)
    return 1 - sum(w.weight for w in neg if w.judged) / total


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Return the Mann–Whitney U area under the ROC curve, or ``None`` with one class.

    Ties count half.

    Args:
        scores: Continuous predictor values aligned with ``labels``.
        labels: Ground-truth binary labels.
    """
    pos = [s for s, y in zip(scores, labels, strict=True) if y]
    neg = [s for s, y in zip(scores, labels, strict=True) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _balanced(pairs: Sequence[tuple[bool, bool]]) -> float | None:
    """Return balanced accuracy of ``(predicted, label)`` pairs, or ``None`` with one class.

    Args:
        pairs: Sequence of ``(predicted, label)`` boolean pairs.
    """
    pos = [p for p, y in pairs if y]
    neg = [not p for p, y in pairs if not y]
    if not pos or not neg:
        return None
    return (sum(pos) / len(pos) + sum(neg) / len(neg)) / 2


def _contiguous(marks: Sequence[int]) -> bool:
    """Return whether the marked tokens form one unbroken run.

    Args:
        marks: Highlighted token positions within a window.
    """
    return bool(marks) and max(marks) - min(marks) + 1 == len(marks)


def _best_cut(values: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Return the highest balanced accuracy of ``value >= cut`` across all observed cuts.

    Args:
        values: Numeric feature values for each window.
        labels: Ground-truth binary labels aligned with ``values``.
    """
    scores = [
        _balanced([(v >= c, y) for v, y in zip(values, labels, strict=True)]) for c in set(values)
    ]
    return max((s for s in scores if s is not None), default=None)


def explanation_free_baseline(detection, fuzzing) -> dict[str, float]:
    """Return explanation-free rules' balanced accuracy on scored windows (arXiv 2610.37676).

    Each cut is chosen on the same windows, so each number is an upper bound.

    Args:
        detection: Labeled detection windows.
        fuzzing: Labeled fuzzing windows.
    """
    out = {
        "detection_length": _best_cut(
            [len(w.tokens) for w in detection], [w.label for w in detection]
        ),
        "fuzzing_contiguous": _balanced([(_contiguous(w.highlighted), w.label) for w in fuzzing]),
        "fuzzing_count": _best_cut(
            [len(w.highlighted) for w in fuzzing], [w.label for w in fuzzing]
        ),
    }
    return {k: round(v, 6) for k, v in out.items() if v is not None}


def finalize_scores(scores: ExplanationScores) -> ExplanationScores:
    """Recompute the summary scores from the stored windows, labels, and answers.

    Args:
        scores: Explanation-score record whose stored windows to summarize.
    """
    det = scores.detection_windows
    sims = [w.similarity for w in det]
    emb = auroc(sims, [w.label for w in det]) if det and None not in sims else None
    return scores.model_copy(
        update={
            "detection": judge_score(det, scores.quantiles),
            "fuzzing": judge_score(scores.fuzzing_windows, scores.quantiles),
            "embedding_auroc": emb,
            "controls": [_control_scores(c, scores) for c in scores.controls],
            "rule_baseline": explanation_free_baseline(det, scores.fuzzing_windows),
        }
    )


def _control_scores(control: ControlScore, scores: ExplanationScores) -> ControlScore:
    """Score a control's answers against the real windows' labels.

    Args:
        control: Control arm holding detection and fuzzing judge decisions.
        scores: Parent explanation-score record supplying the ground-truth windows.
    """

    def judged(windows: Sequence[ScoredWindow], answers: Sequence[bool]):
        """Score one task's control answers against ``windows``.

        Args:
            windows: Real scored windows providing ground-truth labels and quantiles.
            answers: Control judge decisions aligned with ``windows``.
        """
        # Skip scoring when a control omitted a task or has a mismatched answer count.
        if len(answers) != len(windows):
            return None
        marked = [w.model_copy(update={"judged": a}) for w, a in zip(windows, answers, strict=True)]
        return judge_score(marked, scores.quantiles)

    return control.model_copy(
        update={
            "detection": judged(scores.detection_windows, control.detection_judged),
            "fuzzing": judged(scores.fuzzing_windows, control.fuzzing_judged),
        }
    )


def remeasure(scores: ExplanationScores, runner: NeuronHookRunner, unit: Unit):
    """Re-measure every window and re-derive labels and scores, keeping judge answers.

    Args:
        scores: Stored explanation-score record to re-measure.
        runner: Hook runner holding the model under reproduction.
        unit: Audited unit whose per-token activations to re-measure.
    """

    def redo(windows: Sequence[ScoredWindow], fuzzing: bool) -> list[ScoredWindow]:
        """Re-measure and re-label one task's windows while preserving highlights.

        Args:
            windows: Stored windows for detection or fuzzing.
            fuzzing: Whether labels check highlighted tokens rather than peak activity.
        """
        fresh = measure_windows(runner, [w.text for w in windows], unit)
        pairs = zip(fresh, windows, strict=True)
        # Preserve stored highlights so fuzzing labels check the exact marks the judge saw.
        fresh = [replace(f, highlighted=tuple(w.highlighted)) for f, w in pairs]
        return label_windows(
            fresh,
            scores.threshold,
            scores.quantile_edges,
            fuzzing=fuzzing,
            judged=[w.judged for w in windows],
            similarities=[w.similarity for w in windows],
            weights=[w.weight for w in windows],
        )

    return finalize_scores(
        scores.model_copy(
            update={
                "detection_windows": redo(scores.detection_windows, False),
                "fuzzing_windows": redo(scores.fuzzing_windows, True),
            }
        )
    )


def embedding_similarities(model_name: str, query: str, texts: Sequence[str]) -> list[float]:
    """Return cosine similarity between ``query`` and each text from a sentence encoder.

    Args:
        model_name: Hugging Face repository id of the sentence encoder.
        query: Explanation text to compare against each window.
        texts: Window texts to score against ``query``.
    """
    emb = embed(model_name, [query, *texts])
    return [round(float(v), 6) for v in emb[1:] @ emb[0]]


@torch.no_grad()
def embed(model_name: str, texts: Sequence[str]) -> torch.Tensor:
    """Return the unit-length, mean-pooled sentence-encoder vector of each text.

    Args:
        model_name: The Hugging Face repo of the encoder.
        texts: The texts, encoded in batches of 32.

    Returns:
        One row for each text. The dot product of two rows is their cosine.
    """
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    vectors = []
    for start in range(0, len(texts), 32):
        enc = tokenizer(
            list(texts[start : start + 32]), padding=True, truncation=True, return_tensors="pt"
        )
        hidden = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        vectors.append((hidden * mask).sum(1) / mask.sum(1).clamp(min=1))
    return torch.nn.functional.normalize(torch.cat(vectors), dim=-1)
