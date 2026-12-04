"""Sister heads across models (`open-interpretability head-sisters`, #4438).

This takes every VERIFIED head of a model. It finds the heads of another model whose
strength over the corpus correlates best with it, as :mod:`openinterpretability.sisters`
does for poles. Each match has its own best partner back in the first model, and a
rotated-head reference (:mod:`openinterpretability.harness.head_sisters`). Rows go to
``docs/analyses/sister-heads.jsonl``, one per head and other model.

A *sister* is a mutual best match above the rotated reference: a candidate for the same
behaviour in both models. A row is observational evidence for that. Reported, not gated.

A model has few heads, so a mutual best match can come by chance. The null of the mutual
test (#7745) shifts the other model's rows inside each text (:func:`.shift_rows`). Then it
takes the mutual test again. Each pair gets a fixed number of seeded shifts. Each row keeps
the shifts in which its head had a mutual best match. :func:`pair_null` compares a pair's
count of mutual matches with its count in each shift.
"""

from __future__ import annotations

import gc
import hashlib
import os
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from openinterpretability.core.identifiers import model_slug
from openinterpretability.core.strict import StrictModel

DEFAULT_PATH = Path("docs/analyses/sister-heads.jsonl")
NULL_SHIFTS = 100  # shifts per pair for the null of the mutual test (#7745)


class HeadSisterMatch(StrictModel):
    """A head of the other model, and how its strength correlates with the source head's.

    ``back_slug`` is its best partner among all of the source model's heads.
    """

    layer: int
    head_idx: int
    pearson: float
    back_slug: str
    back_pearson: float


class HeadSisterRow(StrictModel):
    """One VERIFIED head against one other model.

    ``matches`` are its best-correlated heads there, strongest first. ``rotated`` is the
    best correlation that it reaches with a pseudo-head of a random rotation of the first
    match's layer. ``tokens`` positions were paired. They are the share ``coverage`` of the
    source model's positions, with each text's first token left out.

    ``null_hits`` are the shifts, of ``null_shifts``, in which the head had a mutual best
    match (:func:`null_hits`). A row from before the null has ``null_shifts`` 0.
    """

    slug: str
    other: str
    model_revision: str | None
    other_revision: str | None
    corpus: str
    corpus_sha256: str
    tokens: int
    coverage: float
    matches: list[HeadSisterMatch]
    rotated: float
    layers: int
    other_layers: int
    null_shifts: int = 0
    null_hits: list[int] = []

    @property
    def mutual(self) -> bool:
        """Whether the best match's best partner back is this head."""
        return bool(self.matches) and self.matches[0].back_slug == self.slug

    @property
    def sister(self) -> HeadSisterMatch | None:
        """The best match, if its best partner back is this head and it beats ``rotated``."""
        if not self.mutual or self.matches[0].pearson <= self.rotated:
            return None
        return self.matches[0]


def load_rows(path: Path | None = DEFAULT_PATH) -> list[HeadSisterRow]:
    """The rows in ``path``, or none if it doesn't exist.

    Args:
        path: The JSONL of rows.

    Returns:
        Every row, in the file's order.

    >>> load_rows(getfixture("tmp_path") / "missing.jsonl")
    []
    """
    if path is None or not Path(path).exists():
        return []
    lines = Path(path).read_text().splitlines()
    return [HeadSisterRow.model_validate_json(line) for line in lines if line.strip()]


def verified_heads(records: Sequence, errata: Sequence, model_name: str) -> dict:
    """``{slug: (identifier, revisions)}`` for each VERIFIED head of ``model_name``.

    Args:
        records: The registry's records.
        errata: Its errata, which decide the standings, as on the site.
        model_name: The model.

    Returns:
        Each VERIFIED head, and a count of the model revisions its records pin.

    >>> verified_heads([], [], "gpt2")
    {}
    """
    from openinterpretability.builder.tree import build_tree

    revisions: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        ident = r.submission.identifier
        prov = r.submission.provenance
        revisions[ident.slug][prov.model_revision if prov else None] += 1
    out = {}
    for model in build_tree(records, errata):
        for layer in model.layers if model.name == model_name else ():
            for node in layer.units:
                for standing in node.standings.values() if node.is_head else ():
                    if standing.verified:
                        ident = standing.lead.record.submission.identifier
                        out[ident.slug] = (ident, revisions[ident.slug])
    return out


def pinned(revisions: Counter) -> str | None:
    """The revision that the most records pin, or None if none pins one.

    Args:
        revisions: A count of revisions, with None for a record that pins none.

    Returns:
        The commonest revision.

    >>> pinned(Counter({"a": 1, "b": 2, None: 5}))
    'b'
    """
    found = [(n, r) for r, n in revisions.items() if r is not None]
    return max(found)[1] if found else None


def matches_of(column: int, s_a, s_b, heads: tuple[int, int], prefix: str, k: int) -> list:
    """The ``k`` heads of the other model whose strength best tracks one source head's.

    Args:
        column: The source head's column of ``s_a``.
        s_a: ``[n, layers × heads]`` strengths of the source model.
        s_b: The same of the other model, over the same positions.
        heads: The heads per layer of the source model and of the other model.
        prefix: The source model's slug, for the partners back.
        k: How many matches to keep.

    Returns:
        :class:`HeadSisterMatch` objects, strongest first.

    >>> import torch
    >>> s = torch.eye(2)
    >>> matches_of(0, s, s, (2, 1), "m", 1)[0].back_slug
    'm/L0/H0'
    """
    from openinterpretability.harness.head_sisters import head_of, pearson

    forward = pearson(s_a[:, [column]], s_b)[0]
    top = forward.topk(min(k, forward.numel()))
    back = pearson(s_b[:, top.indices], s_a)  # [k, source columns]
    out = []
    values, indices = top.values.tolist(), top.indices.tolist()
    for i, r in enumerate(values):
        layer, head = head_of(indices[i], heads[1])
        partner, back_r = int(back[i].argmax()), float(back[i].max())
        b_layer, b_head = head_of(partner, heads[0])
        out.append(HeadSisterMatch(
            layer=layer, head_idx=head, pearson=round(r, 4),
            back_slug=f"{prefix}/L{b_layer}/H{b_head}", back_pearson=round(back_r, 4),
        ))  # fmt: skip
    return out


def head_sisters(records, load_runner: Callable, load_reader: Callable, out: Path,
                 texts: Sequence[str], todo: Sequence[tuple[str, str]], *, corpus: str,
                 corpus_sha256: str, errata: Sequence, k: int = 5, shifts: int = NULL_SHIFTS,
                 echo: Callable[[str], None] = print) -> dict[tuple[str, str], int]:  # fmt: skip
    """Add a row to ``out`` for each VERIFIED head without one yet, for each pair.

    Each model is read once (:func:`measure`), at the revision that its head records pin
    most often. Then each pair takes the rows of the positions it shares. Each new row gets
    the null of the mutual test (:func:`null_hits`). A row already in ``out`` without a null
    gets one too, if it is of the same corpus. Its matches and ``rotated`` stay as they are.

    Args:
        records: The registry's records.
        load_runner: Loads a model: ``load_runner(name, revision)``.
        load_reader: Loads only its tokenizer and config, for :func:`.sisters.tokenize`.
        out: The JSONL of rows. Heads with a row there for the pair are skipped.
        texts: The corpus that both models read.
        todo: ``(model, other)`` pairs. The rows of a pair are for ``other``.
        corpus: The corpus's name, for the rows.
        corpus_sha256: Its hash.
        errata: The registry's errata.
        k: Matches kept per head.
        shifts: Shifts per pair for the null.
        echo: Where progress goes.

    Returns:
        How many new rows each pair got.
    """
    rows = load_rows(out)  # a rerun resumes
    plans = []
    for source, other in todo:
        mine = [i for i, r in enumerate(rows) if r.other == other and _source_of(r) == source]
        have = {rows[i].slug for i in mine}
        heads = {s: v for s, v in verified_heads(records, errata, source).items() if s not in have}
        bare = [i for i in mine if not rows[i].null_shifts]
        # A null from another corpus would not be the null of the row's matches.
        if other_corpus := [i for i in bare if rows[i].corpus_sha256 != corpus_sha256]:
            echo(f"{len(other_corpus)} rows of {source} against {other} are of another "
                 "corpus: their null is left out")  # fmt: skip
        plans.append((source, other, heads, [i for i in bare if i not in other_corpus]))
    # Only the models of a pair with heads left to match, or rows left to fill, are read.
    names = sorted({m for s, o, heads, fill in plans if heads or fill for m in (s, o)})
    measured = {}
    for name in names:
        echo(f"Reading the corpus with {name}")
        measured[name] = measure(name, _revision_of(records, name), load_runner, load_reader, texts)
    wrote = {pair: 0 for pair in todo}
    common = {"corpus": corpus, "corpus_sha256": corpus_sha256}
    for source, other, heads, fill in plans:  # each pair is written, so a stopped run keeps it
        if not (heads or fill):
            continue
        a, b = measured[source], measured[other]
        hits = null_hits(a, b, shifts)
        for i in fill:
            rows[i] = _with_null(rows[i], a.heads, shifts, hits)
        if fill:
            echo(f"Filled the null of {len(fill)} rows of {source} against {other}")
        if heads:
            echo(f"{len(heads)} VERIFIED heads of {source} against {other}")
            new = pair_rows(heads, a, b, k, common)
            rows += [_with_null(row, a.heads, shifts, hits) for row in new]
        _write(out, rows)
        wrote[(source, other)] = len(heads)
    return wrote


def _with_null(row: HeadSisterRow, heads: int, shifts: int, hits: list) -> HeadSisterRow:
    """``row`` with the null of its head.

    Args:
        row: A row.
        heads: The source model's heads per layer.
        shifts: The shifts of the null.
        hits: The shifts with a mutual match, per strength column (:func:`null_hits`).
    """
    column = _column(row.slug, heads)
    return row.model_copy(update={"null_shifts": shifts, "null_hits": hits[column]})


def _source_of(row: HeadSisterRow) -> str:
    """The slug of the source model of ``row``: its slug without the layer and head.

    Args:
        row: A row.
    """
    return row.slug.rsplit("/", 2)[0]


def _column(slug: str, heads: int) -> int:
    """The strength column of the head that ``slug`` names.

    Args:
        slug: A head's slug, ``model/L<layer>/H<head>``.
        heads: The model's heads per layer.

    Returns:
        ``layer × heads + head``.

    >>> _column("m--x/L2/H3", 4)
    11
    """
    layer, head = slug.rsplit("/", 2)[1:]
    return int(layer[1:]) * heads + int(head[1:])


def _write(out: Path, rows: Sequence[HeadSisterRow]) -> None:
    """Write ``rows`` to ``out``, all at once, so a reader sees the old file or the new one.

    Args:
        out: The JSONL of rows.
        rows: Every row, in order.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("".join(row.model_dump_json() + "\n" for row in rows))
    tmp.replace(out)


def null_seed(source: str, other: str) -> int:
    """The seed of a pair's shifts, so that a rerun draws the same ones.

    Args:
        source: The source model.
        other: The other model.

    Returns:
        A 64-bit seed.

    >>> null_seed("a", "b") == null_seed("a", "b") != null_seed("b", "a")
    True
    """
    digest = hashlib.sha256(f"open-interpretability head-sisters null {source} {other}".encode())
    return int.from_bytes(digest.digest()[:8])


def null_hits(a: Measured, b: Measured, shifts: int) -> list[list[int]]:
    """For each head of ``a``, the shifts in which it has a mutual best match in ``b``.

    Each shift turns ``b``'s rows inside each text (:func:`.shift_rows`). The same shifts
    serve every head of the pair, so the count of mutual heads in one shift is exact.

    Args:
        a: The source model's reading.
        b: The other model's reading.
        shifts: How many shifts.

    Returns:
        One list of shift indices per strength column of ``a``.
    """
    import torch

    from openinterpretability.harness import head_sisters as hs

    rows_a, rows_b = hs.paired_rows(a.tokens, b.tokens)
    s_a, s_b = a.strengths[rows_a], b.strengths[rows_b]
    sizes = hs.paired_sizes(a.tokens, b.tokens)
    generator = torch.Generator().manual_seed(null_seed(a.name, b.name))
    hits: list[list[int]] = [[] for _ in range(s_a.shape[1])]
    for shift in range(shifts):
        found = hs.mutual_heads(s_a, s_b[hs.shift_rows(sizes, generator)])
        for column in found.nonzero().flatten().tolist():
            hits[column].append(shift)
    return hits


@dataclass(frozen=True)
class PairNull:
    """One pair's mutual best matches, against the null of the mutual test.

    ``expected`` is the mean count of mutual heads over the shifts. ``p`` is the share of
    the shifts, with the observation counted as one more, whose count is at least
    ``mutual``.
    """

    source: str
    other: str
    heads: int
    mutual: int
    sisters: int
    expected: float
    p: float


def pair_null(rows: Sequence[HeadSisterRow]) -> list[PairNull]:
    """Each pair's count of mutual best matches, against its count in each shift.

    Only rows with a null count. A pair whose rows have different numbers of shifts uses
    the shifts that every row has.

    Args:
        rows: The rows (:func:`load_rows`).

    Returns:
        One :class:`PairNull` per pair, in the order of the rows.

    >>> pair_null([])
    []
    """
    groups: dict[tuple[str, str], list[HeadSisterRow]] = defaultdict(list)
    for row in rows:
        if row.null_shifts:
            groups[(_source_of(row), row.other)].append(row)
    out = []
    for (source, other), group in groups.items():
        shifts = min(row.null_shifts for row in group)
        count = Counter(hit for row in group for hit in row.null_hits if hit < shifts)
        mutual = sum(row.mutual for row in group)
        above = sum(count[shift] >= mutual for shift in range(shifts))
        out.append(PairNull(
            source, other, len(group), mutual, sum(row.sister is not None for row in group),
            round(sum(count.values()) / shifts, 2), round((1 + above) / (1 + shifts), 4),
        ))  # fmt: skip
    return out


def _revision_of(records: Sequence, name: str) -> str | None:
    """The revision that most of ``name``'s head records pin.

    Args:
        records: The registry's records.
        name: The model.
    """
    count: Counter = Counter()
    for r in records:
        ident, prov = r.submission.identifier, r.submission.provenance
        if ident.kind == "attn_head" and ident.model_name == name:
            # Each record adds the same, so a larger step picks the same revision.
            count[prov.model_revision if prov else None] += 1  # pragma: no mutate, equivalent
    return pinned(count)


@dataclass
class Measured:
    """One model's reading of the corpus: its tokens, and its heads' strengths."""

    name: str
    revision: str | None
    tokens: list
    strengths: object  # [positions, layers × heads]
    rotated: object  # the same, for each layer's rotated pseudo-heads
    layers: int
    heads: int


def measure(name: str, revision: str | None, load_runner, load_reader, texts) -> Measured:
    """Read ``texts`` with model ``name``, and take every head's strength.

    Args:
        name: The model.
        revision: Its revision, or None for the latest.
        load_runner: Loads a model: ``load_runner(name, revision)``.
        load_reader: Loads its tokenizer and config.
        texts: The corpus.

    Returns:
        The model's :class:`Measured` reading. The model is freed after it.
    """
    from openinterpretability.harness import head_sisters as hs
    from openinterpretability.harness.sister_passes import _revision
    from openinterpretability.harness.sisters import tokenize

    reader = load_reader(name, revision)
    tokens = [tokenize(reader, t) for t in texts]
    runner = load_runner(name, revision)
    strengths, rotated = hs.head_strengths(runner, hs.model_docs(tokens), name)
    found = Measured(name, _revision(runner), tokens, strengths, rotated, runner.n_layers,
                     runner.n_heads)  # fmt: skip
    del runner
    gc.collect()
    return found


def pair_rows(heads: dict, a: Measured, b: Measured, k: int, common: dict) -> list:
    """The rows of one pair: each source head's matches, and the rotated reference.

    Args:
        heads: The source model's heads to match (:func:`verified_heads`).
        a: The source model's reading.
        b: The other model's reading.
        k: Matches kept per head.
        common: The corpus fields of every row.

    Returns:
        One :class:`HeadSisterRow` per head, by slug.
    """
    from openinterpretability.harness.head_sisters import paired_rows, pearson

    rows_a, rows_b = paired_rows(a.tokens, b.tokens)
    s_a, s_b, r_b = a.strengths[rows_a], b.strengths[rows_b], b.rotated[rows_b]
    fields = common | {
        "other": b.name, "model_revision": a.revision, "other_revision": b.revision,
        "tokens": len(rows_a), "coverage": round(len(rows_a) / max(len(a.strengths), 1), 4),
        "layers": a.layers, "other_layers": b.layers,
    }  # fmt: skip
    out = []
    for slug, (ident, _) in sorted(heads.items()):
        column = ident.layer * a.heads + ident.head_idx
        found = matches_of(column, s_a, s_b, (a.heads, b.heads), model_slug(a.name), k)
        pseudo = r_b[:, found[0].layer * b.heads : (found[0].layer + 1) * b.heads]
        best = float(pearson(s_a[:, [column]], pseudo).max())
        out.append(HeadSisterRow(slug=slug, matches=found, rotated=round(best, 4), **fields))
    return out
