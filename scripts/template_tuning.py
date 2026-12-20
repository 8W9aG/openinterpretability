"""Does instruction tuning move VERIFIED poles more on chat text than on plain text (#5126)?

The script reads the probes of each VERIFIED neuron pole of ``--base`` in four conditions.
The conditions are the base model and its ``-Instruct`` model, each on plain text and
inside the chat template. Both models read the same rendered template, the instruct
model's (``interference/template.py``). The scale rules are those of ``base_instruct.py``.
The four readings give three changes for each pole. They are the template's own effect,
the tuning's effect on plain text and the tuning's effect on chat text. The script also gives
each pole's base-to-instruct correlation on a plain sample and on a chat sample. It gives
each pole's mean strength on the template's own tokens too. It writes no record.

Three readings follow up the paper (#6285). The plain sample's windows are read again, each
as one user turn of the template. The template is then the only difference from the plain
correlation. The pole's maximum on those windows inside the template, over its maximum on
plain text, sets a second scale for each model. The probes are read inside the template again
with that scale, in the conditions ``base_chat_tset`` and ``instruct_chat_tset``. ``--slugs``
reads only the poles of an earlier run's file.

    uv run python scripts/template_tuning.py --device cpu \\
        --out papers/template-or-tuning/results.jsonl
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openinterpretability.interference.keep import (  # noqa: E402
    GATES,
    layer_columns,
    pearson,
    pole_max,
    readings,
    sample_stats,
    sample_windows,
    verified_records,
    wilson,
)
from openinterpretability.interference.template import (  # noqa: E402
    chat_columns,
    chat_sample,
    pole_mean,
    window_sample,
)

BASE = "Qwen/Qwen2.5-0.5B"
CONDITIONS = ("base_plain", "base_chat", "instruct_plain", "instruct_chat",
              "base_chat_tset", "instruct_chat_tset")  # fmt: skip
# Each comparison: its name, then the conditions before and after the change.
CHANGES = (("template", "base_plain", "base_chat"),
           ("tuning_plain", "base_plain", "instruct_plain"),
           ("tuning_chat", "base_chat", "instruct_chat"),
           ("template_tset", "base_plain", "base_chat_tset"),
           ("tuning_chat_tset", "base_chat_tset", "instruct_chat_tset"))  # fmt: skip


def progress(message: str, started: float) -> None:
    """Print one progress line to standard error, with the time since ``started``.

    Args:
        message: What has just finished.
        started: The ``time.monotonic()`` of the run's start.
    """
    click.echo(f"[{time.monotonic() - started:7.0f}s] {message}", err=True)


def binomial_p(k: int, n: int) -> float:
    """The two-sided exact binomial p-value of ``k`` of ``n`` at one half.

    Args:
        k: The count on one side.
        n: The count on both sides.

    Returns:
        The p-value, 1 when ``n`` is 0.

    Examples:
        >>> binomial_p(0, 0), round(binomial_p(1, 10), 4)
        (1.0, 0.0215)
    """
    if not n:
        return 1.0
    low = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(low + 1)) / 2**n)


def chat_stats(base, instruct, sample: list[dict], records: list) -> dict[str, dict]:
    """Each pole's correlation on the chat sample's text, and its strength on the template.

    Args:
        base: The base model's runner.
        instruct: The instruct model's runner.
        sample: The documents of :func:`chat_sample`.
        records: The VERIFIED records.

    Returns:
        ``{slug: {"pearson_chat", "template_base", "template_instruct"}}``.
    """
    wanted = _wanted(records)
    a = chat_columns(base, sample, wanted)
    b = chat_columns(instruct, sample, wanted)
    out = {}
    for r in records:
        ident = r.submission.identifier
        col = wanted[ident.layer].index(ident.neuron_idx)
        on_a, on_b = a[ident.layer], b[ident.layer]
        out[ident.slug] = {
            "pearson_chat": pearson(on_a["text"][:, col], on_b["text"][:, col]),
            "template_base": round(pole_mean(on_a["template"][:, col], ident.pole), 6),
            "template_instruct": round(pole_mean(on_b["template"][:, col], ident.pole), 6),
        }
    return out


def _wanted(records: list) -> dict[int, list[int]]:
    """The neurons of ``records``, by layer, each once, in the order of the records.

    Args:
        records: The VERIFIED records.

    Returns:
        ``{layer: [neuron, ...]}``.
    """
    wanted: dict[int, list[int]] = defaultdict(list)
    for r in records:
        ident = r.submission.identifier
        if ident.neuron_idx not in wanted[ident.layer]:
            wanted[ident.layer].append(ident.neuron_idx)
    return wanted


def matched_stats(base, instruct, batches, sample: list[dict], records: list) -> dict[str, dict]:
    """Each pole on the plain windows inside the template: a correlation and two scales (#6285).

    Args:
        base: The base model's runner.
        instruct: The instruct model's runner.
        batches: The plain sample's token-id batches.
        sample: The same windows as user turns, from :func:`window_sample`.
        records: The VERIFIED records.

    Returns:
        ``{slug: {"pearson_matched", "tset_base", "tset_instruct"}}``. ``tset_base`` is the
        pole's maximum on the base model inside the template over its maximum on the base
        model on plain text. ``tset_instruct`` is the instruct model's maximum inside the
        template over the same plain maximum. A scale is None when the plain maximum is 0.
    """
    wanted = _wanted(records)
    a = chat_columns(base, sample, wanted)
    b = chat_columns(instruct, sample, wanted)
    plain = {layer: layer_columns(base, batches, layer, n) for layer, n in wanted.items()}
    out = {}
    for r in records:
        ident = r.submission.identifier
        col = wanted[ident.layer].index(ident.neuron_idx)
        on_a, on_b = a[ident.layer]["text"][:, col], b[ident.layer]["text"][:, col]
        top = pole_max(plain[ident.layer][:, col], ident.pole)
        out[ident.slug] = {
            "pearson_matched": pearson(on_a, on_b),
            "tset_base": pole_max(on_a, ident.pole) / top if top > 0 else None,
            "tset_instruct": pole_max(on_b, ident.pole) / top if top > 0 else None,
        }
    return out


def compare(rows: list[dict]) -> list[dict]:
    """For each change, how many poles it moves on keep and on each rate, with paired tests.

    Args:
        rows: The ``pole`` rows. Only poles that keep on the base model as plain text count.

    Returns:
        One ``change`` row for each of :data:`CHANGES`. ``lost`` and ``gained`` count the
        poles whose keep flips, with an exact McNemar p. For each rate, ``down`` and ``up``
        count the poles whose rate falls or rises, with a sign-test p and the mean change.
    """
    poles = [r for r in rows if r["base_plain"]["passes"]]
    out = []
    for name, before, after in CHANGES:
        lost = sum(r[before]["passes"] and not r[after]["passes"] for r in poles)
        gained = sum(r[after]["passes"] and not r[before]["passes"] for r in poles)
        row = {"table": "change", "change": name, "before": before, "after": after,
               "poles": len(poles), "keep_before": sum(r[before]["passes"] for r in poles),
               "keep_after": sum(r[after]["passes"] for r in poles), "lost": lost,
               "gained": gained, "p_keep": round(binomial_p(lost, lost + gained), 6)}  # fmt: skip
        for gate in GATES:
            deltas = [r[after][gate] - r[before][gate] for r in poles]
            down, up = sum(d < 0 for d in deltas), sum(d > 0 for d in deltas)
            row[gate] = {"mean_change": round(sum(deltas) / len(deltas), 4), "down": down,
                         "up": up, "p_sign": round(binomial_p(down, down + up), 6)}  # fmt: skip
        out.append(row)
    return out


def summary(rows: list[dict], base_name: str) -> dict:
    """The ``summary`` row: the keep share in each condition, with a Wilson interval.

    Args:
        rows: The ``pole`` rows.
        base_name: The base model.

    Returns:
        The row.
    """
    poles = [r for r in rows if r["base_plain"]["passes"]]
    keeps = {c: sum(r[c]["passes"] for r in poles) for c in CONDITIONS}
    return {"table": "summary", "base": base_name, "instruct": f"{base_name}-Instruct",
            "poles": len(rows), "reproduced": len(poles), "keeps": keeps,
            "keep_ci95": {c: wilson(k, len(poles)) for c, k in keeps.items()}}  # fmt: skip


def only(records: list, slugs: Path | None) -> list:
    """The records whose poles have a ``pole`` row in ``slugs``, or every record with no file.

    Args:
        records: The VERIFIED records.
        slugs: An earlier results file of this script, or None.

    Returns:
        The records, in their order.
    """
    if slugs is None:
        return records
    rows = (json.loads(line) for line in slugs.read_text().splitlines() if line.strip())
    keep = {r["slug"] for r in rows if r.get("table") == "pole"}
    return [r for r in records if r.submission.identifier.slug in keep]


def pole_row(base, instruct, render, record, stats: dict) -> dict:
    """The ``pole`` row of one record: its readings in each of :data:`CONDITIONS`.

    Args:
        base: The base model's runner.
        instruct: The instruct model's runner.
        render: The tokenizer whose chat template renders each probe.
        record: The VERIFIED record.
        stats: The pole's ``ratio`` and ``pearson`` from ``sample_stats``, with the values of
            :func:`matched_stats` and :func:`chat_stats`. A scale that is None or 0 reads
            as 1, the base model's own scale on plain text.

    Returns:
        The row.
    """
    ident = record.submission.identifier
    ratio = stats["ratio"] or 1.0
    in_base, in_instruct = stats["tset_base"] or 1.0, stats["tset_instruct"] or 1.0
    return {
        "table": "pole", "slug": ident.slug, "layer": ident.layer, "pole": ident.pole,
        "base_plain": readings(base, record),
        "base_chat": readings(base, record, 1.0, chat=True, template=render),
        "instruct_plain": readings(instruct, record, ratio),
        "instruct_chat": readings(instruct, record, ratio, chat=True, template=render),
        "base_chat_tset": readings(base, record, in_base, chat=True, template=render),
        "instruct_chat_tset": readings(instruct, record, in_instruct, chat=True, template=render),
        "ratio": stats["ratio"], "pearson_plain": stats["pearson"],
        **{k: v for k, v in stats.items() if k not in ("ratio", "pearson")},
    }  # fmt: skip


@click.command()
@click.option("--wiki-dir", default="wiki", type=click.Path(file_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--device", default="cpu", show_default=True)
@click.option("--base", "base_name", default=BASE, show_default=True)
@click.option("--corpus", default="corpus.jsonl", show_default=True)
@click.option("--limit", type=int, default=None, help="Read only the first N poles: a timing test.")
@click.option(
    "--slugs",
    type=click.Path(dir_okay=False, exists=True, path_type=Path),
    default=None,
    help="Read only the poles of this earlier results file.",
)
def main(wiki_dir: Path, out: Path, device: str, base_name: str, corpus: str,
         limit: int | None, slugs: Path | None) -> None:  # fmt: skip
    """Read each VERIFIED pole in each condition of ``CONDITIONS``, and write the rows.

    Args:
        wiki_dir: The registry's wiki.
        out: The JSON Lines file to write.
        device: The device of the models.
        base_name: The base model. Its instruct model is ``<base>-Instruct``.
        corpus: The corpus of the two samples.
        limit: Read only this many poles, or every pole when None.
        slugs: An earlier results file. Only its ``pole`` rows' poles are read.
    """
    from openinterpretability.cli import _load_runner

    records = only(verified_records(wiki_dir, base_name), slugs)[:limit]
    started = time.monotonic()
    progress(f"{len(records)} poles of {base_name}", started)
    base = _load_runner(base_name, device, "float32", None)
    instruct = _load_runner(f"{base_name}-Instruct", device, "float32", None)
    render = instruct.tokenizer  # one template for both models
    batches = sample_windows(base.tokenizer, corpus=corpus)
    plain = sample_stats(base, instruct, batches, records)
    progress("plain sample read", started)
    windows = window_sample(render, base.tokenizer, batches)
    matched = matched_stats(base, instruct, batches, windows, records)
    progress("plain windows read inside the template", started)
    chat = chat_stats(base, instruct, chat_sample(render, base.tokenizer, corpus), records)
    progress("chat sample read", started)
    rows = []
    begun = time.monotonic()
    for i, record in enumerate(records, 1):
        slug = record.submission.identifier.slug
        stats = {**plain[slug], **matched[slug], **chat[slug]}
        rows.append(pole_row(base, instruct, render, record, stats))
        each = (time.monotonic() - begun) / i
        progress(f"pole {i}/{len(records)} {slug}: {each:.1f}s a pole, "
                 f"{each * (len(records) - i) / 60:.1f} min left", started)  # fmt: skip
    head = summary(rows, base_name)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in [head, *compare(rows), *rows]))
    click.echo(json.dumps(head))


if __name__ == "__main__":
    main()
