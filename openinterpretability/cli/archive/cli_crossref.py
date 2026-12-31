"""``open-interpretability crossref`` and ``open-interpretability aligned-latents``.

They compare neuron poles with published dictionaries. See
:mod:`openinterpretability.crossmodel.crossref`.
"""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import _load_runner, cli, wiki_dir_option
from openinterpretability.crossmodel.crossref import DEFAULT_PATH

out_option = click.option(
    "--out",
    "path",
    default=DEFAULT_PATH,
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="JSONL of alignment rows, one per pole and dictionary.",
)


@cli.command("crossref")
@wiki_dir_option()
@out_option
@click.option("-k", "k", default=5, show_default=True, help="Latents kept per side.")
@click.option("--device", default="auto", show_default=True, help="cpu, cuda, mps or auto.")
def crossref_command(wiki_dir, path, k, device):
    """Find the dictionary latents aligned with every archived neuron pole's weights.

    Covers each pole whose model has a dictionary preset at its layer. Resumes by
    skipping rows already in ``--out``. Inspects weights only without running text.

    \f
    Args:
        wiki_dir: Registry wiki directory holding archived neuron poles.
        path: Output JSONL path for alignment rows.
        k: Number of top aligned latents to keep per side.
        device: Compute device for loading model weights.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> args = ["--wiki-dir", str(tmp), "--out", str(tmp / "rows.jsonl")]
        >>> CliRunner().invoke(crossref_command, args).output.startswith("Aligned 0 pole")
        True
    """
    from openinterpretability.builder.archive.wiki import load_archive
    from openinterpretability.crossmodel.crossref import crossref, sort_rows

    def load(model_name, revision):
        """Load a float32 model runner for ``model_name`` at ``revision``.

        Args:
            model_name: Hugging Face model ID to load.
            revision: Model branch, tag, or commit hash.
        """
        return _load_runner(model_name, device, "float32", revision)

    wrote = crossref(load_archive(wiki_dir), load, path, k=k, echo=click.echo)
    if path.exists():
        sort_rows(path)
    click.echo(f"Aligned {wrote} pole–dictionary pairs → {path}")


@cli.command("aligned-latents")
@click.argument("slug")
@out_option
@wiki_dir_option()
def aligned_latents(slug, path, wiki_dir):
    """Show a pole's aligned latents with their descriptions.

    The pole is a slug such as Qwen--Qwen2.5-0.5B/L3/N12-positive. The descriptions come
    from this registry or Neuronpedia.

    \f
    Args:
        slug: Pole identifier such as ``Qwen--Qwen2.5-0.5B/L3/N12-positive``.
        path: JSONL file of alignment rows written by ``crossref``.
        wiki_dir: Registry wiki directory for local pole descriptions.

    Raises:
        click.ClickException: ``path`` has no row for ``slug``.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["toy/L0/N1-positive", "--out", "no-such-file.jsonl"]
        >>> CliRunner().invoke(aligned_latents, args).output
        'Error: no alignment rows for toy/L0/N1-positive in no-such-file.jsonl; run crossref\\n'
    """
    from openinterpretability.builder.archive.wiki import load_archive
    from openinterpretability.crossmodel.crossref import (
        describe,
        load_rows,
        neuronpedia_url,
        registry_explanations,
    )

    rows = load_rows(path).get(slug)
    if not rows:
        raise click.ClickException(f"no alignment rows for {slug} in {path}; run crossref")
    registry = registry_explanations(load_archive(wiki_dir))
    described = {
        (id(d["row"]), d["side"], d["match"].feature_idx): d for d in describe(rows, registry)
    }
    for row in rows:
        for side_name in ("writes", "reads"):
            side = getattr(row, side_name)
            if side is None:
                continue
            click.echo(
                f"{row.dictionary} {side_name} (chance {side.chance:.2f}, "
                f"best beats {side.percentile:.0%} of the layer's neurons)"
            )
            for m in side.matches:
                d = described.get((id(row), side_name, m.feature_idx))
                channel = f" {m.channel}" if m.channel and side_name == "reads" else ""
                text = (d and d["description"]) or ("below chance" if d is None else "—")
                if d and d["source"]:
                    text += f"  [{d['source']}]"
                url = neuronpedia_url(row, m.feature_idx)
                click.echo(f"  F{m.feature_idx:<6} {m.cosine:+.3f}{channel}  {text}")
                if url:
                    click.echo(f"          {url}")
