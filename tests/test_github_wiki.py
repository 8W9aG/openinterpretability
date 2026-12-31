"""The export of the registry's pages to a GitHub Wiki checkout (archive/github_wiki.py, #3253)."""

from datetime import UTC, datetime, timedelta
from pathlib import PurePosixPath

import pytest

from openinterpretability.builder.archive import github_wiki as gw
from openinterpretability.builder.archive.wiki import (
    archive_record,
    experiment_id,
    write_experiment_page,
    write_stop_page,
)
from openinterpretability.core.analysis.draws import UnauditableDraw
from openinterpretability.core.identifiers import NeuronIdentifier
from openinterpretability.core.schemas import ExperimentProvenance

REPO = "https://github.com/o/r"
BLOB = f"{REPO}/blob/main"


def _stop(model: str = "Qwen/Qwen2.5-0.5B", layer: int = 3, neuron: int = 9) -> UnauditableDraw:
    return UnauditableDraw(
        identifier=NeuronIdentifier(
            model_name=model, layer=layer, neuron_idx=neuron, pole="positive"
        ),
        outcome="dead",
        proven_dead=True,
        provenance=ExperimentProvenance(
            dtype="float32",
            corpus="corpus.jsonl",
            corpus_sha256="ab" * 32,
            n_snippets=1,
            tokens_scanned=100,
            selection="manual",
            harness_version="test",
        ),
        timestamp=datetime(2026, 11, 2, 12, tzinfo=UTC),
    )


def _other(record):
    """A second record: another unit, a day later, in another layer."""
    sub = record.submission
    ident = sub.identifier.model_copy(update={"layer": 5, "neuron_idx": 11})
    return record.model_copy(
        update={
            "submission": sub.model_copy(update={"identifier": ident}),
            "verdict": record.verdict.model_copy(
                update={"timestamp": record.verdict.timestamp + timedelta(days=1)}
            ),
        }
    )


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "PROTOCOL.md").write_text("# Protocol\n")
    return root


def test_page_names_are_flat_and_unique():
    slug = "Qwen--Qwen2.5-0.5B/L13/N1706-positive"
    assert gw.flat_name(slug) == "Qwen--Qwen2.5-0.5B-L13-N1706-positive"
    assert gw.experiment_page_name(slug, "20261020T224903Z") == (
        "Qwen--Qwen2.5-0.5B-L13-N1706-positive-20261020T224903Z"
    )
    assert gw.stop_page_name(slug, "20261020T224903Z") == (
        "Stop-Qwen--Qwen2.5-0.5B-L13-N1706-positive-20261020T224903Z"
    )
    assert gw.layer_page_name("Qwen--Qwen2.5-0.5B", 13) == "Qwen--Qwen2.5-0.5B-L13"


@pytest.mark.parametrize(
    ("path", "name"),
    [
        ("README.md", "Home"),
        ("experiments/m/L1/N2-positive/README.md", "m-L1-N2-positive"),
        ("experiments/m/L1/N2-positive/20261001T120000Z.md", "m-L1-N2-positive-20261001T120000Z"),
        ("stops/m/L1/N2-positive/20261001T120000Z.md", "Stop-m-L1-N2-positive-20261001T120000Z"),
        ("experiments/m/L1/N2-positive/20261001T120000Z.json", None),  # a record, not a page
        ("experiments/README.md", None),  # no unit
        ("docs/m/L1/x.md", None),  # not a page directory
        ("other.md", None),
    ],
)
def test_page_name_maps_each_page_path_and_nothing_else(path, name):
    assert gw.page_name(PurePosixPath(path)) == name


def test_page_name_of_an_empty_path_is_none():
    assert gw.page_name(PurePosixPath(".md")) is None
    assert gw.page_name(PurePosixPath("")) is None


def _unit(repo):
    unit = repo / "wiki" / "experiments" / "m" / "L1" / "N2-positive"
    unit.mkdir(parents=True)
    (unit / "20261001T120000Z.json").write_text("{}")
    return unit


def test_rewrite_links_turns_pages_into_names_and_files_into_links_on_main(repo):
    _unit(repo)
    page_dir = "wiki/experiments/m/L1/N2-positive"
    text = (
        "[history](README.md) [home](../../../../README.md) [same](20261001T120000Z.md#probes) "
        "[record](20261001T120000Z.json) [protocol](../../../../../docs/PROTOCOL.md#rule)"
    )
    (repo / "wiki" / "README.md").write_text("home")
    out = gw.rewrite_links(text, page_dir, repo, "wiki", REPO + "/")
    assert out == (
        "[history](m-L1-N2-positive) [home](Home) [same](m-L1-N2-positive-20261001T120000Z#probes) "
        f"[record]({BLOB}/wiki/experiments/m/L1/N2-positive/20261001T120000Z.json) "
        f"[protocol]({BLOB}/docs/PROTOCOL.md#rule)"
    )


def test_rewrite_links_leaves_data_and_absolute_links_alone(repo):
    _unit(repo)
    text = (
        "[a](https://x.org/p) [b](#anchor) [c](mailto:a@b.c) [d](/rooted.md) "
        "[e](./guide.md) [f](../../../../../../outside.md) [g](../../../../../..)"
    )
    assert gw.rewrite_links(text, "wiki/experiments/m/L1/N2-positive", repo, "wiki", REPO) == text


def test_rewrite_links_names_a_file_outside_the_registry_root_by_its_path(repo):
    (repo / "wiki").mkdir()
    (repo / "docs" / "README.md").write_text("docs")
    out = gw.rewrite_links("[d](../docs/README.md)", "wiki", repo, "wiki", REPO)
    assert out == f"[d]({BLOB}/docs/README.md)"


def test_strip_front_matter():
    assert gw.strip_front_matter("---\na: 1\n---\n\n# Title\n") == "# Title\n"
    assert gw.strip_front_matter("# Title\n") == "# Title\n"
    assert gw.strip_front_matter("---\na: 1\n# never closed\n") == "---\na: 1\n# never closed\n"


def test_discussion_reads_the_section_after_its_heading():
    assert gw.discussion("# T\n\n## Discussion\n\nNote.\n") == "Note.\n"
    assert gw.discussion("## Discussion\n\nNote.\n") == "Note.\n"
    assert gw.discussion("# T\n\nNo section.\n") is None


def test_export_writes_flat_pages_indexes_and_a_sidebar(record, repo):
    wiki = repo / "wiki"
    out = repo.parent / "out"
    write_experiment_page(record, wiki)
    other = _other(record)
    archive_record(other, wiki)  # a record whose page is not in the repository
    write_stop_page(_stop(), wiki)

    result = gw.export_github_wiki(wiki, out, REPO)

    unit = gw.flat_name(record.submission.identifier.slug)
    other_unit = gw.flat_name(other.submission.identifier.slug)
    page = f"{unit}-{experiment_id(record)}"
    rendered = f"{other_unit}-{experiment_id(other)}"
    stop = "Stop-Qwen--Qwen2.5-0.5B-L3-N9-positive-20261102T120000Z"
    assert sorted(result.created) == sorted([page, rendered, stop])
    assert sorted(result.regenerated) == sorted(
        [unit, other_unit, "Home", "Qwen--Qwen2.5-0.5B-L3", "Qwen--Qwen2.5-0.5B-L5", "_Sidebar"]
    )

    text = (out / f"{page}.md").read_text()
    assert not text.startswith("---")  # front matter is not shown on the wiki
    assert f"]({unit})" in text and "](Home)" in text
    assert f"]({BLOB}/wiki/experiments/{record.submission.identifier.slug}/" in text
    assert "## Discussion" in (out / f"{rendered}.md").read_text()
    assert "](Home)" in (out / f"{stop}.md").read_text()

    home = (out / "Home.md").read_text()
    assert f"]({page})" in home and f"]({unit})" in home
    assert f"]({BLOB}/docs/PROTOCOL.md)" in home
    assert home.rstrip().endswith(gw.GENERATED.rstrip())

    history = (out / f"{unit}.md").read_text()
    assert f"]({page})" in history
    assert "edits to this file are overwritten" not in history
    assert history.endswith(f"{gw.DISCUSSION}\n\n{gw.NO_DISCUSSION}")

    layer = (out / "Qwen--Qwen2.5-0.5B-L3.md").read_text()
    assert f"]({unit})" in layer and "VERIFIED" in layer and "](Home)" in layer
    sidebar = (out / "_Sidebar.md").read_text()
    assert (
        "[L3](Qwen--Qwen2.5-0.5B-L3) · [L5](Qwen--Qwen2.5-0.5B-L5)" in sidebar
        and "**Qwen--Qwen2.5-0.5B**" in sidebar
    )


def test_a_layer_page_escapes_the_hypothesis_for_its_table(record, repo):
    sub = record.submission.model_copy(update={"natural_language_explanation": "a | b\nc"})
    write_experiment_page(record.model_copy(update={"submission": sub}), repo / "wiki")
    gw.export_github_wiki(repo / "wiki", repo.parent / "out", REPO)
    assert "a \\| b ⏎ c" in (repo.parent / "out" / "Qwen--Qwen2.5-0.5B-L3.md").read_text()


def test_a_layer_page_lists_its_units_by_slug_under_a_table_header(record, repo):
    wiki, out = repo / "wiki", repo.parent / "out"
    sub = record.submission
    ident = sub.identifier.model_copy(update={"neuron_idx": 20})
    newer = record.model_copy(
        update={
            "submission": sub.model_copy(update={"identifier": ident}),
            "verdict": record.verdict.model_copy(
                update={"timestamp": record.verdict.timestamp + timedelta(days=1)}
            ),
        }
    )
    write_experiment_page(record, wiki)
    write_experiment_page(newer, wiki)  # newest first, so N20 comes before N117 in the entries
    gw.export_github_wiki(wiki, out, REPO)
    lines = (out / "Qwen--Qwen2.5-0.5B-L3.md").read_text().splitlines()
    header = lines.index("| Unit | Latest status | Hypothesis |")
    assert lines[header + 1] == "| --- | --- | --- |"
    units = [gw.flat_name(r.submission.identifier.slug) for r in (record, newer)]
    rows = lines[header + 2 : header + 4]
    assert [row.split("](")[1].split(")")[0] for row in rows] == sorted(units)
    assert (out / "_Sidebar.md").read_text() == (
        "**[Home](Home)**\n\n**Qwen--Qwen2.5-0.5B**  \n"
        "[L3](Qwen--Qwen2.5-0.5B-L3)\n\n" + gw.GENERATED
    )


def test_export_keeps_wiki_edits_to_pages_and_discussions(record, repo):
    wiki, out = repo / "wiki", repo.parent / "out"
    write_experiment_page(record, wiki)
    gw.export_github_wiki(wiki, out, REPO, repo_root=repo)
    unit = gw.flat_name(record.submission.identifier.slug)
    page = out / f"{unit}-{experiment_id(record)}.md"
    page.write_text("edited on the wiki\n")
    history = out / f"{unit}.md"
    history.write_text(history.read_text().replace(gw.NO_DISCUSSION, "A reader's note.\n"))

    result = gw.export_github_wiki(wiki, out, REPO, repo_root=repo)

    assert result.created == []
    assert page.read_text() == "edited on the wiki\n"
    assert history.read_text().endswith(f"{gw.DISCUSSION}\n\nA reader's note.\n")


def test_export_renders_a_stop_page_that_is_not_in_the_repository(repo):
    wiki = repo / "wiki"
    stop_md = write_stop_page(_stop(), wiki)
    stop_md.unlink()
    gw.export_github_wiki(wiki, repo.parent / "out", REPO)
    name = "Stop-Qwen--Qwen2.5-0.5B-L3-N9-positive-20261102T120000Z"
    text = (repo.parent / "out" / f"{name}.md").read_text()
    assert "scan stopped (dead)" in text and not text.startswith("---")
