"""Structured data on the built site: JSON-LD and Google Scholar's tags (#6667)."""

import json
from html.parser import HTMLParser
from pathlib import Path

import pytest
import yaml

from openinterpretability.builder.compiler import compile_site
from openinterpretability.builder.pages import structured_data
from openinterpretability.core.licenses import DATA_LICENSE_URL
from tests.test_compiler import experiment

PAPERS = Path(__file__).parents[1] / "papers"
# The fields that each type must have, as Google's guides and Schema.org ask.
REQUIRED = {
    "ScholarlyArticle": {"headline", "author", "abstract", "url", "publisher"},
    "Dataset": {"name", "description", "url", "license", "creator", "distribution"},
    "WebSite": {"name", "url", "publisher"},
    "Organization": {"name", "url"},
}


class _Head(HTMLParser):
    """The ``citation_*`` tags and the JSON-LD blocks of a page."""

    def __init__(self):
        super().__init__()
        self.tags: list[tuple[str, str]] = []
        self.blocks: list[dict] = []
        self._in_ld = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta" and (a.get("name") or "").startswith("citation_"):
            self.tags.append((a["name"], a["content"]))
        self._in_ld = tag == "script" and a.get("type") == "application/ld+json"

    def handle_data(self, data):
        if self._in_ld:
            self.blocks.append(json.loads(data))  # each block must be valid JSON

    def handle_endtag(self, tag):
        self._in_ld = False


def _head(page: Path) -> _Head:
    """Parse one page."""
    parser = _Head()
    parser.feed(page.read_text())
    return parser


def _objects(block: dict) -> list[dict]:
    """The objects of a block: its ``@graph``, or the block itself."""
    return block.get("@graph", [block])


@pytest.fixture
def site(tmp_path, record):
    """The test site, with two experiments and every paper of the repo."""
    records = [
        experiment(record, idx=117, status="VERIFIED", counts=(10, 0, 5, 0)),
        experiment(record, idx=9, status="REJECTED", counts=(3, 3, 1, 3), hours=1),
    ]
    out = tmp_path / "site"
    compile_site(records, out, papers_dir=PAPERS)
    return out


@pytest.mark.real_reference_pages("papers")  # it checks the real papers (#6579, #16018)
def test_every_json_ld_block_parses_and_has_its_types_required_fields(site):
    seen: dict[str, int] = {}
    for page in site.rglob("*.html"):
        for block in _head(page).blocks:
            assert block["@context"] == "https://schema.org", page
            for obj in _objects(block):
                kind = obj["@type"]
                seen[kind] = seen.get(kind, 0) + 1
                assert not REQUIRED[kind] - set(obj), (page, kind)
                if kind == "Dataset":
                    assert obj["license"] == DATA_LICENSE_URL
                    assert len(obj["description"]) >= 50  # Google's least
    # The home page, a model page and two experiment pages; the site; every listed paper.
    assert seen["Dataset"] == 4 and seen["WebSite"] == 1 and seen["Organization"] == 1
    assert seen["ScholarlyArticle"] >= 1


def test_the_home_model_and_experiment_pages_have_their_datasets(site):
    home = _head(site / "index.html").blocks
    assert [o["@type"] for b in home for o in _objects(b)] == [
        "WebSite", "Organization", "Dataset",
    ]  # fmt: skip
    registry = home[1]
    assert registry["identifier"].startswith("https://doi.org/10.5281/zenodo.")
    assert registry["distribution"][0]["contentUrl"].endswith("/data/registry.parquet")

    model = site / "models" / "Qwen--Qwen2.5-0.5B"
    [dataset] = _head(model / "index.html").blocks
    assert dataset["isBasedOn"] == "https://huggingface.co/Qwen/Qwen2.5-0.5B"
    assert dataset["name"].startswith("Qwen/Qwen2.5-0.5B: ")

    [page] = [p for p in (model / "L3").rglob("*.html") if "N117-positive" in p.parent.name]
    [record] = _head(page).blocks
    [download] = record["distribution"]
    assert download["encodingFormat"] == "application/json"
    assert download["contentUrl"].startswith("https://raw.githubusercontent.com/")
    assert "/main/wiki/experiments/" in download["contentUrl"]
    assert download["contentUrl"].endswith(f"/{page.stem}.json")
    assert "VERIFIED" in record["description"] and record["dateCreated"]

    for unit_page in (site / "models").rglob("N*.html"):  # unit pages are views: no block
        if unit_page.parent.name == "L3":
            assert _head(unit_page).blocks == []


@pytest.mark.real_reference_pages("papers")  # it checks the real papers (#6579, #16018)
def test_each_papers_citation_tags_match_its_citation_cff(site):
    checked = 0
    for page in (site / "research").glob("*/index.html"):
        cff = PAPERS / page.parent.name / "CITATION.cff"
        head = _head(page)
        if not cff.is_file():
            assert head.tags == [], page  # no metadata file, no tags
            continue
        meta = yaml.safe_load(cff.read_text())
        authors = [
            a.get("name") or f"{a['given-names']} {a['family-names']}" for a in meta["authors"]
        ]
        tags = dict(head.tags)
        assert tags["citation_title"] == meta["title"], page
        assert [v for k, v in head.tags if k == "citation_author"] == authors, page
        assert tags["citation_publication_date"] == str(meta["date-released"]).replace("-", "/")
        url = tags["citation_abstract_html_url"]
        assert url.endswith(f"research/{page.parent.name}/index.html")
        [article] = [b for b in head.blocks if b["@type"] == "ScholarlyArticle"]
        assert [a["name"] for a in article["author"]] == authors
        assert article["headline"] == meta["title"]
        assert article["license"] == f"https://spdx.org/licenses/{meta['license']}.html"  # #9006
        checked += 1
    assert checked >= 20  # most papers have a CITATION.cff


SITE = "https://open-interpretability.com/"
COMMON = {
    "@context": "https://schema.org",
    "@type": "Dataset",
    "license": "https://creativecommons.org/licenses/by/4.0/",
    "isAccessibleForFree": True,
    "creator": {"@type": "Organization", "name": "Open Interpretability", "url": SITE},
    "keywords": ["mechanistic interpretability", "neurons", "language models"],
}
PARQUET = {
    "@type": "DataDownload",
    "contentUrl": SITE + "data/registry.parquet",
    "encodingFormat": "application/vnd.apache.parquet",
}


def test_the_registry_dataset_in_full(monkeypatch):
    monkeypatch.setattr(structured_data, "project_doi", lambda: "10.5281/zenodo.9")
    assert structured_data.registry_dataset(3, 2) == {
        **COMMON,
        "name": "Open Interpretability registry",
        "description": "3 experiments on the neurons and attention heads of 2 open-weight "
        "models. Each record holds a hypothesis about one unit, the adversarial probes that "
        "tested it and the verdict that their measured activations gave.",
        "url": SITE,
        "distribution": [PARQUET],
        "identifier": "https://doi.org/10.5281/zenodo.9",
    }
    monkeypatch.setattr(structured_data, "project_doi", lambda: None)
    assert "identifier" not in structured_data.registry_dataset(3, 2)


def test_the_model_dataset_in_full():
    assert structured_data.model_dataset("m/x", 5, "https://u/") == {
        **COMMON,
        "name": "m/x: Open Interpretability records",
        "description": "5 experiments on the units of m/x. Each record holds a hypothesis "
        "about one unit, the adversarial probes that tested it and the measured verdict.",
        "url": "https://u/",
        "isBasedOn": "https://huggingface.co/m/x",
        "distribution": [PARQUET],
    }


def test_the_experiment_dataset_in_full_with_and_without_a_verdict(record):
    args = ("m/x", "L0/N1+", "id", "wiki/experiments/m/id.json")
    expected = {
        **COMMON,
        "name": "m/x L0/N1+ · id",
        "description": "One Open Interpretability experiment on unit L0/N1+ of m/x: its "
        "hypothesis, the adversarial probes that tested it and no verdict yet.",
        "url": "https://u/",
        "isBasedOn": "https://huggingface.co/m/x",
        "isPartOf": {"@type": "Dataset", "name": "Open Interpretability registry", "url": SITE},
        "distribution": [
            {
                "@type": "DataDownload",
                "contentUrl": "https://raw.githubusercontent.com/8W9aG/openinterpretability/"
                "main/wiki/experiments/m/id.json",
                "encodingFormat": "application/json",
            }
        ],
    }
    assert structured_data.experiment_dataset(*args, None, "https://u/") == expected
    with_verdict = structured_data.experiment_dataset(*args, record.verdict, "https://u/")
    assert with_verdict == {
        **expected,
        "description": expected["description"].replace(
            "no verdict yet", f"its verdict, {record.verdict.status}"
        ),
        "dateCreated": record.verdict.timestamp.isoformat(),
    }
