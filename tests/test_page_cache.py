"""The unit-page cache: an incremental build equals a full build (#13791)."""

import hashlib
import json
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import pytest

from openinterpretability.builder import compiler, page_cache, tracked
from openinterpretability.builder.compiler import compile_site
from openinterpretability.builder.page_cache import UnitPageCache, site_digest, template_names
from openinterpretability.builder.tracked import Tracked, changed, digest
from openinterpretability.core.partners import CorrelatedNeuron
from tests.test_compiler import experiment

NOTE = "page cache, Qwen--Qwen2.5-0.5B"  # the start of the build's line for the test model


class Pole(Enum):
    """Two values, to hash an Enum by its value."""

    positive = "positive"
    negative = "negative"


def _html(site: Path) -> dict[str, bytes]:
    """Each HTML file under ``site``, by its path in the site."""
    return {p.relative_to(site).as_posix(): p.read_bytes() for p in site.rglob("*.html")}


@pytest.fixture
def records(record):
    """Four records on three units: N117+ twice, N117- and N9+."""
    return [
        experiment(record, idx=117, status="NEEDS_REVISION", counts=(2, 1, 1, 1), text="Early."),
        experiment(record, idx=117, status="VERIFIED", counts=(10, 0, 5, 0), hours=2),
        experiment(
            record, idx=117, pole="negative", status="REJECTED", counts=(8, 2, 4, 1), hours=1
        ),
        experiment(record, idx=9, status="VERIFIED", counts=(10, 0, 5, 0), hours=3),
    ]


@pytest.fixture
def cached(tmp_path, monkeypatch):
    """Turn the page cache on in a temporary folder, and count the units that render."""
    monkeypatch.setenv(page_cache.CACHE_ENV, str(tmp_path / "cache"))
    drawn = []
    draw = compiler._draw_unit
    monkeypatch.setattr(
        compiler, "_draw_unit", lambda r, n, i: (drawn.append(n.href), draw(r, n, i))
    )
    return drawn


def _partner(idx: int) -> CorrelatedNeuron:
    """A correlated pole at ``idx``, which links to its page when the site has one."""
    return CorrelatedNeuron(neuron_idx=idx, pole="positive", coactivation_lift=2.0,
                            coactivation_lift_lower=1.5, coactive_tokens=9, spearman=0.4,
                            pearson=0.3)  # fmt: skip


def _with_partner(record, idx: int):
    """``record`` with one correlated pole, at ``idx``."""
    sub = record.submission.model_copy(update={"correlated_neurons": [_partner(idx)]})
    return record.model_copy(update={"submission": sub})


def _new_record_on_another_unit(record, recs):
    return [*recs, experiment(record, idx=5, status="REJECTED", counts=(3, 3, 1, 3), hours=72)]


def _new_record_on_a_unit(record, recs):
    return [*recs, experiment(record, idx=117, status="REJECTED", counts=(3, 3, 1, 3), hours=72)]


def _new_text_on_a_record(record, recs):
    sub = recs[0].submission.model_copy(update={"natural_language_explanation": "Changed."})
    return [recs[0].model_copy(update={"submission": sub}), *recs[1:]]


def _new_unit_that_a_page_links_to(record, recs):
    # The first record names N6 as a partner. N6 gets a page now, so the link appears.
    return _new_record_on_another_unit(record, recs) + [
        experiment(record, idx=6, status="REJECTED", counts=(3, 3, 1, 3), hours=80)
    ]


@pytest.mark.parametrize(
    ("change", "renders"),
    [
        (_new_record_on_another_unit, {"N5"}),
        (_new_record_on_a_unit, {"N117"}),
        (_new_text_on_a_record, {"N117"}),
        (_new_unit_that_a_page_links_to, {"N5", "N6", "N117"}),  # N117 looked N6 up
    ],
)
def test_an_incremental_build_equals_a_full_build(tmp_path, monkeypatch, cached, record, records,
                                                  change, renders):  # fmt: skip
    first = [_with_partner(records[0], 6), *records[1:]]
    compile_site(first, tmp_path / "cold")
    assert cached and (tmp_path / "cache").is_dir()  # the cold build rendered and kept them
    cached.clear()
    after = change(record, first)
    compile_site(after, tmp_path / "warm")
    drawn = set(cached)
    monkeypatch.setenv(page_cache.CACHE_ENV, "0")
    compile_site(after, tmp_path / "full")
    warm, full = _html(tmp_path / "warm"), _html(tmp_path / "full")
    assert warm == full
    assert {Path(href).stem for href in drawn} == renders  # the others came from the cache


def test_a_page_that_looks_up_a_new_unit_renders_again(tmp_path, cached, record, records):
    first = [_with_partner(records[0], 6), *records[1:]]
    compile_site(first, tmp_path / "a")
    linked = first[0].submission.identifier
    cached.clear()
    compile_site([*first, experiment(record, idx=6, status="REJECTED", counts=(3, 3, 1, 3))],
                 tmp_path / "b")  # fmt: skip
    assert any(f"N{linked.neuron_idx}" in href for href in cached)  # it looked N6 up
    assert any("N6" in href for href in cached)
    cached.clear()
    compile_site(first, tmp_path / "c")
    assert any(f"N{linked.neuron_idx}" in href for href in cached)  # N6 is gone again


def test_an_unchanged_build_renders_no_unit(tmp_path, cached, records):
    report = compile_site(records, tmp_path / "a")
    units = len(set(cached))
    assert report.notes == [f"{NOTE}: kept 0 of {units} units, rendered {units}"]
    cached.clear()
    again = compile_site(records, tmp_path / "b")
    assert cached == []
    assert again.notes == [f"{NOTE}: kept {units} of {units} units, rendered 0"]
    assert len(again.pages) == len(report.pages)
    assert _html(tmp_path / "a") == _html(tmp_path / "b")


def test_full_renders_every_unit_and_prune_drops_gone_units(tmp_path, cached, records):
    compile_site(records, tmp_path / "a")
    units = set(cached)
    cached.clear()
    full = compile_site(records, tmp_path / "b", full=True)
    assert set(cached) == units
    assert full.notes == [f"{NOTE}: kept 0 of {len(units)} units, rendered {len(units)}"]
    files = len(list((tmp_path / "cache").iterdir()))
    assert files == len(units)
    compile_site(records[:2], tmp_path / "c")  # only N117+ is left
    assert len(list((tmp_path / "cache").iterdir())) == 1


def test_tracked_records_each_kind_of_lookup():
    seen = {}
    view = Tracked({("a", 1): "x", "b": None}, seen)
    assert view[("a", 1)] == "x" and bool(view)
    with pytest.raises(KeyError, match="'c'"):
        view["c"]
    with pytest.raises(TypeError, match="no lookup by key in a int"):
        tracked._lookup(1, "a")
    assert not changed({("a", 1): "x", "b": 2}, seen)  # "b" was not read
    assert changed({("a", 1): "x", "c": 1}, seen)  # "c" appeared
    assert changed({}, seen)  # the data became empty
    whole = {}
    assert sorted(Tracked({"a": 1}, whole).items()) == [("a", 1)]
    assert list(whole) == ["*"] and changed({"a": 1, "z": 0}, whole)
    assert not changed({"a": 1}, whole)  # the same data again
    odd = {}
    assert Tracked({1.5: 1}, odd).get(1.5) == 1 and list(odd) == ["*"]  # a key with no text
    assert not changed({1.5: 1}, odd) and changed({1.5: 2}, odd)
    counted = {}
    assert len(Tracked({"a": 1}, counted)) == 1 and list(Tracked({"a": 1}, counted)) == ["a"]
    assert list(counted) == ["*"] and changed({"a": 1, "b": 2}, counted)
    members = {}
    assert "x" in Tracked({"x"}, members) and not changed({"x", "y"}, members)
    assert changed(set(), members)


def test_tracked_records_an_objects_attributes():
    @dataclass
    class Node:
        name: str = "m"

        def method(self):
            return 1

    seen = {}
    node = Tracked(Node(), seen)
    assert node.name == "m" and list(seen) == [".name"]
    with pytest.raises(AttributeError):
        node._private  # noqa: B018
    assert node.method() == 1


def test_digest_reads_a_files_bytes_and_breaks_cycles(tmp_path):
    path = tmp_path / "r.json"
    path.write_text("1")
    before = digest(path)
    assert tracked._plain(path, set()) == {
        "path": str(path),
        "sha256": hashlib.sha256(b"1").hexdigest(),
    }
    path.write_text("22")  # another size, so the kept hash does not apply
    assert digest(path) != before
    assert digest(tmp_path / "gone.json") != digest(tmp_path / "other.json")  # no file
    assert tracked._bytes_sha((tmp_path, 0, 0)) is None  # a folder, which cannot be read
    loop = []
    loop.append(loop)
    assert digest(loop) == digest([[]]) or digest(loop)  # no recursion error
    with pytest.raises(TypeError, match="no stable content for a function"):
        digest(lambda: 0)
    assert digest({"b": 1, "a": 2}) == digest({"a": 2, "b": 1})
    assert digest(Pole.positive) == digest("positive") != digest(Pole.negative)
    assert tracked._plain({"a"}, set()) == {"set": ['"a"']}
    assert tracked._key_text(("m/L0/N1", 2)) == '{"tuple":["m/L0/N1",2]}'


def test_digest_hashes_a_pydantic_model_by_its_json(record):
    sub = record.submission
    assert digest(record) == digest(record.model_copy(deep=True))
    changed_text = sub.model_copy(update={"natural_language_explanation": "Other."})
    assert digest(record) != digest(record.model_copy(update={"submission": changed_text}))
    assert digest([sub]) != digest([record])  # the model's class name is part of the hash
    assert tracked._plain(sub, set()) == ["NeuronAuditSubmission", tracked._model_sha(sub)]
    nan = _partner(1).model_copy(update={"spearman": float("nan")})
    assert digest(nan) != digest(_partner(1).model_copy(update={"spearman": None}))
    assert digest({("a", 1): 1}) != digest({("a", 2): 1})  # a key that is a container
    assert tracked._plain({"a": 1}, set()) == {"map": {'"a"': 1}}
    assert tracked._plain({("a",)}, set()) == {"set": ['["a"]']}  # a member that is a container


def test_tally_counts_the_units_whose_file_stayed(tmp_path):
    kept = UnitPageCache(tmp_path / "c", "site")
    kept._file("a.html").write_bytes(b"a")
    kept._file("b.html").write_bytes(b"b")
    before = kept.stamps(["a.html", "b.html", "new.html"])
    assert before["new.html"] is None
    part = kept._file("b.html").with_suffix(".part")
    part.write_bytes(b"b2")
    part.replace(kept._file("b.html"))  # b rendered again, as UnitPageCache.render writes it
    kept._file("new.html").write_bytes(b"n")
    assert kept.tally("m", before) == "page cache, m: kept 1 of 3 units, rendered 2"


def test_the_site_digest_covers_the_data_that_a_unit_page_names(tmp_path):
    from jinja2 import DictLoader, Environment

    pages = dict.fromkeys(page_cache.UNIT_TEMPLATES, "{{ x }}{{ f() }}{{ m }}{{ updated_at }}")
    env = Environment(loader=DictLoader(pages), autoescape=True)
    assert template_names(env, page_cache.UNIT_TEMPLATES) == {"x", "f", "m", "updated_at"}
    site = site_digest(env, {"x": 1, "f": len, "m": json, "updated_at": "a", "y": 0})
    assert site == site_digest(env, {"x": 1, "f": max, "m": os, "updated_at": "b", "y": 1})
    assert site != site_digest(env, {"x": 2, "f": len, "m": json, "updated_at": "a"})
    assert page_cache._is_code(json) and not page_cache._is_code("json")
    kept = UnitPageCache(tmp_path / "a" / "b", "site")  # makes the missing parent folder
    assert kept.folder.is_dir() and kept.prune() == 0


def test_a_broken_cache_file_renders_again(tmp_path):
    kept = UnitPageCache(tmp_path / "c", "site")
    (kept._file("u.html")).write_bytes(b"not zlib")
    out = tmp_path / "out"
    out.mkdir()
    report = type("R", (), {"pages": []})()

    def draw(inputs):
        (out / "u.html").write_bytes(b"page\r\n\xff")  # kept as bytes
        report.pages.append(out / "u.html")

    kept.render("u.html", {"n": 1}, {}, out, report, draw)
    report.pages.clear()
    (out / "u.html").unlink()
    kept.render("u.html", {"n": 1}, {}, out, report, lambda inputs: pytest.fail("rendered"))
    assert (out / "u.html").read_bytes() == b"page\r\n\xff" and len(report.pages) == 1
