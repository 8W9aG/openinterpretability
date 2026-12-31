"""Sister neurons across models (`open-interpretability sisters`).

The models are random tiny Qwen2 and GPT-2 models (no download).
"""

import copy
import random

import pytest
import torch

from openinterpretability.builder.compiler import compile_site
from openinterpretability.builder.figures.sister_graph import sister_graphs
from openinterpretability.core.schemas import NeuronIdentifier
from openinterpretability.crossmodel.sisters import (
    SIBLINGS,
    SisterRow,
    format_sisters,
    load_rows,
    load_sister_source,
    pairs,
    pole_findings,
    sister_tests,
    sisters,
    sort_rows,
)
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.sisters import (
    Correlations,
    find_sisters,
    paired_rows,
    shared_boundaries,
)
from tests.conftest import FakeTokenizer
from tests.site_pages import unit_pages
from tests.test_wiring import qwen_runner  # noqa: F401  (fixture)


@pytest.fixture
def texts():
    rng = random.Random(0)
    return [
        "".join(rng.choice("abcdefghijklmno") for _ in range(rng.randint(20, 40)))
        for _ in range(30)
    ]


def test_streaming_pearson_matches_corrcoef():
    g = torch.Generator().manual_seed(0)
    x, y = torch.rand(300, 3, generator=g), torch.rand(300, 5, generator=g)
    y[:, 0] = 2 * x[:, 1] + 0.1 * y[:, 0]
    corr = Correlations(3)
    for rows in (slice(0, 100), slice(100, 300)):  # two batches
        corr.add_sources(x[rows])
        corr.add_targets(7, x[rows], y[rows])
    expected = torch.corrcoef(torch.cat([x, y], 1).T)[:3, 3:]
    assert torch.allclose(corr.pearson(7), expected.double(), atol=1e-5)


def test_a_copy_of_the_model_is_its_own_sister(qwen_runner, texts):  # noqa: F811
    twin = NeuronHookRunner(copy.deepcopy(qwen_runner.model), FakeTokenizer())
    units = [(1, 5, "positive"), (2, 11, "negative")]
    found, tokens = find_sisters(qwen_runner, twin, units, texts, other_name="twin", k=3)
    assert tokens == sum(len(t) - 1 for t in texts)  # every token but each text's first
    for unit in units:
        s = found[unit]
        top = s.matches[0]
        assert (top.layer, top.neuron_idx, top.pole) == unit
        assert top.pearson == pytest.approx(1.0, abs=1e-4)
        assert len(s.matches) == 3 and s.matches[0].pearson >= s.matches[1].pearson
        back = s.back[0]
        assert (back.layer, back.neuron_idx, back.pole) == unit  # mutual
        assert s.rotated < 0.99  # a rotated basis doesn't contain the unit


class PairTokenizer(FakeTokenizer):
    """Two characters per token: shares every other boundary with ``FakeTokenizer``."""

    def encode(self, text, add_special_tokens=True):
        return [self._id(text[i]) for i in range(0, len(text), 2)]

    def __call__(self, texts, return_offsets_mapping=False, **kw):
        assert isinstance(texts, str)
        ids = self.encode(texts)
        spans = [(2 * i, min(2 * i + 2, len(texts))) for i in range(len(ids))]
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "offset_mapping": spans}


def test_shared_boundaries_are_token_ends_both_tokenizations_have():
    # Ends 1..6 (one character a token) against 2, 4, 6; first tokens are left out.
    assert shared_boundaries([1, 2, 3, 4, 5, 6], [2, 4, 6]) == ([3, 5], [1, 2])
    # Where several tokens end at one character (a split byte), the last counts.
    assert shared_boundaries([1, 3, 3, 4], [1, 3, 4]) == ([2, 3], [1, 2])
    assert shared_boundaries([-1, 2, 4], [2, 4]) == ([2], [1])  # a special token


def test_models_that_tokenize_differently_pair_where_both_read_the_same_text(
    qwen_runner,  # noqa: F811
    tiny_gpt2,
    texts,
):
    gpt2 = NeuronHookRunner(tiny_gpt2, PairTokenizer())
    text = texts[0]
    (src, oth), *_ = paired_rows(qwen_runner, gpt2, [text], [1], [0])
    ends = [min(e, len(text)) for e in range(4, len(text) + 2, 2)]  # pair tokens 2, 3, ...
    assert src[1].shape[0] == oth[0].shape[0] == len(ends)
    _, cache = qwen_runner.run_with_cache(text, [1])
    assert torch.allclose(src[1], cache[1][0, [e - 1 for e in ends]])  # the char ending there
    _, cache = gpt2.run_with_cache({"input_ids": torch.tensor([gpt2.tokenizer.encode(text)])}, [0])
    assert torch.allclose(oth[0], cache[0][0, 1 : len(ends) + 1])

    found, tokens = find_sisters(
        qwen_runner, gpt2, [(1, 5, "positive")], texts, other_name="g", k=2
    )
    assert tokens == sum((len(t) + 1) // 2 - 1 for t in texts)
    assert len(found[(1, 5, "positive")].matches) == 2


def test_pairs_are_every_ordered_pair_and_each_models_siblings():
    a, b = "openai-community/gpt2", next(iter(SIBLINGS))
    assert set(pairs([a, b])) == {(a, b), (b, a)} | {(b, s) for s in SIBLINGS[b]}


def _record(record, model, layer, idx, pole, status="VERIFIED"):
    ident = NeuronIdentifier(model_name=model, layer=layer, neuron_idx=idx, pole=pole)
    return record.model_copy(
        update={
            "submission": record.submission.model_copy(update={"identifier": ident}),
            "verdict": record.verdict.model_copy(update={"status": status}),
        }
    )


def test_rows_cover_verified_poles_and_link_both_ways(tmp_path, qwen_runner, texts, record):  # noqa: F811
    twin = NeuronHookRunner(copy.deepcopy(qwen_runner.model), FakeTokenizer())
    records = [
        _record(record, "tiny", 1, 5, "positive"),
        _record(record, "tiny", 2, 3, "negative", status="REJECTED"),  # not VERIFIED
        _record(record, "tiny-twin", 1, 5, "positive"),  # the sister has a page too
    ]
    out = tmp_path / "sisters.jsonl"
    loads = []

    def load(name, revision):
        loads.append(name)
        return qwen_runner if name == "tiny" else twin

    said = []
    kw = {"corpus": "c", "corpus_sha256": "0" * 64, "errata": [], "echo": said.append}
    pair = ("tiny", "tiny-twin")
    assert sisters(records, load, out, texts, [pair], k=2, **kw) == {pair: 1}
    (check,) = [s for s in said if s.startswith("check: ")]  # the one real rotation
    assert check.startswith("check: tiny-twin L1, 1 poles, real/estimate median ")
    assert loads == ["tiny", "tiny-twin", "tiny-twin", "tiny"]  # one model at a time
    rows = load_rows(out)
    (row,) = rows["tiny/L1/N5-positive"]
    assert row.mutual and row.sister is not None and row.coverage == 1.0
    assert row.rotated is None and row.estimated and 0 < row.reference == row.rotated_estimate
    assert row.sister.slug("tiny-twin") == "tiny-twin/L1/N5-positive"
    assert row.layers == row.other_layers == qwen_runner.n_layers
    assert sisters(records, load, out, texts, [pair], **kw) == {pair: 0}  # already done

    site = tmp_path / "site"
    compile_site(records, site, sister_rows=rows)
    page = (site / "models/tiny/L1/N5.html").read_text()
    assert "Sister neurons" in page and "models/tiny-twin/L1/N5.html" in page
    assert "estimate of the rotated baseline" in page
    back = (site / "models/tiny-twin/L1/N5.html").read_text()
    assert "Matched from" in back and "models/tiny/L1/N5.html" in back
    for model, other in (("tiny", "tiny-twin"), ("tiny-twin", "tiny")):
        assert f"{model} ↔ {other}" in (site / f"models/{model}/index.html").read_text()


def test_a_stopped_run_keeps_each_complete_pair_and_the_rerun_does_the_rest(
    tmp_path,
    qwen_runner,  # noqa: F811
    texts,
    record,
):
    # #13732: rows go to --out when a pair is complete, not when the whole run ends.
    twin = NeuronHookRunner(copy.deepcopy(qwen_runner.model), FakeTokenizer())
    records = [
        _record(record, "tiny", 1, 5, "positive"),
        _record(record, "tiny-twin", 2, 3, "negative"),
    ]
    out = tmp_path / "nested" / "sisters.jsonl"
    todo = [("tiny", "tiny-twin"), ("tiny-twin", "tiny")]
    loads = []

    def load(name, revision):
        loads.append(name)
        if stop_at is not None and len(loads) == stop_at:
            raise RuntimeError("stopped")
        return qwen_runner if name == "tiny" else twin

    said = []
    kw = {"corpus": "c", "corpus_sha256": "0" * 64, "errata": [], "echo": said.append}
    stop_at = 8  # stages load tiny, twin; twin, tiny; twin, tiny; then backward tiny, twin
    with pytest.raises(RuntimeError, match="stopped"):
        sisters(records, load, out, texts, todo, k=2, **kw)
    assert [(r.slug, r.other) for rs in load_rows(out).values() for r in rs] == [
        ("tiny/L1/N5-positive", "tiny-twin")
    ]
    assert f"Wrote 1 rows of tiny against tiny-twin → {out}" in said
    kept = out.read_text()

    stop_at, loads[:] = None, []
    assert sisters(records, load, out, texts, todo, k=2, **kw) == {todo[0]: 0, todo[1]: 1}
    assert loads == ["tiny-twin", "tiny", "tiny", "tiny-twin"]  # only the pair that is left
    assert out.read_text().startswith(kept)
    assert {(r.slug, r.other) for rs in load_rows(out).values() for r in rs} == {
        ("tiny/L1/N5-positive", "tiny-twin"),
        ("tiny-twin/L2/N3-negative", "tiny"),
    }


def test_nothing_to_search_still_makes_the_output_file(tmp_path, record):
    out = tmp_path / "nested" / "sisters.jsonl"
    kw = {"corpus": "c", "corpus_sha256": "0" * 64, "errata": [], "echo": print}
    assert sisters([], None, out, [], [("a", "b")], **kw) == {("a", "b"): 0}
    assert out.read_text() == ""


def test_a_sister_must_be_mutual_and_beat_the_rotated_basis():
    def row(back_slug, pearson, rotated, key="rotated"):
        return SisterRow.model_validate(
            {
                "slug": "m/L1/N5-positive",
                "other": "s",
                "model_revision": None,
                "other_revision": None,
                "corpus": "c",
                "corpus_sha256": "0",
                "tokens": 10,
                "coverage": 1.0,
                "matches": [
                    {
                        "layer": 2,
                        "neuron_idx": 9,
                        "pole": "positive",
                        "pearson": pearson,
                        "back_slug": back_slug,
                        "back_pearson": pearson,
                    }
                ],
                key: rotated,
            }
        )

    assert row("m/L1/N5-positive", 0.8, 0.3).sister is not None
    estimated = row("m/L1/N5-positive", 0.2, 0.3, key="rotated_estimate")
    assert estimated.sister is None and estimated.estimated and estimated.reference == 0.3
    assert row("m/L1/N5-positive", 0.4, 0.3, key="rotated_estimate").sister is not None
    assert not row("m/L1/N5-positive", 0.4, 0.3).estimated
    assert row("m/L1/N6-positive", 0.8, 0.3).sister is None  # not mutual
    assert row("m/L1/N5-positive", 0.2, 0.3).sister is None  # below the rotated basis


def _sister_row(slug, other, matches, rotated=0.1):
    keys = ("layer", "neuron_idx", "pole", "pearson", "back_slug", "back_pearson")
    return SisterRow.model_validate(
        {
            "slug": slug,
            "other": other,
            "model_revision": None,
            "other_revision": None,
            "corpus": "c",
            "corpus_sha256": "0",
            "tokens": 10,
            "coverage": 1.0,
            "matches": [dict(zip(keys, m, strict=True)) for m in matches],
            "rotated": rotated,
        }
    )


def test_agents_see_studied_sisters_in_both_directions():
    rows = {
        "a/L1/N5-positive": [
            _sister_row(
                "a/L1/N5-positive",
                "b",
                [
                    (2, 9, "negative", 0.8, "a/L1/N5-positive", 0.8),  # mutual, studied
                    (2, 3, "positive", 0.55, "a/L0/N1-positive", 0.6),  # never studied
                    (3, 4, "positive", 0.3, "a/L0/N1-positive", 0.5),  # weak, not a sister
                ],
            )
        ],
        "c/L0/N2-positive": [
            _sister_row("c/L0/N2-positive", "a", [(1, 5, "positive", 0.6, "a/L9/N9-positive", 0.7)])
        ],
    }
    findings = {
        "b/L2/N9-negative": ("VERIFIED", "closing quotes"),
        "b/L3/N4-positive": ("REJECTED", "weak link"),
        "c/L0/N2-positive": ("VERIFIED", "speech verbs"),
    }
    text = format_sisters("a/L1/N5-positive", rows, findings, "reviewer")
    lines = text.splitlines()[2:-1]  # after the intro and the opening fence, before its close
    assert lines == [
        "- b/L2/N9-negative (r +0.80, sister; VERIFIED): closing quotes",
        "- c/L0/N2-positive (r +0.60; VERIFIED): speech verbs",  # matched a's pole, strongly
    ]
    assert "tell them apart" in text
    assert format_sisters("a/L1/N6-positive", rows, findings, "proposer") == ""
    # A sister study's reviewer isn't shown the pole whose explanation is the hypothesis.
    tested = format_sisters("a/L1/N5-positive", rows, findings, "reviewer", ["b/L2/N9-negative"])
    assert "b/L2/N9" not in tested and "c/L0/N2" in tested


def test_the_proposer_prompt_ends_with_related_research(record):
    from openinterpretability.agents.proposer import ProposerAgent

    sub = record.submission
    prompt = ProposerAgent.proposal_prompt(sub.identifier, sub.top_examples, related="SISTERS\n")
    assert prompt.endswith("SISTERS\n")
    assert "SISTERS" not in ProposerAgent.proposal_prompt(sub.identifier, sub.top_examples)


def _sister_registry(tmp_path, record, other="o/m"):
    """Write a registry with a VERIFIED Qwen pole (the `record` fixture's).

    The pole has a sister L2/N9- in ``other``. It also has a weaker match L4/N1+ that
    isn't its sister.
    """
    from openinterpretability.builder.archive.wiki import write_experiment_page

    write_experiment_page(record, tmp_path / "wiki")
    (tmp_path / "pyproject.toml").write_text(
        f'[tool.openinterpretability]\nmodels = ["Qwen/Qwen2.5-0.5B", "{other}"]\n'
        f'[tool.openinterpretability.window_tokens]\n"{other}" = 64\n'
    )
    slug = record.submission.identifier.slug
    matches = [(2, 9, "negative", 0.7, slug, 0.7), (4, 1, "positive", 0.4, "x/L0/N0-positive", 0.6)]
    rows = tmp_path / "docs/analyses/sister-neurons.jsonl"
    rows.parent.mkdir(parents=True)
    rows.write_text(_sister_row(slug, other, matches).model_dump_json() + "\n")
    return tmp_path / "wiki"


def test_any_pole_of_another_model_is_drawable_but_sisters_most(tmp_path, record):
    from datetime import UTC, datetime

    from openinterpretability.loops.draw_steps import render, steps
    from openinterpretability.planning.planner import plan_next
    from openinterpretability.planning.planner_sisters import LINK_WEIGHT, UNMATCHED_WEIGHT

    now = datetime(2026, 10, 20, 12, tzinfo=UTC)
    wiki = _sister_registry(tmp_path, record)
    plan = plan_next(wiki, seed=1, epsilon=0.0, now=now)
    sister, match, unmatched = sorted(
        (c for c in plan.candidates if c.kind == "sister"), key=lambda c: -c.weight
    )
    assert sister.slug == "o--m/L2/N9-negative" and sister.model == "o/m"
    assert sister.audit.startswith("--model o/m --layer 2 --neuron 9 --pole negative")
    assert "--window-tokens 64 --sister-of " in sister.audit
    assert match.slug == "o--m/L4/N1-positive" and "not a sister" in match.rationale
    assert match.weight == pytest.approx(sister.weight * LINK_WEIGHT * 0.4)
    # A pole no search matched: drawn at random, as the control for the matches.
    assert unmatched.slug is None and "--model o/m --random --seed " in unmatched.audit
    assert unmatched.weight == pytest.approx(sister.weight * UNMATCHED_WEIGHT)
    assert plan_next(wiki, seed=1, now=now).candidates[-1].audit == unmatched.audit  # seeded
    claimed = plan_next(wiki, seed=1, epsilon=0.0, now=now, claims=["o--m-L2-N9-negative"])
    c = next(c for c in claimed.candidates if c.slug == sister.slug)
    assert c.weight < sister.weight and "claims the match" in c.rationale

    plan.choice = sister
    text = render(steps(plan, corpus="c.jsonl"))
    assert "experiment/o--m-L2-N9-negative-sister" in text and "VERIFIED pole's history" in text
    scan, submit = [line for line in text.splitlines() if "open-interpretability audit" in line]
    assert scan.count("--sister-of") == submit.count("--sister-of") == 1

    other = _sister_registry(tmp_path / "x", record, other="not/configured")
    (tmp_path / "x/pyproject.toml").write_text(
        '[tool.openinterpretability]\nmodels = ["Qwen/Qwen2.5-0.5B"]\n'
    )
    plan = plan_next(other, seed=1, epsilon=0.0, now=now)
    assert not any(c.kind == "sister" for c in plan.candidates)  # CI couldn't reproduce it


def test_pages_link_a_sister_study_to_its_source(tmp_path, record):
    from openinterpretability.builder.archive.wiki import experiment_id

    source = record  # VERIFIED, Qwen L3/N117+
    ref = f"{source.submission.identifier.slug}/{experiment_id(source)}"
    study = _record(record, "o/m", 2, 9, "negative")
    later = study.verdict.timestamp.replace(day=2)
    study = study.model_copy(
        update={
            "submission": study.submission.model_copy(update={"sister_of": ref}),
            "verdict": study.verdict.model_copy(update={"timestamp": later}),
        }
    )
    slug = source.submission.identifier.slug
    rows = {slug: [_sister_row(slug, "o/m", [(2, 9, "negative", 0.7, slug, 0.7)])]}
    site = tmp_path / "site"
    compile_site([source, study], site, sister_rows=rows)
    page = unit_pages(site / "models/o--m/L2/N9.html")
    assert "Sister study: tests the explanation of" in page
    assert f"models/Qwen--Qwen2.5-0.5B/L3/N117-positive/{experiment_id(source)}.html" in page
    assert "tested here: VERIFIED" in page
    source_page = (site / "models/Qwen--Qwen2.5-0.5B/L3/N117.html").read_text()
    assert "models/o--m/L2/N9.html" in source_page


def test_the_sister_graph_joins_both_searches_by_relative_depth():
    a, b = "org/a", "org/b"
    rows = {
        "org--a/L3/N1-positive": [  # a's sister in b, found from a: a is 4 layers, b 7
            _sister_row(
                "org--a/L3/N1-positive", b, [(6, 2, "negative", 0.8, "org--a/L3/N1-positive", 0.8)]
            )
        ],
        "org--b/L6/N2-negative": [  # the same pair found from b: drawn once
            _sister_row(
                "org--b/L6/N2-negative", a, [(3, 1, "positive", 0.8, "org--b/L6/N2-negative", 0.8)]
            )
        ],
        "org--b/L0/N4-positive": [  # b's weak best match in a, not mutual
            _sister_row(
                "org--b/L0/N4-positive", a, [(1, 7, "positive", 0.2, "org--b/L5/N5-positive", 0.3)]
            )
        ],
    }
    rows["org--a/L3/N1-positive"][0] = rows["org--a/L3/N1-positive"][0].model_copy(
        update={"layers": 4, "other_layers": 7}
    )
    model = type("M", (), {"name": a, "slug": "org--a", "n_layers": 4})()
    (g,) = sister_graphs(model, rows, studied=set())
    assert (g["other"], g["n_edges"], g["n_sisters"]) == (b, 2, 1)
    assert g["depth_gap"] == 0.0  # L3 of 4 and L6 of 7 are both the last layer
    (sister,) = g["sisters"]
    assert sister["a"]["y"] == sister["b"]["y"] and sister["a"]["label"] == "L3/N1+"
    assert g["lines"][-1]["sister"]  # drawn on top
    assert g["lines"][-1]["href"].startswith("sisters/org--a-L3-N1-positive~")  # #6639


def test_the_sister_graph_layout_does_not_depend_on_set_order():
    from openinterpretability.builder.figures.sister_graph import _nodes

    poles = ["m/L1/N4-positive", "m/L1/N4-negative", "m/L1/N2-positive"]
    a = _nodes(set(poles), 100.0, 4, set())
    b = _nodes(set(reversed(poles)), 100.0, 4, set())
    assert list(a.items()) == list(b.items())
    assert [n["label"] for n in a.values()] == ["L1/N2+", "L1/N4−", "L1/N4+"]


def _same(staged, per_pair):
    """The staged search's result equals ``find_sisters``'s, to float32 rounding."""
    assert staged.keys() == per_pair.keys()
    for unit, s in staged.items():
        p = per_pair[unit]
        for got, want in zip(s.matches + s.back, p.matches + p.back, strict=True):
            assert (got.layer, got.neuron_idx, got.pole) == (want.layer, want.neuron_idx, want.pole)
            assert got.pearson == pytest.approx(want.pearson, abs=1e-5)
        # The staged search estimates the reference (#8284); find_sisters measures it.
        assert s.estimate and not p.estimate


@pytest.mark.parametrize("budget", [1, 10**9], ids=["one job a pass", "one pass"])
def test_the_staged_search_over_many_pairs_equals_the_search_per_pair(
    qwen_runner,  # noqa: F811
    tiny_gpt2,
    texts,
    budget,
):
    from openinterpretability.harness.sister_passes import Job, search

    runners = {
        "q": qwen_runner,
        "t": NeuronHookRunner(copy.deepcopy(qwen_runner.model), FakeTokenizer()),
        "g": NeuronHookRunner(tiny_gpt2, PairTokenizer()),
    }
    units = {
        "q": [(1, 5, "positive"), (2, 11, "negative"), (0, 3, "positive")],
        "g": [(0, 7, "negative")],
    }
    todo = [("q", "t"), ("q", "g"), ("g", "q"), ("g", "t")]
    jobs = [Job((a, None), (b, None), units[a], other_name=b) for a, b in todo]
    loads = []

    def load(name, revision):
        loads.append(name)
        return runners[name]

    # Tiny batches, so that every stage takes several passes. A budget of 1 byte also
    # gives each job a pass of its own.
    search(jobs, load, texts, k=3, batch_tokens=64, correlation_bytes=budget)
    assert len(loads) == 2 * 2 + 2 * 3  # 4 stages: sources q, g; others t, g, q
    assert sum(j.check is not None for j in jobs) == 1  # one real rotation per search
    for job, (a, b) in zip(jobs, todo, strict=True):
        found, tokens = find_sisters(runners[a], runners[b], units[a], texts, other_name=b, k=3)
        _same(job.found, found)
        assert job.tokens == tokens
        assert job.source_layers == runners[a].n_layers and job.other_layers == runners[b].n_layers


def test_the_sister_graphs_are_no_wider_than_the_text_above_them():
    # #4579, #5660: the graph draws at its natural width. #5726: it fits the one content
    # column that the text also fills, so the graph never runs past the text.
    from labinacan.site.css import COLUMN_REM

    from openinterpretability.builder.figures.sister_graph import WIDTH

    assert WIDTH <= COLUMN_REM * 16


def test_sort_rows_orders_rows_by_pole_then_model_and_drops_blank_lines(tmp_path):
    path = tmp_path / "rows.jsonl"
    b_y = _sister_row("b/L0/N1-positive", "y", [])
    a_z = _sister_row("a/L0/N1-positive", "z", [])
    a_x = _sister_row("a/L0/N1-positive", "x", [])
    path.write_text("\n".join(r.model_dump_json() for r in (b_y, a_z, a_x)) + "\n\n")
    assert {slug: len(rows) for slug, rows in load_rows(path).items()} == {
        "b/L0/N1-positive": 1, "a/L0/N1-positive": 2,
    }  # fmt: skip
    sort_rows(path)
    assert path.read_text() == "".join(r.model_dump_json() + "\n" for r in (a_x, a_z, b_y))


def test_a_weak_link_from_another_poles_matches_is_not_shown():
    slug = "a/L1/N5-positive"
    rows = {
        # d's best match is a's pole, but weakly and not mutually.
        "d/L0/N2-positive": [
            _sister_row("d/L0/N2-positive", "a", [(1, 5, "positive", 0.3, "a/L9/N9-positive", 0.7)])
        ],
    }
    findings = {"d/L0/N2-positive": ("VERIFIED", "speech verbs")}
    assert format_sisters(slug, rows, findings, "reviewer") == ""


def test_pole_findings_give_each_neuron_poles_standing_and_skip_heads(record):
    from openinterpretability.core.identifiers import HeadIdentifier

    head = HeadIdentifier(model_name="Qwen/Qwen2.5-0.5B", layer=2, head_idx=1)
    head_record = record.model_copy(
        update={"submission": record.submission.model_copy(update={"identifier": head})}
    )
    found = pole_findings([record, head_record], [])
    assert found == {
        record.submission.identifier.slug: (
            "VERIFIED", "Fires on the closing quote of reported speech.",
        )
    }  # fmt: skip


def test_a_sister_source_must_be_a_verified_neuron_pole_of_another_model(tmp_path, record):
    from openinterpretability.core.identifiers import HeadIdentifier

    path = tmp_path / "source.json"
    other = NeuronIdentifier(model_name="o/m", layer=2, neuron_idx=9, pole="negative")
    path.write_text(record.model_dump_json())
    assert load_sister_source(path, other) == record
    with pytest.raises(ValueError, match="sister studies are between neuron poles"):
        load_sister_source(path, HeadIdentifier(model_name="o/m", layer=2, head_idx=1))
    same = other.model_copy(update={"model_name": "Qwen/Qwen2.5-0.5B"})
    with pytest.raises(ValueError, match="a sister is in another model"):
        load_sister_source(path, same)
    path.write_text(_record(record, "Qwen/Qwen2.5-0.5B", 3, 117, "positive", "REJECTED")
                    .model_dump_json())  # fmt: skip
    with pytest.raises(ValueError, match="is not a VERIFIED experiment"):
        load_sister_source(path, other)


def test_sister_tests_keep_the_newest_verdict_of_each_study(record):
    from types import SimpleNamespace

    study = _record(record, "o/m", 2, 9, "negative")
    ref = f"{record.submission.identifier.slug}/20261001T120000Z"
    study = study.model_copy(
        update={"submission": study.submission.model_copy(update={"sister_of": ref})}
    )
    newer = study.model_copy(
        update={
            "verdict": study.verdict.model_copy(
                update={"status": "REJECTED", "timestamp": study.verdict.timestamp.replace(day=2)}
            )
        }
    )
    unrelated = record  # not a sister study
    # The newer verdict comes first, so the older one must not replace it.
    experiments = [SimpleNamespace(record=r) for r in (unrelated, newer, study)]
    assert sister_tests(experiments) == {
        ("o--m/L2/N9-negative", record.submission.identifier.slug): "REJECTED"
    }


def test_correlations_dtypes_single_row_boundary_and_clamp():
    from openinterpretability.harness.sisters import Correlations

    c = Correlations(2)
    assert c.sx.dtype is torch.float64 and c.sxx.dtype is torch.float64
    c.add_sources(torch.tensor([[2.0, 2.0]]))
    c.add_targets(0, torch.tensor([[2.0, 2.0]]), torch.tensor([[2.0]], dtype=torch.float16))
    assert c.sy[0].dtype is torch.float64 and c.syy[0].dtype is torch.float64
    # With n=1, max(n, 1) gives variance 0 -> correlation 0 (max(n, 2) would give 1).
    assert c.pearson(0).tolist() == [[0.0], [0.0]]

    # Exact denom == 1e-12 returns 0 (> 1e-12, not >= 1e-12).
    c2 = Correlations(1)
    c2.n = 1
    c2.sxx = torch.tensor([1e-12], dtype=torch.float64)
    c2.sy[0] = torch.zeros(1, dtype=torch.float64)
    c2.syy[0] = torch.tensor([1e-12], dtype=torch.float64)
    c2.sxy[0] = torch.tensor([[1e-12]], dtype=torch.float64)
    assert c2.pearson(0).item() == 0.0

    # Values outside [-1, 1] are clamped to [-1, 1].
    c3 = Correlations(1)
    c3.n = 1
    c3.sxx = torch.tensor([1.0], dtype=torch.float64)
    c3.sy[0] = torch.zeros(2, dtype=torch.float64)
    c3.syy[0] = torch.tensor([1.0, 1.0], dtype=torch.float64)
    c3.sxy[0] = torch.tensor([[2.5, -2.5]], dtype=torch.float64)
    assert c3.pearson(0).tolist() == [[1.0, -1.0]]


def test_rotation_and_cache_paths_seeds_precision_and_weights_only(tmp_path, monkeypatch):
    from openinterpretability.harness import sisters as s

    monkeypatch.delenv(s.ROTATION_CACHE_ENV, raising=False)
    default_path = s.rotation_cache("org/m", 2, 4)
    assert default_path is not None and default_path.parent == s._cache_base() / "rotations"
    assert f"--seed{s._seed('org/m', 2)}--" in default_path.name
    assert s.rotation_cache("org/a", 0, 4) != s.rotation_cache("org/b", 0, 4)
    assert s.rotation_cache("org/a", 0, 4) != s.rotation_cache("org/a", 1, 4)

    nested = tmp_path / "deep" / "rot"
    monkeypatch.setenv(s.ROTATION_CACHE_ENV, str(nested))
    m0 = s.rotation("org/a", 0, 4)
    assert not torch.equal(m0, s.rotation("org/b", 0, 4))
    assert not torch.equal(m0, s.rotation("org/a", 1, 4))
    # Verify float64 QR (differs from float32 randn draw on the same seed).
    g = torch.Generator().manual_seed(s._seed("org/a", 0))
    q32, r32 = torch.linalg.qr(torch.randn(4, 4, generator=g, dtype=torch.float32))
    assert not torch.allclose(m0, q32 * torch.sign(torch.diagonal(r32)), atol=1e-4)

    loads = []
    real_load = torch.load

    def spy_load(path, **kwargs):
        loads.append(kwargs)
        return real_load(path, **kwargs)

    monkeypatch.setattr(torch, "load", spy_load)
    assert torch.equal(s.rotation("org/a", 0, 4), m0)
    assert loads == [{"weights_only": True}]


def test_the_legacy_seed_draws_and_caches_another_rotation(tmp_path, monkeypatch):
    import hashlib

    from openinterpretability.core.legacy_names import LEGACY
    from openinterpretability.harness import sisters as s

    digest = hashlib.sha256(f"{LEGACY} sisters org/a 0".encode()).digest()
    assert s._seed("org/a", 0, "legacy") == int.from_bytes(digest[:8])
    monkeypatch.setenv(s.ROTATION_CACHE_ENV, str(tmp_path))
    legacy_path = s.rotation_cache("org/a", 0, 4, "legacy")
    assert legacy_path != s.rotation_cache("org/a", 0, 4)
    assert f"--seed{s._seed('org/a', 0, 'legacy')}--" in legacy_path.name
    legacy = s.rotation("org/a", 0, 4, "legacy")
    assert legacy_path.exists() and not torch.equal(legacy, s.rotation("org/a", 0, 4))
    g = torch.Generator().manual_seed(s._seed("org/a", 0, "legacy"))
    q, r = torch.linalg.qr(torch.randn(4, 4, generator=g, dtype=torch.float64))
    assert torch.allclose(legacy, (q * torch.sign(torch.diagonal(r))).float())


@pytest.mark.parametrize("seed", [None, "legacy"])
def test_find_sisters_passes_the_seed_to_the_rotations(monkeypatch, seed):
    from openinterpretability.harness import sisters as s

    m = s.Match(0, 1, "positive", 0.5)
    seen = []

    def fake_backward(pair, units, matches, name, directions, seed):
        seen.append((name, seed))
        return {(0, 1, "positive"): m}, {0: 0.1}, 7

    monkeypatch.setattr(s, "_forward", lambda pair, units, k, directions: [[m]])
    monkeypatch.setattr(s, "_backward", fake_backward)
    kwargs = {} if seed is None else {"seed": seed}
    found, tokens = s.find_sisters(None, None, [(0, 0, "positive")], [], other_name="o", **kwargs)
    assert seen == [("o", seed or "current")] and tokens == 7
    assert found[(0, 0, "positive")].rotated == 0.1


def test_backward_draws_each_rotation_with_the_seed(monkeypatch):
    from types import SimpleNamespace

    from openinterpretability.harness import sisters as s

    drawn = []

    def fake_rotation(name, layer, width, seed):
        drawn.append((name, layer, seed))
        return torch.eye(width)

    monkeypatch.setattr(s, "rotation", fake_rotation)
    stub = SimpleNamespace(n_layers=1, device=torch.device("cpu"), mlp_width=lambda layer: 2)
    rows = [({0: torch.randn(4, 2)}, {0: torch.randn(4, 2)})]
    pair = SimpleNamespace(source=stub, other=stub, tick=lambda *a: None, rows=lambda a, b: rows)
    matches = [[s.Match(0, 1, "positive", 0.5)]]
    s._backward(pair, [(0, 0, "positive")], matches, "m", None, "legacy")
    assert drawn == [("m", 0, "legacy")]


def test_context_tokenize_shared_boundaries_paired_rows_and_gather(monkeypatch):
    from types import SimpleNamespace

    from openinterpretability.harness import sisters as s

    # _context checks n_positions, then max_position_embeddings, else None.
    assert (
        s._context(SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(n_positions=5))))
        == 5
    )
    assert (
        s._context(
            SimpleNamespace(
                model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=7))
            )
        )
        == 7
    )
    assert s._context(SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace()))) is None
    assert s._context(SimpleNamespace(model=SimpleNamespace())) is None

    # tokenize requires return_offsets_mapping=True, marks zero-width tokens -1, and truncates.
    def strict_tok(text, **kwargs):
        assert kwargs == {"return_offsets_mapping": True}
        return {"input_ids": [10, 11, 12, 13], "offset_mapping": [(0, 0), (0, 2), (2, 4), (4, 6)]}

    r_tok = SimpleNamespace(
        tokenizer=strict_tok, model=SimpleNamespace(config=SimpleNamespace(n_positions=3))
    )
    assert s.tokenize(r_tok, "abcdef") == s.Tokens([10, 11, 12], [-1, 2, 4])

    # shared_boundaries skips i==0 and end<0 on both sides, and keeps end==0 at i>0.
    assert s.shared_boundaries([5, 0, -1], [5, 0, -1]) == ([1], [1])
    assert s.shared_boundaries([3, 5], [-1, 3, 5]) == ([1], [2])
    assert s.shared_boundaries([2, -1, 5], [2, -1, 5]) == ([2], [2])

    # _gather: pad_token_id, fallback 0, attention_mask, meta device, and empty rows dtype.
    seen = []

    class StubGather:
        def __init__(self, pad_id, device):
            self.tokenizer = SimpleNamespace(pad_token_id=pad_id)
            self.device = torch.device(device)

        def run_with_cache(self, enc, layers):
            seen.append(enc)
            b, seq = enc["input_ids"].shape
            return None, {layers[0]: torch.empty(b, seq, 2, device=self.device)}

    orig_to = torch.Tensor.to

    def strict_to(self, *args, **kwargs):
        assert not (args and args[0] is None)
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", strict_to)
    s._gather(StubGather(7, "cpu"), [[1, 2], [3, 4, 5]], [[1], [1, 2]], [0])
    assert seen[-1]["input_ids"].tolist() == [[1, 2, 7], [3, 4, 5]]
    assert seen[-1]["attention_mask"].tolist() == [[1, 1, 0], [1, 1, 1]]

    s._gather(StubGather(None, "cpu"), [[1, 2], [3, 4, 5]], [[], []], [0])
    assert seen[-1]["input_ids"].tolist() == [[1, 2, 0], [3, 4, 5]]

    meta_out = s._gather(StubGather(0, "meta"), [[1, 2]], [[1]], [0])
    assert meta_out[0].device.type == "meta"

    # paired_rows drops texts empty in either model and advances across batches.
    def make_runner(lengths):
        def tok(text, **kw):
            n = lengths[text]
            return {
                "input_ids": list(range(1, n + 1)),
                "offset_mapping": [(i, i + 1) for i in range(n)],
            }

        return SimpleNamespace(
            tokenizer=tok,
            model=SimpleNamespace(config=None),
            device=torch.device("cpu"),
            run_with_cache=lambda enc, layers: (None, {0: torch.zeros(*enc["input_ids"].shape, 2)}),
        )

    ra = make_runner({"empty_a": 0, "t1": 3, "t2": 3})
    rb = make_runner({"empty_a": 2, "t1": 3, "t2": 3})
    batches = list(s.paired_rows(ra, rb, ["empty_a", "t1", "t2"], [0], [0], batch_tokens=3))
    assert len(batches) == 2 and all(a[0].shape == (2, 2) for a, _ in batches)


def test_find_sisters_defaults_progress_and_device_forwarding(tiny_gpt2, monkeypatch):
    from types import SimpleNamespace

    from openinterpretability.harness import sisters as s

    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    ticks = []
    texts = ["abc def ghi", "jkl mno pqr", "stu vwx yza"]
    monkeypatch.setenv(s.ROTATION_CACHE_ENV, "0")
    found, tokens = s.find_sisters(
        runner,
        runner,
        [(0, 0, "positive")],
        texts,
        other_name="tiny",
        batch_tokens=12,
        progress=lambda *a: ticks.append(a),
    )
    assert len(found[(0, 0, "positive")].matches) == 5
    stages = [st for st, _ in ticks]
    assert "forward" in stages and "backward" in stages
    assert ticks[-1] == ("backward", tokens)
    assert stages.count("forward") >= 2
    assert all(isinstance(n, int) and n > 0 for _, n in ticks)

    # Verify _forward and _backward move x, turns, and xs to the target device.
    devices_seen = []

    class SpyCorr:
        def __init__(self, n):
            self.n = 1
            self.sx = torch.zeros(n)

        def add_sources(self, x):
            pass

        def add_targets(self, key, x, y):
            devices_seen.append((x.device.type, y.device.type))

        def pearson(self, key):
            return torch.zeros(self.sx.shape[0], 2)

    orig_to = torch.Tensor.to

    def strict_to(self, *args, **kwargs):
        assert not (args and args[0] is None)
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", strict_to)
    monkeypatch.setattr(s, "Correlations", SpyCorr)
    monkeypatch.setattr(s, "rotation", lambda name, layer, width, seed: torch.eye(width))
    meta_dev = torch.device("meta")
    stub = SimpleNamespace(n_layers=1, device=meta_dev, mlp_width=lambda layer: 2)
    pair = SimpleNamespace(
        source=stub,
        other=stub,
        tick=lambda *a: None,
        rows=lambda a, b: [
            ({0: torch.empty(2, 2, device=meta_dev)}, {0: torch.empty(2, 2, device=meta_dev)})
        ],
    )
    matches = s._forward(pair, [(0, 0, "positive")], 1)
    s._backward(pair, [(0, 0, "positive")], matches, "m", None, "current")
    assert devices_seen == [("meta", "meta"), ("meta", "meta"), ("meta", "meta")]


def test_sisters_builds_tree_once_and_drops_records_before_loading_models(
    tmp_path,
    qwen_runner,  # noqa: F811
    texts,
    record,
    monkeypatch,
):
    import gc
    import inspect

    import openinterpretability.builder.registry.tree as tree_mod
    import openinterpretability.crossmodel.sisters as sisters_mod

    twin = NeuronHookRunner(copy.deepcopy(qwen_runner.model), FakeTokenizer())
    no_prov = _record(record, "tiny-twin", 1, 5, "positive")
    no_prov = no_prov.model_copy(
        update={"submission": no_prov.submission.model_copy(update={"provenance": None})}
    )
    records = [
        _record(record, "tiny", 1, 5, "positive"),
        _record(record, "tiny", 2, 3, "negative", status="REJECTED"),
        no_prov,
        _record(record, "unused", 0, 0, "positive"),
    ]
    assert sisters_mod.verified_poles(records, [], "missing") == {}

    tree_calls = []
    real_build_tree = tree_mod.build_tree

    def spy_tree(recs, errata):
        tree_calls.append(len(recs))
        return real_build_tree(recs, errata)

    monkeypatch.setattr(tree_mod, "build_tree", spy_tree)

    events = []
    real_collect = gc.collect

    def spy_collect(*args, **kwargs):
        events.append("gc")
        return real_collect(*args, **kwargs)

    monkeypatch.setattr(sisters_mod.gc, "collect", spy_collect)

    def load(name, revision):
        frame = inspect.currentframe()
        held = None
        while frame is not None:
            if frame.f_code.co_name == "sisters" or frame.f_code.co_name.startswith(
                "x_sisters__mutmut_"
            ):
                held = "records" in frame.f_locals
                break
            frame = frame.f_back
        events.append(("load", name, held))
        return qwen_runner if name == "tiny" else twin

    out = tmp_path / "sisters.jsonl"
    todo = [("tiny", "tiny-twin"), ("tiny", "third"), ("tiny-twin", "tiny")]
    kw = {"corpus": "c", "corpus_sha256": "0" * 64, "errata": [], "echo": lambda _s: None}
    wrote = sisters(records, load, out, texts[:4], todo, k=2, **kw)
    assert wrote == {("tiny", "tiny-twin"): 1, ("tiny", "third"): 1, ("tiny-twin", "tiny"): 1}
    assert tree_calls == [4]  # built once for all three pairs, not once per pair
    assert events[0] == "gc"
    load_events = [e for e in events if isinstance(e, tuple)]
    assert load_events and all(held is False for _, _, held in load_events)
