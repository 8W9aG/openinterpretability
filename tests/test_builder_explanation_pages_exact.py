"""Exact outputs of openinterpretability/builder/pages/explanation_pages.py (#6491)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace as NS

from openinterpretability.builder.pages import explanation_pages as ep
from openinterpretability.core.records import answer_records as ar
from openinterpretability.crossmodel import embedding_space as es


def _exp_record(
    *,
    written: datetime,
    rec_id: str = "e1",
    model_name: str = "Org/m",
    prompt_id: str = "p1",
    previous: str | None = None,
    prompt_coverage: float | None = 0.4,
    units=None,
    figures=None,
    run=None,
    answer: str = " Paris",
    prompt: str = "The capital of France is",
):
    return NS(
        id=rec_id,
        prompt=prompt,
        model_name=model_name,
        prompt_id=prompt_id,
        answer=answer,
        written=written,
        previous=previous,
        units=units or [],
        prompt_coverage=prompt_coverage,
        figures=figures,
        run=run,
    )


def _answer_view(status: str = "VERIFIED", rec_id: str = "a1", pages=None):
    policy = ar.AnswerPolicy()
    measures = NS(
        clean=2.0,
        all_cut=0.0,
        route_cut=0.2,
        null_cuts=[1.8],
        necessity=0.9,
        sufficiency=0.9,
        corrupted_gap=1.5,
        patching=0.8,
        null_patching=[0.1],
        reviewer_patching={"c1": 0.6, "c2": 0.55},
        reviewer_null_patching={"c1": [0.1, 0.2]},
        separating={"c1": NS(given=False, lead=1.0)},
        controls=[],
        probes=[],
    )
    claim = NS(
        model_name="Org/m",
        prompt_id="p1",
        route=["L3/N7+", "L2/H4"],
        roles={"L3/N7+": "source"},
    )
    rec = NS(
        id=rec_id,
        claim=claim,
        verdict=NS(status=status, measures=measures, policy=policy),
    )
    return ep.AnswerView(record=rec, source=f"wiki/answers/{rec_id}.json", pages=pages)


def test_explanation_answer_and_prompt_views_exact_properties():
    rec1 = _exp_record(
        written=datetime(2026, 11, 17, 1, 0, tzinfo=UTC), rec_id="e1", prompt_coverage=0.25
    )
    rec2 = _exp_record(
        written=datetime(2026, 11, 18, 1, 0, tzinfo=UTC), rec_id="e2", prompt_coverage=0.75
    )
    v1 = ep.ExplanationView(rec1, "wiki/explanations/1.json", changed=[])
    v2 = ep.ExplanationView(
        rec2,
        "wiki/explanations/2.json",
        changed=[{"unit": "L3/N7+", "then": "unstudied", "now": "VERIFIED"}],
    )
    assert v2.prompt_href == "models/Org--m/explanations/p1.html"
    assert v2.href == "models/Org--m/explanations/p1/e2.html"
    assert v1.stale is False and v2.stale is True

    a_ver1 = _answer_view("VERIFIED", "a1")
    a_ver2 = _answer_view("VERIFIED", "a2", pages={"models/Org--m/L3/N7.html"})
    a_rej = _answer_view("REJECTED", "a3")
    assert a_ver1.href == "models/Org--m/explanations/p1/answers/a1.html"
    assert a_ver1.status == "VERIFIED"
    assert a_ver1.margins == ar.margins(
        a_ver1.record.verdict.measures, a_ver1.record.verdict.policy
    )
    assert a_ver1.null_levels == {
        "c1": ar.null_level([0.1, 0.2], a_ver1.record.verdict.policy),
        "c2": ar.null_level([], a_ver1.record.verdict.policy),
    }
    assert a_ver1.gated_prompts == ["c2"]  # the model does not follow c1 (rule 1.3)
    assert a_ver1.route == [
        {"unit": "L3/N7+", "role": "source", "href": "models/Org--m/L3/N7.html"},
        {"unit": "L2/H4", "role": "", "href": "models/Org--m/L2/H4.html"},
    ]
    assert a_ver2.route == [
        {"unit": "L3/N7+", "role": "source", "href": "models/Org--m/L3/N7.html"},
        {"unit": "L2/H4", "role": "", "href": None},
    ]

    p_empty = ep.PromptView([v2, v1], answers=[])
    assert p_empty.answer is None
    assert p_empty.standing_answer is None
    assert p_empty.understood is False
    assert p_empty.newest is v2
    assert p_empty.record is rec2
    assert p_empty.changed == v2.changed
    assert p_empty.stale is True
    assert p_empty.href == "models/Org--m/explanations/p1.html"
    assert p_empty.best_coverage == 0.75
    assert p_empty.model_href == "models/Org--m/index.html"
    assert p_empty.legacy_href == "explanations/Org--m/p1.html"

    p_unver = ep.PromptView([v2], answers=[a_rej])
    assert p_unver.answer is a_rej
    assert p_unver.standing_answer is a_rej
    assert p_unver.understood is False

    p_ver = ep.PromptView([v2], answers=[a_ver1, a_ver2, a_rej])
    assert p_ver.answer is a_rej
    assert p_ver.standing_answer is a_ver2
    assert p_ver.understood is True

    no_cov = ep.PromptView(
        [ep.ExplanationView(_exp_record(written=rec1.written, prompt_coverage=None), "s")]
    )
    assert no_cov.best_coverage is None


def test_unit_href_built_unit_href_and_by_model():
    assert ep.unit_href("Org--m/L3/N7-positive") == "models/Org--m/L3/N7.html"
    assert ep.unit_href("Org--m/L3/N7-negative") == "models/Org--m/L3/N7.html"
    assert ep.unit_href("Org--m/L2/H4") == "models/Org--m/L2/H4.html"
    assert ep.unit_href(None) is None
    assert ep.unit_href("not-a-slug") is None

    href = "models/Org--m/L3/N7.html"
    assert ep.built_unit_href("Org--m/L3/N7-positive", None) == href
    assert ep.built_unit_href("Org--m/L3/N7-positive", {href}) == href
    assert ep.built_unit_href("Org--m/L3/N7-positive", set()) is None
    assert ep.built_unit_href("bad", None) is None

    v_a1 = NS(record=NS(model_name="A"))
    v_b1 = NS(record=NS(model_name="B"))
    v_a2 = NS(record=NS(model_name="A"))
    assert ep.by_model([v_a1, v_b1, v_a2]) == {"A": [v_a1, v_a2], "B": [v_b1]}


def test_view_tracks_status_changes_stopped_skips_and_broad_units(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "openinterpretability.core.analysis.explanation.is_broad",
        lambda verdict: verdict.is_broad_flag,
    )
    wiki_dir = tmp_path / "wiki"
    path = wiki_dir / "explanations" / "Org--m" / "p1" / "r.json"
    rec = _exp_record(
        written=datetime(2026, 11, 17, tzinfo=UTC),
        units=[
            NS(unit="C1", slug=None, status="VERIFIED"),
            NS(unit="L1/N1+", slug="Org--m/L1/N1-positive", status="VERIFIED"),
            NS(unit="L1/N2+", slug="Org--m/L1/N2-positive", status="unstudied"),
            NS(unit="L1/N3+", slug="Org--m/L1/N3-positive", status="stopped"),
            NS(unit="L1/N4+", slug="Org--m/L1/N4-positive", status="VERIFIED"),
            NS(unit="L1/N5+", slug="Org--m/L1/N5-positive", status="unstudied"),
        ],
    )
    states = {
        "Org--m/L1/N1-positive": NS(
            standing=("VERIFIED",), record=NS(verdict=NS(is_broad_flag=True))
        ),
        "Org--m/L1/N2-positive": NS(
            standing=("VERIFIED",), record=NS(verdict=NS(is_broad_flag=False))
        ),
        "Org--m/L1/N3-positive": NS(
            standing=("VERIFIED",), record=NS(verdict=NS(is_broad_flag=False))
        ),
    }
    view = ep._view(path, rec, states, wiki_dir)
    assert view.source == "wiki/explanations/Org--m/p1/r.json"
    assert view.changed == [
        {"unit": "L1/N2+", "then": "unstudied", "now": "VERIFIED"},
        {"unit": "L1/N4+", "then": "VERIFIED", "now": "unstudied"},
    ]
    assert view.broad == {"Org--m/L1/N1-positive"}


def test_load_views_sorts_links_previous_scrubs_and_loads_answers(tmp_path, monkeypatch):
    wiki_dir = tmp_path / "wiki"
    wiki_dir.mkdir()
    assert ep.load_views(wiki_dir) == []

    r1 = _exp_record(
        written=datetime(2026, 11, 17, 1, 0, tzinfo=UTC),
        rec_id="e1",
        prompt_id="p1",
        units=[NS(unit="L1/N1+", slug="Org--m/L1/N1-positive", status="unstudied")],
    )
    r2 = _exp_record(
        written=datetime(2026, 11, 19, 1, 0, tzinfo=UTC),
        rec_id="e2",
        prompt_id="p1",
        previous="e1",
    )
    r_other = _exp_record(
        written=datetime(2026, 11, 18, 1, 0, tzinfo=UTC), rec_id="e3", prompt_id="p2"
    )

    p1a = wiki_dir / "explanations" / "Org--m" / "p1" / "e1.json"
    p1b = wiki_dir / "explanations" / "Org--m" / "p1" / "e2.json"
    p2 = wiki_dir / "explanations" / "Org--m" / "p2" / "e3.json"
    ans_path = wiki_dir / "answers" / "Org--m" / "p1" / "a1.json"

    scrubbed = []

    def fake_scrub(obj):
        scrubbed.append(obj)
        return obj

    loaded_states_with = []

    def fake_load_states(w):
        loaded_states_with.append(w)
        return {
            "Org--m/L1/N1-positive": NS(
                standing=("VERIFIED",), record=NS(verdict=NS(explanation_scores=None))
            )
        }

    answer_queries = []

    def fake_load_answers(w, m, pid):
        answer_queries.append((w, m, pid))
        return [(ans_path, fake_ans)] if pid == "p1" else []

    fake_ans = NS(id="a1", claim=NS(model_name="Org/m", prompt_id="p1"))
    monkeypatch.setattr(
        "openinterpretability.core.records.explanation_records.load_all",
        lambda w: {"p2": [(p2, r_other)], "p1": [(p1a, r1), (p1b, r2)]},
    )
    monkeypatch.setattr("openinterpretability.planning.planner.load_states", fake_load_states)
    monkeypatch.setattr("labinacan.site.pii.scrub", fake_scrub)
    monkeypatch.setattr(
        "openinterpretability.core.records.answer_records.load_paths", fake_load_answers
    )
    monkeypatch.setattr("openinterpretability.core.analysis.explanation.is_broad", lambda v: False)

    prompts = ep.load_views(wiki_dir)
    assert loaded_states_with == [wiki_dir]
    assert answer_queries == [(wiki_dir, "Org/m", "p2"), (wiki_dir, "Org/m", "p1")]
    assert [p.record.prompt_id for p in prompts] == ["p1", "p2"]
    assert [v.record.id for v in prompts[0].explanations] == ["e2", "e1"]
    assert prompts[0].explanations[0].previous is prompts[0].explanations[1]
    assert prompts[0].explanations[1].previous is None
    assert prompts[0].explanations[1].changed == [
        {"unit": "L1/N1+", "then": "unstudied", "now": "VERIFIED"}
    ]
    assert len(prompts[0].answers) == 1
    assert prompts[0].answers[0].record is fake_ans
    assert prompts[0].answers[0].source == "wiki/answers/Org--m/p1/a1.json"
    assert len(scrubbed) == 4  # 3 explanations + 1 answer

    # Explicit states skips load_states.
    loaded_states_with.clear()
    ep.load_views(wiki_dir, states={})
    assert loaded_states_with == []


def test_render_explanations_write_space_write_routes_and_write_figures(tmp_path, monkeypatch):
    calls = []

    class FakeRender:
        def __init__(self, out):
            self.output_dir = out
            self.report = NS(pages=[])

        def __call__(self, path, template, **ctx):
            calls.append((path, template, ctx))

    render = FakeRender(tmp_path / "site")
    ep.render_explanations(render, [])
    assert calls == []

    # write_space: missing -> None, present -> writes compact JSON (even if parent dir exists).
    space_models = []
    missing = tmp_path / "no-space.json"
    monkeypatch.setattr(
        es, "path_for", lambda model, root=None: space_models.append(model) or missing
    )
    assert ep.write_space(render, "Org/m") is None
    assert space_models == ["Org/m"]

    space_src = tmp_path / "space.json"
    space_src.write_text(
        json.dumps({"layers": [0, 1], "cloud": [[[1, 2, 3]]], "extra": "dropped"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(es, "path_for", lambda model, root=None: space_src)
    (render.output_dir / "models" / "Org--m").mkdir(parents=True)
    space_href = ep.write_space(render, "Org/m")
    assert space_href == "models/Org--m/embedding-space.json"
    target = render.output_dir / space_href
    assert target.read_text(encoding="utf-8") == '{"layers":[0,1],"cloud":[[[1,2,3]]]}'

    # write_routes: empty -> {}, non-empty -> writes svg and static (fallback to svg).
    ans1 = _answer_view("VERIFIED", "a1")
    ans2 = _answer_view("REJECTED", "a2")
    route_recs = []
    monkeypatch.setattr(
        "openinterpretability.builder.figures.route_figures.answer_figures",
        lambda rec: route_recs.append(rec) or [],
    )
    assert ep.write_routes(render, ans1) == {}
    assert route_recs == [ans1.record]

    d_moving = NS(name="route-0", svg="<svg>m</svg>", static="<svg>s</svg>")
    d_still = NS(name="route-1", svg="<svg>only</svg>", static=None)
    monkeypatch.setattr(
        "openinterpretability.builder.figures.route_figures.answer_figures",
        lambda rec: [("p1", d_moving), ("p2", d_still)],
    )
    routes = ep.write_routes(render, ans1)
    assert routes == {"p1": d_moving, "p2": d_still}
    rfolder = render.output_dir / "models/Org--m/explanations/p1/answers/a1"
    assert (rfolder / "fig-route-0.svg").read_text(encoding="utf-8") == "<svg>m</svg>"
    assert (rfolder / "fig-route-0-static.svg").read_text(encoding="utf-8") == "<svg>s</svg>"
    assert (rfolder / "fig-route-1.svg").read_text(encoding="utf-8") == "<svg>only</svg>"
    assert (rfolder / "fig-route-1-static.svg").read_text(encoding="utf-8") == "<svg>only</svg>"

    # write_figures: missing attrs use defaults, and fresh output_dir exercises parents=True.
    fig_render = FakeRender(tmp_path / "site_figs")
    v_no_attr = ep.ExplanationView(
        NS(model_name="Org/m", prompt_id="p1", id="e0"), "wiki/explanations/b.json"
    )
    assert ep.write_figures(fig_render, v_no_attr) == []

    seen_with_run = []
    f_moving = NS(name="graph", svg="<svg>g</svg>", static="<svg>gs</svg>")
    f_still = NS(name="waterfall", svg="<svg>w</svg>", static=None)

    def fake_with_run(data, run, answer):
        seen_with_run.append((data, run, answer))
        return [f_moving, f_still]

    monkeypatch.setattr(
        "openinterpretability.builder.figures.explanation_figures.with_run", fake_with_run
    )
    rec_bare = _exp_record(written=datetime(2026, 11, 17, tzinfo=UTC))
    v_figs = ep.ExplanationView(
        NS(
            model_name="Org/m",
            prompt_id="p1",
            prompt="The capital of France is",
            id="e1",
            answer=" Paris",
            figures="FIGDATA",
            written=rec_bare.written,
        ),
        "wiki/explanations/f.json",
    )
    drawn = ep.write_figures(fig_render, v_figs)
    assert drawn == [f_moving, f_still]
    assert seen_with_run == [("FIGDATA", None, " Paris")]
    ffolder = fig_render.output_dir / "models/Org--m/explanations/p1/e1"
    assert (ffolder / "fig-graph.svg").read_text(encoding="utf-8") == "<svg>g</svg>"
    assert (ffolder / "fig-graph-static.svg").read_text(encoding="utf-8") == "<svg>gs</svg>"
    assert (ffolder / "fig-waterfall.svg").read_text(encoding="utf-8") == "<svg>w</svg>"
    assert not (ffolder / "fig-waterfall-static.svg").exists()

    # render_explanations: exercises index, prompt, redirect, answers (with/without route3d), views.
    monkeypatch.setattr(
        "openinterpretability.builder.figures.route_figures.route3d",
        lambda rec: {"pts": [1]} if rec.id == "a1" else None,
    )
    redirects = []
    monkeypatch.setattr(
        "labinacan.site.render.write_redirect",
        lambda old, target, report: redirects.append((old, target, report)),
    )
    prompt = ep.PromptView([v_figs], answers=[ans1, ans2])
    pages = {"models/Org--m/L3/N7.html"}
    ep.render_explanations(render, [prompt], pages=pages)
    assert [c[:2] for c in calls] == [
        ("explanations/index.html", "explanations/explanations.html"),
        ("models/Org--m/explanations/p1.html", "explanations/explanation_prompt.html"),
        ("models/Org--m/explanations/p1/answers/a1.html", "explanations/answer.html"),
        ("models/Org--m/explanations/p1/answers/a2.html", "explanations/answer.html"),
        ("models/Org--m/explanations/p1/e1.html", "explanations/explanation.html"),
    ]
    assert calls[0][2]["groups"] == {"Org/m": [prompt]}
    assert calls[1][2]["prompt"] is prompt
    # The prompt's illustration (#4932): one file, shown on the prompt's page and each view's.
    illustration = {"href": "models/Org--m/explanations/p1/illustration.svg",
                    "alt": "Illustration: the Eiffel Tower rising out of mist above the "
                           "rooftops and the river"}  # fmt: skip
    assert calls[1][2]["illustration"] == illustration
    assert calls[4][2]["illustration"] == illustration
    drawn = (render.output_dir / illustration["href"]).read_text(encoding="utf-8")
    assert drawn.startswith('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 300">')
    assert redirects == [
        (
            render.output_dir / "explanations/Org--m/p1.html",
            "../../models/Org--m/explanations/p1.html",
            render.report,
        )
    ]
    assert ans1.pages == pages and ans2.pages == pages
    assert calls[2][2]["answer"] is ans1 and calls[2][2]["prompt"] is prompt
    assert calls[2][2]["route3d"] == {"pts": [1], "space_href": space_href}
    assert calls[2][2]["routes"] == routes
    assert calls[3][2]["answer"] is ans2 and calls[3][2]["prompt"] is prompt
    assert calls[3][2]["route3d"] is None
    assert calls[4][2]["view"] is v_figs and calls[4][2]["prompt"] is prompt
    assert calls[4][2]["figures"] == [f_moving, f_still]
    u_href = calls[4][2]["unit_href"]
    assert u_href("Org--m/L3/N7-positive") == "models/Org--m/L3/N7.html"
    assert u_href("Org--m/L2/H4") is None
