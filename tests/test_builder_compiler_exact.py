"""Exact unit tests for openinterpretability.builder.compiler."""

from __future__ import annotations

import math
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from jinja2 import ChoiceLoader, PackageLoader, StrictUndefined

from openinterpretability import __version__, record_schema
from openinterpretability.builder import compiler
from openinterpretability.builder.figures import charts, palette, pieces, statuses
from openinterpretability.builder.figures.heat import HeatToken, heat_html, values_rows
from openinterpretability.builder.pages import experiment_view
from openinterpretability.builder.pages import pole_scans as pole_scans_module
from openinterpretability.builder.pages.agents import agent_href
from openinterpretability.builder.registry.corpora import language_mix
from openinterpretability.builder.registry.significance import evidence_strength
from openinterpretability.builder.registry.tree import LayerNode, ModelNode, UnitNode
from openinterpretability.core.agent_names import canonical_agent
from openinterpretability.core.analysis.explanation import is_broad
from openinterpretability.core.exceptions import RegistryError
from openinterpretability.core.identifiers import NeuronIdentifier
from openinterpretability.core.project import project_links
from openinterpretability.core.schemas import (
    ActivatingExample,
    AuditRecord,
    CounterfactualPair,
    ExperimentProvenance,
    LookaheadProfile,
    NeuronAuditSubmission,
    VerificationVerdict,
)
from openinterpretability.planning.planner import configured_licenses


def _record(
    *,
    ts: datetime | None = None,
    layer: int = 1,
    neuron_idx: int = 2,
    pole: str = "positive",
) -> AuditRecord:
    return AuditRecord(
        submission=NeuronAuditSubmission(
            identifier=NeuronIdentifier(
                model_name="org/m", layer=layer, neuron_idx=neuron_idx, pole=pole
            ),
            natural_language_explanation="fires on x",
            activating_tokens=["x"],
            counterfactuals=[
                CounterfactualPair(base_prompt="a", counterfactual_prompt="b", expected_delta=0.5)
            ],
            lookahead=LookaheadProfile(is_lookahead=False, kl_divergence=0.0),
            submitting_agent_model="agent-a",
            provenance=ExperimentProvenance(
                selection="random",
                dtype="float32",
                corpus="demo",
                n_snippets=10,
                tokens_scanned=100,
                harness_version="1.0.0",
            ),
        ),
        verdict=VerificationVerdict(
            status="VERIFIED",
            confidence_score=0.9,
            reviewer_agent_model="agent-b",
            timestamp=ts or datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
            adversarial_test_results=[],
        ),
    )


def test_build_report_defaults_and_load_records(tmp_path: Path) -> None:
    rep = compiler.BuildReport(tmp_path, 3, 2)
    assert rep.output_dir == tmp_path
    assert rep.records_loaded == 3
    assert rep.experiments_published == 2
    assert rep.pages == []
    assert rep.parquet is None

    r1 = _record(neuron_idx=1)
    r2 = _record(neuron_idx=2)
    (tmp_path / "b").mkdir()
    (tmp_path / "a").mkdir()
    (tmp_path / "b" / "2.json").write_text(r2.model_dump_json())
    (tmp_path / "a" / "1.json").write_text(r1.model_dump_json())
    (tmp_path / "a" / "note.txt").write_text("not json")

    loaded = compiler.load_records(str(tmp_path))  # type: ignore[arg-type]
    assert [r.submission.identifier.neuron_idx for r in loaded] == [1, 2]

    bad = tmp_path / "a" / "0.json"
    bad.write_text('{"bad": true}')
    with pytest.raises(RegistryError) as exc_info:
        compiler.load_records(tmp_path)
    assert str(exc_info.value).startswith(f"{bad}: invalid audit record\n")
    assert exc_info.value.__cause__ is not None


def test_environment_and_owned_paths() -> None:
    assert compiler.OWNED_PATHS == (
        "index.html",
        "about.html",
        "404.html",
        "learned-baseline.html",
        "models",
        "agents",
        "users",
        "neurons",
        "research",
        "posts",
        "data",
        "pagefind",
        "schema",
        "fixes",
        "benchmarks",
        "patches",
    )
    assert compiler.OUTCOMES == {
        (True, False): "missed",
        (False, True): "false alarm",
        (True, True): "hit",
        (False, False): "correct rejection",
    }

    env1 = compiler._environment()
    assert env1 is compiler._base_environment()
    assert env1.globals["grid_scale"] == 1
    assert isinstance(env1.loader, ChoiceLoader)
    assert len(env1.loader.loaders) == 2
    l0, l1 = env1.loader.loaders
    assert isinstance(l0, PackageLoader) and l0.package_name == "openinterpretability.builder"
    assert l0.package_path == "templates"
    assert isinstance(l1, PackageLoader) and l1.package_name == "labinacan.site"
    assert l1.package_path == "templates"
    assert env1.autoescape("page.html") is True
    assert env1.autoescape("page.txt") is False
    assert env1.undefined is StrictUndefined
    assert env1.trim_blocks is True
    assert env1.lstrip_blocks is True
    assert env1.auto_reload is False
    for name in ("pct", "pct_fine", "num", "thousands", "pval"):
        assert name in env1.filters
    assert env1.globals["roles"] is compiler.ROLES
    assert env1.globals["charts"] is charts
    assert env1.globals["pieces"] is pieces
    assert env1.globals["statuses"] is statuses
    assert env1.globals["is_broad"] is is_broad
    assert env1.globals["palette"] is palette
    assert env1.globals["agent_href"] is agent_href
    assert env1.globals["agent_name"] is canonical_agent
    assert env1.globals["evidence_strength"] is evidence_strength
    assert env1.globals["language_mix"] is language_mix
    assert env1.globals["heat_html"] is heat_html
    assert env1.globals["values_rows"] is values_rows
    assert env1.globals["record_schema"] == record_schema.current().as_posix()

    env7 = compiler._environment(7)
    assert env7 is env1
    assert env7.globals["grid_scale"] == 7


def test_explanation_view_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    assert compiler.explanation_view(None, 2.0) is None
    monkeypatch.setattr(experiment_view, "is_offensive", lambda text: "bad" in text)

    def win(tokens, activations, label, judged, highlighted=(), text="ok"):
        return NS(
            tokens=tokens,
            activations=activations,
            label=label,
            judged=judged,
            highlighted=list(highlighted),
            text=text,
        )

    w_missed_lo = win(["a\nb", "c"], [-0.5, 0.5], True, False, [1], text="bad")
    w_missed_hi = win(["x", "y", "z"], [-0.0, 2.5, 1.2346], True, False, [0], text="ok")
    w_fa = win(["f"], [0.4], False, True, text="ok")
    w_hit = win(["h"], [0.5], True, True, text="ok")
    w_cr = win([], [], False, False, text="ok")
    w_unjudged = win(["u"], [9.0], True, None, text="ok")

    f_agree_hi = win(["fa"], [5.0], True, True)
    f_disagree_lo = win(["fd1"], [1.0], True, False)
    f_disagree_hi = win(["fd2"], [3.0], False, True)

    scores = NS(
        threshold=0.5,
        detection_windows=[w_unjudged, w_cr, w_hit, w_fa, w_missed_lo, w_missed_hi],
        fuzzing_windows=[f_agree_hi, f_disagree_lo, f_disagree_hi],
    )
    view = compiler.explanation_view(scores, 2.0)
    assert view is not None
    assert view["s"] is scores
    assert [r["outcome"] for r in view["detection"]] == [
        "missed",
        "missed",
        "false alarm",
        "hit",
        "correct rejection",
        "not judged",
    ]
    assert [r["w"] for r in view["detection"][:2]] == [w_missed_hi, w_missed_lo]
    assert view["detection"][0]["peak"] == 2.5
    assert view["detection"][0]["offensive"] is False
    assert view["detection"][1]["offensive"] is True
    assert view["detection"][4]["peak"] == 0
    assert view["detection"][4]["tokens"] == []

    # Exact HeatToken fields: newline replacement, clamping, rounding, -0.0 -> +0.0, peak, mark
    toks_hi = view["detection"][0]["tokens"]
    assert toks_hi == [
        HeatToken("x", 0.0, 0.0, False, True),
        HeatToken("y", 1.0, 2.5, True, False),
        HeatToken("z", 0.617, 1.2346, False, False),
    ]
    assert math.copysign(1.0, toks_hi[0].value) == 1.0

    toks_lo = view["detection"][1]["tokens"]
    assert toks_lo == [
        HeatToken("a↵b", 0.0, -0.5, False, False),
        HeatToken("c", 0.25, 0.5, True, True),  # peak act == threshold -> True
    ]
    # Peak strictly below threshold -> peak flag is False
    assert view["detection"][2]["tokens"] == [HeatToken("f", 0.2, 0.4, False, False)]

    assert [r["w"] for r in view["fuzzing"]] == [f_disagree_hi, f_disagree_lo, f_agree_hi]
    assert view["counts"] == {
        "missed": 2,
        "false alarm": 1,
        "hit": 1,
        "correct rejection": 1,
    }

    # scale == 0 falls back to 1.0
    zero_scale = compiler.explanation_view(
        NS(threshold=0.5, detection_windows=[win(["t"], [0.5], True, True)], fuzzing_windows=[]),
        0.0,
    )
    assert zero_scale is not None
    assert zero_scale["detection"][0]["tokens"][0].shade == 0.5

    # Mismatched tokens/activations raises ValueError (strict=True)
    bad_scores = NS(
        threshold=0.5,
        detection_windows=[win(["a", "b"], [1.0], True, True)],
        fuzzing_windows=[],
    )
    with pytest.raises(ValueError):
        compiler.explanation_view(bad_scores, 1.0)


def test_experiment_view_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    examples = [
        ActivatingExample(
            text=f"bad {i}" if i in (1, 13) else f"ok {i}",
            tokens=["t"],
            activations=[float(i)],
            max_activation=float(i),
            max_token_index=0,
        )
        for i in range(14)
    ]
    sub = NS(
        identifier=NS(model_slug="org--m", layer=2),
        correlated_neurons=[NS(neuron_idx=3), NS(neuron_idx=4)],
        activation_histogram="hist",
        max_activation=None,
        counterfactuals="cf",
        vocabulary_lens="vl",
        top_examples=examples,
        sister_of="org--m/L2/N9-positive",
    )
    verdict = NS(causal_metrics="cm", explanation_scores="es")
    exp = NS(record=NS(submission=sub, verdict=verdict))

    seen = {}
    monkeypatch.setattr(
        experiment_view,
        "record_wiring",
        lambda rec, rows: (seen.update(rec=rec, rows=rows), ("w1", "w2", True))[1],
    )
    monkeypatch.setattr(
        experiment_view,
        "wiring_view",
        lambda w, slug, studied: (
            f"{w}:{slug}" if w == "w1" and studied == {"models/org--m/L2/N3.html"} else None
        ),
    )
    monkeypatch.setattr(experiment_view.charts, "histogram_bars", lambda h: f"bars:{h}")
    monkeypatch.setattr(
        experiment_view.charts, "probe_chart", lambda v, m: f"probes:{v is verdict}:{m}"
    )
    monkeypatch.setattr(experiment_view.charts, "causal_chart", lambda c, cf: f"causal:{c}:{cf}")
    monkeypatch.setattr(experiment_view.charts, "vocab_chart", lambda vl: f"vocab:{vl}")
    monkeypatch.setattr(experiment_view, "token_heat", lambda ex, scale: (ex.text, scale))
    monkeypatch.setattr(experiment_view, "is_offensive", lambda text: text.startswith("bad"))
    monkeypatch.setattr(experiment_view, "explanation_view", lambda es, scale: (es, scale))
    monkeypatch.setattr(compiler.sister_lib, "sister_source_href", lambda ref: f"href:{ref}")

    studied = {"models/org--m/L2/N3.html"}
    view = compiler._experiment_view(exp, studied, rows=None, circuit="circ.html")  # type: ignore[arg-type]
    assert seen == {"rec": exp.record, "rows": {}}
    assert view == {
        "e": exp,
        "sub": sub,
        "verdict": verdict,
        "ident": sub.identifier,
        "c": "cm",
        "bars": "bars:hist",
        "probes": "probes:True:None",
        "causal": "causal:cm:cf",
        "vocab": "vocab:vl",
        "examples": [(f"bad {i}" if i == 1 else f"ok {i}", 0.0) for i in range(12)],
        "offensive_examples": [1, 13],
        "correlated": [
            {"c": sub.correlated_neurons[0], "href": "models/org--m/L2/N3.html"},
            {"c": sub.correlated_neurons[1], "href": None},
        ],
        "scores": ("es", 0.0),
        "wiring": ["w1:org--m"],
        "wiring_backfilled": True,
        "circuit": "circ.html",
        "sister_of": {"ref": "org--m/L2/N9-positive", "href": "href:org--m/L2/N9-positive"},
    }

    # Explicit rows, max_activation, and sister_of=None
    sub.max_activation = 4.0
    sub.sister_of = None
    seen.clear()
    view2 = compiler._experiment_view(exp, studied, rows={"k": 1})  # type: ignore[arg-type]
    assert seen == {"rec": exp.record, "rows": {"k": 1}}
    assert view2["probes"] == "probes:True:4.0"
    assert view2["examples"][0] == ("ok 0", 4.0)
    assert view2["scores"] == ("es", 4.0)
    assert view2["circuit"] is None
    assert view2["sister_of"] is None


def test_pole_scans_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    head = UnitNode("m", 0, 0, "h.html", kind="attn_head")
    assert compiler.pole_scans(head) is None

    empty_neuron = UnitNode("m", 0, 0, "n.html")
    assert compiler.pole_scans(empty_neuron) is None

    t1 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 1, 11, 0, tzinfo=UTC)

    def ex(val: float, name: str):
        return NS(max_activation=val, name=name)

    monkeypatch.setattr(
        pole_scans_module,
        "token_heat",
        lambda example, scale, before, after: (example.name, scale, before, after),
    )

    # Shared scan from newest experiment with opposite_pole
    e_old_both = NS(
        side="positive",
        record=NS(
            verdict=NS(timestamp=t1),
            submission=NS(
                identifier=NS(pole="positive"),
                top_examples=[ex(1.0, "old-p")],
                opposite_pole=NS(pole="negative", top_examples=[ex(1.0, "old-n")]),
            ),
        ),
    )
    e_new_both = NS(
        side="positive",
        record=NS(
            verdict=NS(timestamp=t2),
            submission=NS(
                identifier=NS(pole="positive"),
                top_examples=[ex(1.0, "p1"), ex(4.0, "p2"), ex(2.0, "p3"), ex(3.0, "p4")],
                opposite_pole=NS(pole="negative", top_examples=[ex(2.5, "n1")]),
            ),
        ),
    )
    neuron_shared = UnitNode("m", 0, 0, "n.html", experiments=[e_old_both, e_new_both])
    res = compiler.pole_scans(neuron_shared)
    assert res == {
        "shared": e_new_both,
        "poles": [
            {
                "pole": "positive",
                "max": 4.0,
                "examples": [
                    ("p1", 4.0, 20, 5),
                    ("p2", 4.0, 20, 5),
                    ("p3", 4.0, 20, 5),
                ],
                "source": e_new_both,
            },
            {
                "pole": "negative",
                "max": 2.5,
                "examples": [("n1", 2.5, 20, 5)],
                "source": e_new_both,
            },
        ],
    }

    # Separate scans (no opposite_pole): newest per pole wins, missing pole has empty examples
    e_pos_old = NS(
        side="positive",
        record=NS(
            verdict=NS(timestamp=t1),
            submission=NS(
                identifier=NS(pole="positive"),
                top_examples=[ex(9.0, "old")],
                opposite_pole=None,
            ),
        ),
    )
    e_pos_new = NS(
        side="positive",
        record=NS(
            verdict=NS(timestamp=t2),
            submission=NS(
                identifier=NS(pole="positive"),
                top_examples=[ex(3.0, "new1"), ex(1.0, "new2"), ex(2.0, "new3")],
                opposite_pole=None,
            ),
        ),
    )
    neuron_sep = UnitNode("m", 0, 0, "n.html", experiments=[e_pos_old, e_pos_new])
    res2 = compiler.pole_scans(neuron_sep, n=2)
    assert res2 == {
        "shared": None,
        "poles": [
            {
                "pole": "positive",
                "max": 3.0,
                "examples": [("new1", 3.0, 20, 5), ("new2", 3.0, 20, 5)],
                "source": e_pos_new,
            },
            {
                "pole": "negative",
                "max": 0.0,
                "examples": [],
                "source": None,
            },
        ],
    }


def test_site_context_agents_and_index(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    t1 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 2, 10, 0, tzinfo=UTC)
    e1 = NS(record=NS(verdict=NS(timestamp=t1)))
    e2 = NS(record=NS(verdict=NS(timestamp=t2)))

    ctx_empty = compiler._site_context("My Site", None, [])
    assert ctx_empty == {
        **project_links(),
        "site_title": "My Site",
        "home_label": "Registry",
        "corpus_sources": {},
        "model_licenses": configured_licenses(),
        "version": __version__,
        "pending": [],
        "updated_at": None,
        "baselines": {},
    }
    ctx_full = compiler._site_context("S", {"a": 1}, [e1, e2], pending=(x for x in ["p1"]))
    assert ctx_full["corpus_sources"] == {"a": 1}
    assert ctx_full["pending"] == ["p1"]
    assert ctx_full["updated_at"] == t2

    # _render_agents
    calls: list[tuple] = []
    fake_agents = [NS(href="agents/a1.html")]
    fake_people = [NS(href="users/u1.html")]
    monkeypatch.setattr(compiler, "agents_view", lambda exps: fake_agents if exps == ["e"] else [])
    monkeypatch.setattr(
        compiler, "contributors_view", lambda exps: fake_people if exps == ["e"] else []
    )
    monkeypatch.setattr(
        compiler,
        "legacy_redirects",
        lambda ag: {"agents/old.html": "agents/new-name.html"} if ag is fake_agents else {},
    )
    redirects: list[tuple] = []
    monkeypatch.setattr(compiler, "write_redirect", lambda *a: redirects.append(a))

    def render(href, tmpl, **kw):
        calls.append((href, tmpl, kw))

    out_agents = compiler._render_agents(render, ["e"], tmp_path, "rep")
    assert out_agents is fake_agents
    assert calls == [
        (
            "agents/index.html",
            "agents/agents.html",
            {"agents": fake_agents, "contributors": fake_people},
        ),
        ("users/u1.html", "agents/user.html", {"user": fake_people[0]}),
        ("agents/a1.html", "agents/agent.html", {"agent": fake_agents[0]}),
    ]
    assert redirects == [(tmp_path / "agents/old.html", "new-name.html", "rep")]

    # _render_index with and without baseline
    calls.clear()
    monkeypatch.setattr(
        compiler, "explore_focus", lambda m, d: {"model": "m-focus", "args": (m, d)}
    )
    monkeypatch.setattr(compiler, "focus_model_node", lambda m, name: ("focus", m, name))
    monkeypatch.setattr(compiler, "dashboard", lambda v, m: ("dash", v, m))
    monkeypatch.setattr(compiler, "false_discovery", lambda m: ("fdr", m))
    monkeypatch.setattr(compiler, "reviewer_agreement", lambda m: ("agree", m))
    monkeypatch.setattr(compiler, "contested_units", lambda m: ("contested", m))

    st_no = {"verdicts": "v", "baseline": []}
    compiler._render_index(render, ["m"], ["a"], st_no, ["d"])
    assert calls == [
        (
            "index.html",
            "index.html",
            {
                "models": ["m"],
                "explore": {"model": "m-focus", "args": (["m"], ["d"])},
                "focus_model": ("focus", ["m"], "m-focus"),
                "stats": st_no,
                "dashboard": ("dash", "v", ["m"]),
                "agents": ["a"],
                "fdr": ("fdr", ["m"]),
                "agreement": ("agree", ["m"]),
                "contested": ("contested", ["m"]),
            },
        )
    ]

    calls.clear()
    st_yes = {"verdicts": "v", "baseline": [{"x": 1}]}
    compiler._render_index(render, ["m"], ["a"], st_yes, ["d"])
    assert calls[1] == ("learned-baseline.html", "learned-baseline.html", {"stats": st_yes})


def test_render_model_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    e1 = NS(href="e1.html")
    e2 = NS(href="e2.html")
    u_neuron = UnitNode("org/m", 0, 1, "n1.html", experiments=[e1, e2])
    u_sup = UnitNode(
        "org/m", 0, 0, "s0.html", kind="superposition", superposition_id="0123456789ab"
    )
    stopped = NS(href="n9.html", idx=9)
    stopped_u = UnitNode("org/m", 0, 9, "n9.html")
    layer = LayerNode("org/m", 0, "l0.html", units=[u_neuron, u_sup], stopped=[stopped])
    model = ModelNode("org/m", "org--m", 1, "m.html", layers=[layer])

    rendered: list[tuple] = []

    def render(href, tmpl, **kw):
        rendered.append((href, tmpl, kw))

    full_events: list = []

    @contextmanager
    def fake_full(exps):
        full_events.append(("enter", exps))
        yield
        full_events.append(("exit", exps))

    monkeypatch.setattr(
        compiler,
        "circuits_and_hubs",
        lambda m, rows: (["c"], ["h"]) if m is model and rows == {"r": 1} else ([], []),
    )
    monkeypatch.setattr(compiler.sister_lib, "by_match_slug", lambda sr: {"bm": sr})
    monkeypatch.setattr(compiler, "circuits_href", lambda slug: f"{slug}/circuits.html")
    monkeypatch.setattr(compiler, "sister_graphs", lambda m, sr, st: ("sg", m.slug, sr, st))
    monkeypatch.setattr(compiler, "recent_experiments", lambda m: ["recent"] if m is model else [])
    seen_rc: list[tuple] = []

    def fake_render_circuits(r, m, f, h, s):
        seen_rc.append((r, m, f, h, s))
        return {"n1.html": "circ-n1"}

    monkeypatch.setattr(compiler, "render_circuits", fake_render_circuits)
    monkeypatch.setattr(compiler, "full_records", fake_full)
    monkeypatch.setattr(
        compiler, "_experiment_view", lambda e, st, rows, circ: ("ev", e.href, st, rows, circ)
    )
    monkeypatch.setattr(compiler, "pole_scans", lambda n: ("poles", n.href))
    monkeypatch.setattr(
        compiler, "aligned_latents", lambda m, n, al, st: ("al", m.slug, n.href, al, st)
    )
    monkeypatch.setattr(
        compiler.sister_lib,
        "sister_view",
        lambda slug, n, sr, nb, st, tests: ("sv", slug, n.href, sr, nb, st, tests),
    )
    monkeypatch.setattr(
        compiler, "head_sister_view", lambda slug, n, hr, st: ("hv", slug, n.href, hr, st)
    )
    seen_stopped: list[tuple] = []
    monkeypatch.setattr(
        compiler, "stopped_unit", lambda m, s: (seen_stopped.append((m, s)), stopped_u)[1]
    )

    batches: list[list[str]] = []

    def run_in_parallel(r, fn, items):
        assert r is render
        batches.append([unit.href for _, unit in items])
        for a, b in items:
            fn(a, b)

    monkeypatch.setattr(compiler, "render_in_parallel", run_in_parallel)
    monkeypatch.setattr(compiler, "UNITS_PER_FORK", 2)  # new workers after 2 units (#4805)

    studied = {"n1.html", "s0.html", "n9.html"}
    compiler._render_model(
        render,
        model,
        {"r": 1},
        studied,
        alignment={"a": 2},
        sisters=({"sr": 3}, {"t": 4}, {"hr": 5}),
        stops={"n9.html": ["stop-1"]},
    )

    assert rendered[0] == (
        "m.html",
        "models/model.html",
        {
            "model": model,
            "recent": ["recent"],
            "circuits": ["c"],
            "hubs": ["h"],
            "circuits_page": "org--m/circuits.html",
            "sister_graphs": ("sg", "org--m", {"sr": 3}, studied),
            "head_sister_graphs": ("sg", "org--m", {"hr": 5}, studied),
        },
    )
    assert rendered[1] == ("l0.html", "models/layer.html", {"model": model, "layer": layer})
    assert rendered[2] == (
        "e1.html",
        "units/experiment.html",
        {
            "model": model,
            "layer": layer,
            "neuron": u_neuron,
            "v": ("ev", "e1.html", studied, {"r": 1}, "circ-n1"),
            "rank": 1,
        },
    )
    assert rendered[3] == (
        "e2.html",
        "units/experiment.html",
        {
            "model": model,
            "layer": layer,
            "neuron": u_neuron,
            "v": ("ev", "e2.html", studied, {"r": 1}, "circ-n1"),
            "rank": 2,
        },
    )
    assert rendered[4] == (
        "n1.html",
        "units/neuron.html",
        {
            "model": model,
            "layer": layer,
            "neuron": u_neuron,
            "poles": ("poles", "n1.html"),
            "aligned": ("al", "org--m", "n1.html", {"a": 2}, studied),
            "sisters": ("sv", "org--m", "n1.html", {"sr": 3}, {"bm": {"sr": 3}}, studied, {"t": 4}),
            "head_sisters": ("hv", "org--m", "n1.html", {"hr": 5}, studied),
            "stops": [],
        },
    )
    assert rendered[5][0:2] == ("s0.html", "units/superposition.html")
    assert rendered[6][0:2] == ("n9.html", "units/neuron.html")
    assert rendered[6][2]["stops"] == ["stop-1"]
    assert seen_rc == [(render, model, ["c"], ["h"], studied)]
    assert seen_stopped == [(model, stopped)]
    assert full_events == [
        ("enter", [e1, e2]),
        ("exit", [e1, e2]),
        ("enter", []),
        ("exit", []),
        ("enter", []),
        ("exit", []),
    ]
    assert batches == [["n1.html", "s0.html"], ["n9.html"]]

    # Defaults for alignment, sisters, stops
    rendered.clear()
    compiler._render_model(render, model, {}, studied)
    assert rendered[4][2]["aligned"] == ("al", "org--m", "n1.html", {}, studied)
    assert rendered[4][2]["sisters"] == ("sv", "org--m", "n1.html", {}, {"bm": {}}, studied, {})
    assert rendered[4][2]["head_sisters"] == ("hv", "org--m", "n1.html", {}, studied)
    assert rendered[0][2]["head_sister_graphs"] == ("sg", "org--m", {}, studied)
    assert rendered[6][2]["stops"] == []


def test_compile_site_orchestration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    e1 = NS(href="e1.html", loaded=17)
    u1 = UnitNode("org/m", 0, 1, "n1.html", experiments=[e1])
    st1 = NS(href="s1.html")
    l1 = LayerNode("org/m", 0, "l0.html", units=[u1], stopped=[st1])
    m1 = ModelNode("org/m", "org--m", 1, "m.html", layers=[l1])

    log: list[tuple] = []

    monkeypatch.setattr(compiler, "clean_owned", lambda d, p: log.append(("clean", d, p)))
    monkeypatch.setattr(
        compiler,
        "build_tree",
        lambda recs, errata, users, claims, facts: (
            log.append(("tree", recs, errata, users, claims, facts)),
            [m1],
        )[1],
    )
    monkeypatch.setattr(
        compiler,
        "add_stopped",
        lambda models, all_stops: log.append(("stopped", models, all_stops)),
    )
    monkeypatch.setattr(compiler, "add_members", lambda models: log.append(("members", models)))
    monkeypatch.setattr(
        compiler,
        "hand_over",
        lambda recs, exps, paths: log.append(("hand_over", recs, exps, paths)),
    )

    def fake_stats_apart(exps, draws, sources, jobs):
        log.append(("bg", jobs))
        log.append(("true_stats", exps, draws, sources))

        def finish():
            log.append(("stats_done",))
            return {"totals": {"n": 1}}

        return finish

    monkeypatch.setattr(compiler, "stats_apart", fake_stats_apart)
    monkeypatch.setattr(compiler, "scrub_experiments", lambda exps: log.append(("scrub", exps)))
    monkeypatch.setattr(compiler.RowCache, "open", classmethod(lambda cls: "row cache"))

    def fake_export_apart(exps, out, sources, jobs, rows):
        assert jobs == 1
        log.append(("export_reg", exps, out, sources, rows))
        return lambda: out / "reg.parquet"

    monkeypatch.setattr(compiler, "export_apart", fake_export_apart)
    monkeypatch.setattr(
        compiler, "export_draws", lambda draws, out: log.append(("export_draws", draws, out))
    )
    monkeypatch.setattr(
        compiler,
        "export_neuronpedia",
        lambda exps, out, url: log.append(("export_np", exps, out, url)),
    )
    monkeypatch.setattr(
        compiler,
        "with_pages",
        lambda pending, pages: (log.append(("with_pages", pending, pages)), ["marked"])[1],
    )
    monkeypatch.setattr(
        compiler,
        "_site_context",
        lambda title, sources, exps, pending: (
            log.append(("ctx", title, sources, exps, pending)),
            {"base": 1},
        )[1],
    )
    monkeypatch.setattr(
        compiler,
        "model_page_extras",
        lambda cov, expl, circ, cmap: (log.append(("extras", cov, expl, circ, cmap)), {"extra": 2})[
            1
        ],
    )
    monkeypatch.setattr(compiler.pieces, "grid_scale", lambda models: 5 if models == [m1] else -1)
    monkeypatch.setattr(compiler, "_environment", lambda gs: ("env", gs))

    renderers: list = []

    class FakeRenderer:
        def __init__(self, env, out_dir, common, report, jobs):
            renderers.append(self)
            log.append(("renderer", env, out_dir, dict(common), report, jobs))

    monkeypatch.setattr(compiler, "Renderer", FakeRenderer)
    monkeypatch.setattr(compiler, "stops_by_unit", lambda all_stops: {"by_u": all_stops})
    monkeypatch.setattr(
        compiler,
        "stats_for_pages",
        lambda r, st, expl, fixes: (log.append(("stats_pages", r, st, expl, fixes)), st)[1],
    )
    monkeypatch.setattr(compiler, "fix_by_model", lambda fixes: {"by_model": fixes})
    monkeypatch.setattr(compiler, "CapabilityView", lambda scores, fixes: ("view", scores, fixes))
    monkeypatch.setattr(
        compiler,
        "render_benchmarks",
        lambda r, view, pages: log.append(("benchmarks", r, view, pages)),
    )
    monkeypatch.setattr(compiler, "layers_of", lambda facts: {"layers": facts})
    monkeypatch.setattr(compiler, "PatchSet", lambda *parts: ("patch set", *parts))
    monkeypatch.setattr(
        compiler,
        "render_patches",
        lambda r, patches, pages: log.append(("patch_pages", r, patches, pages)),
    )
    monkeypatch.setattr(compiler.sister_lib, "sister_tests", lambda exps: {"st": exps})
    monkeypatch.setattr(
        compiler,
        "_render_model",
        lambda r, m, rows, studied, align, sisters, by_u, kept: log.append(
            ("render_model", r, m, rows, studied, align, sisters, by_u, kept)  # kept: cache off
        ),
    )
    monkeypatch.setattr(
        compiler,
        "render_sister_pages",
        lambda r, models, sr, exps, studied: log.append(
            ("sister_pages", r, models, sr, exps, studied)
        ),
    )
    monkeypatch.setattr(
        compiler,
        "render_models",
        lambda r, models, facts, fn, all_stops: (
            log.append(("render_models", r, models, facts, fn, all_stops)),
            [{"name": "row", "href": "m.html"}, {"name": "no page", "href": None}],
        )[1],
    )
    monkeypatch.setattr(
        compiler,
        "_render_agents",
        lambda r, exps, out, rep: (log.append(("render_agents", r, exps, out, rep)), ["ag"])[1],
    )
    monkeypatch.setattr(
        compiler,
        "count_pageless_neurons",
        lambda totals, models: log.append(("pageless", totals, models)),
    )
    monkeypatch.setattr(
        compiler,
        "_render_index",
        lambda r, models, agents, st, all_stops: log.append(
            ("render_index", r, models, agents, st, all_stops)
        ),
    )
    monkeypatch.setattr(
        compiler,
        "render_reference_pages",
        lambda r, pdir, rep, pdfs, expl, postdir, studied, fixes: log.append(
            ("ref_pages", r, pdir, rep, pdfs, expl, postdir, studied, fixes)
        ),
    )
    monkeypatch.setattr(
        compiler,
        "write_feeds",
        lambda rep, exps, common, rows: log.append(("feeds", rep, exps, dict(common), rows)),
    )
    monkeypatch.setattr(compiler, "save_spans", lambda: log.append(("save_spans",)))
    monkeypatch.setattr(compiler.P_USEFUL, "save", lambda: log.append(("save_p_useful",)))

    out_dir = tmp_path / "nested" / "dist"
    archive = NS(claims={"c": 1}, paths={"p": 2}, facts={"f": 3}, wiring={17: ("packed",)})
    patch_set = ("patch set", ["pa1"], ["fx1"], {"n1.html", "s1.html"}, {"layers": {"mf": 1}})
    report = compiler.compile_site(
        ["rec1", "rec2"],  # type: ignore[arg-type]
        str(out_dir),  # type: ignore[arg-type]
        site_title="Custom",
        wiring_rows={"w": 1},
        draws=["d1"],
        corpus_sources={"cs": 1},
        alignment_rows={"al": 1},
        sister_rows={"sr": 1},
        head_sister_rows={"hr": 1},
        papers_dir=tmp_path / "papers",
        posts_dir=tmp_path / "posts",
        stops=["st1"],  # type: ignore[arg-type]
        model_facts={"mf": 1},  # type: ignore[arg-type]
        jobs=3,
        errata=["err1"],  # type: ignore[arg-type]
        users={"u": "alice"},
        coverage_rows={"cov": 1},
        paper_pdfs=True,
        pending=["p1"],
        explanations=["ex1"],
        fixes=["fx1"],
        patches=["pa1"],
        scores="scores",  # type: ignore[arg-type]
        circuits={"ci": 1},
        concept_map={"cm": 1},
        archive=archive,  # type: ignore[arg-type]
    )
    assert out_dir.is_dir()
    assert e1.circuit_wiring == ("packed",)
    assert report == compiler.BuildReport(
        output_dir=out_dir,
        records_loaded=2,
        experiments_published=1,
        pages=[],
        parquet=out_dir / "reg.parquet",
        phases=report.phases,
    )
    # One phase per step, in build order, none of them writing a page here (#13791).
    assert [(p.name, p.pages) for p in report.phases] == [
        (name, 0)
        for name in (
            "clean",
            "tree",
            "statistics and redaction",
            "site context",
            "stats pages",
            f"model {m1.slug}: its unit pages",
            "sister pages",
            "models page, unstudied models",
            "benchmark pages",
            "patch pages",
            "agents and users",
            "index",
            "reference pages",
            "registry export",
            "feeds",
            "save caches",
        )
    ]
    rend = renderers[-1]
    by_tag = {entry[0]: entry for entry in log}
    assert by_tag["clean"] == ("clean", out_dir, compiler.OWNED_PATHS)
    assert by_tag["tree"] == (
        "tree", ["rec1", "rec2"], ["err1"], {"u": "alice"}, {"c": 1}, {"f": 3}
    )  # fmt: skip
    assert by_tag["stopped"] == ("stopped", [m1], ("d1", "st1"))
    assert by_tag["members"] == ("members", [m1])
    assert by_tag["hand_over"] == ("hand_over", ["rec1", "rec2"], [e1], {"p": 2})
    assert by_tag["true_stats"] == ("true_stats", [e1], ["d1"], {"cs": 1})
    assert by_tag["scrub"] == ("scrub", [e1])
    assert by_tag["export_reg"] == ("export_reg", [e1], out_dir, {"cs": 1}, "row cache")
    assert by_tag["export_draws"] == ("export_draws", ["d1"], out_dir)
    assert by_tag["export_np"] == ("export_np", [e1], out_dir, project_links()["repo_url"])
    assert by_tag["with_pages"] == ("with_pages", ["p1"], {"n1.html", "s1.html"})
    assert by_tag["ctx"] == ("ctx", "Custom", {"cs": 1}, [e1], ["marked"])
    assert by_tag["extras"] == ("extras", {"cov": 1}, ["ex1"], {"ci": 1}, {"cm": 1})
    assert by_tag["renderer"] == (
        "renderer",
        ("env", 5),
        out_dir,
        {
            "base": 1,
            "extra": 2,
            "fixes_by_model": {"by_model": ["fx1"]},
            "capability": ("view", "scores", ["fx1"]),
            "patches": patch_set,
        },
        report,
        3,
    )
    assert by_tag["stats_pages"] == ("stats_pages", rend, {"totals": {"n": 1}}, ["ex1"], ["fx1"])
    assert by_tag["render_model"] == (
        "render_model",
        rend,
        m1,
        {"w": 1},
        {"n1.html", "s1.html"},
        {"al": 1},
        ({"sr": 1}, {"st": [e1]}, {"hr": 1}),
        {"by_u": ("d1", "st1")},
        None,  # the page cache is off in tests (conftest)
    )
    assert by_tag["sister_pages"] == (
        "sister_pages",
        rend,
        [m1],
        {"sr": 1},
        [e1],
        {"n1.html", "s1.html"},
    )
    assert by_tag["render_models"] == (
        "render_models",
        rend,
        [m1],
        {"mf": 1},
        compiler._render_model,
        ("d1", "st1"),
    )
    assert by_tag["benchmarks"] == (
        "benchmarks",
        rend,
        ("view", "scores", ["fx1"]),
        {"row": "m.html", "no page": None},
    )
    assert by_tag["patch_pages"] == (
        "patch_pages",
        rend,
        patch_set,
        {"row": "m.html", "no page": None},
    )
    assert by_tag["render_agents"] == ("render_agents", rend, [e1], out_dir, report)
    assert by_tag["pageless"] == ("pageless", {"n": 1}, [m1])
    assert by_tag["render_index"] == (
        "render_index",
        rend,
        [m1],
        ["ag"],
        {"totals": {"n": 1}},
        ("d1", "st1"),
    )
    assert by_tag["ref_pages"] == (
        "ref_pages",
        rend,
        tmp_path / "papers",
        report,
        True,
        ["ex1"],
        tmp_path / "posts",
        {"n1.html", "s1.html"},
        ["fx1"],
    )
    assert by_tag["feeds"] == (
        "feeds", report, [e1], {"base": 1, "extra": 2, "fixes_by_model": {"by_model": ["fx1"]},
         "capability": ("view", "scores", ["fx1"]), "patches": patch_set},
        [{"name": "row", "href": "m.html"}, {"name": "no page", "href": None}])  # fmt: skip
    assert ("save_spans",) in log
    assert ("save_p_useful",) in log
    # Check ordering: scrub runs AFTER true_stats starts, BEFORE the registry export
    tags = [entry[0] for entry in log]
    assert tags.index("true_stats") < tags.index("scrub") < tags.index("export_reg")
    assert tags.index("stats_done") < tags.index("export_reg") < tags.index("export_draws")
    assert [entry[1] for entry in log if entry[0] == "bg"] == [3]

    # Exercise all default kwargs AND existing output_dir (exist_ok=True)
    log.clear()
    defaults_dir = tmp_path / "defaults"
    defaults_dir.mkdir()
    compiler.compile_site([], defaults_dir)
    by_tag_def = {entry[0]: entry for entry in log}
    assert by_tag_def["tree"] == ("tree", [], (), None, None, None)
    assert by_tag_def["hand_over"] == ("hand_over", [], [e1], None)
    assert by_tag_def["with_pages"] == ("with_pages", (), {"n1.html", "s1.html"})
    assert by_tag_def["ctx"] == ("ctx", "Open Interpretability", None, [e1], ["marked"])
    assert by_tag_def["extras"] == ("extras", {}, (), {}, None)
    assert by_tag_def["render_model"][3] == {}
    assert by_tag_def["render_model"][5] == {}
    assert by_tag_def["render_model"][6] == ({}, {"st": [e1]}, {})
    assert by_tag_def["sister_pages"][3] == {}
    assert by_tag_def["render_models"][3] == {}
    assert by_tag_def["ref_pages"][2] is None
    assert by_tag_def["ref_pages"][4] is False
    assert by_tag_def["ref_pages"][6] is None
    assert by_tag_def["ref_pages"][8] == ()
    assert [entry[1] for entry in log if entry[0] == "bg"] == [1]
    assert by_tag_def["renderer"][5] == 1
