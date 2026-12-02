"""Ontology DAG, evidence codes, GRADE, Bradford Hill and probe coding tests (#3573)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from click.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


codebook = _script("codebook")
ce = _script("codebook_evidence")
cp = _script("codebook_probes")


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _make_record(
    *,
    status: str = "VERIFIED",
    model: str = "openai-community/gpt2",
    proposer: str = "claude-opus-4-6",
    reviewer: str = "deepseek/deepseek-chat",
    corpus: str = "weekly:2026-W49",
    hn_pass: int = 18,
    hn_n: int = 20,
    ho_pass: int = 9,
    ho_n: int = 10,
    causal_p: float = 0.92,
    sister_of: str | None = None,
) -> dict:
    probes = [
        {"kind": "hard_negative", "prompt": f"hn-{i}", "passed": i < hn_pass, "measured": True}
        for i in range(hn_n)
    ] + [
        {"kind": "positive_holdout", "prompt": f"ho-{i}", "passed": i < ho_pass, "measured": True}
        for i in range(ho_n)
    ]
    return {
        "submission": {
            "identifier": {"model_name": model, "layer": 2},
            "model_num_layers": 12,
            "natural_language_explanation": "Fires on commas inside Python lists.",
            "submitting_agent_model": proposer,
            "provenance": {"corpus": corpus},
            "vocabulary_lens": {"overlap": 0.5},
            "wordnet_specificity": {"ok": True},
            "sister_of": sister_of,
        },
        "verdict": {
            "status": status,
            "reviewer_agent_model": reviewer,
            "adversarial_test_results": probes,
            "causal_metrics": {
                "sufficiency_score": causal_p,
                "necessity_score": causal_p,
                "pairs_scored": 4,
            },
            "metrics": {
                "specificity": hn_pass / hn_n if hn_n else 0.0,
                "sensitivity": ho_pass / ho_n if ho_n else 0.0,
                "independent_review": proposer != reviewer,
                "lookahead_consistent": True,
                "effective_hard_negatives": hn_n,
                "effective_holdouts": ho_n,
                "gates": {"specificity": True, "beats_confound_baseline": True},
            },
            "policy": {"min_hard_negatives": 6, "min_holdouts": 3},
        },
    }


def test_ontology_is_valid_dag_with_multi_parent_cross_edges():
    book = codebook.load()
    edges = ce.ontology_parents(book)
    assert ce.is_dag(edges)
    assert not ce.is_dag({"a": ["b"], "b": ["a"]})
    assert not ce.is_dag({"a": ["missing"]})
    assert {"format", "register", "surface", "meaning", "explanation"} <= ce.ancestors(
        "format.markup", edges
    )
    f2s = ce.fine_to_super(book)
    assert f2s["subword.onset"] == "surface"
    assert f2s["syntax.wordclass"] == "structure"
    assert f2s["topic.domain"] == "meaning"
    assert f2s["prediction.next"] == "dynamics"
    assert f2s["other"] == "other"


def test_evidence_toml_and_cli_check_and_levels(tmp_path):
    rules = ce.load_evidence()
    assert [e["name"] for e in rules["evidence_code"]] == [
        "direct",
        "curated",
        "similarity",
        "predicted",
    ]
    assert len(rules["bradford_hill"]) == 9
    runner = CliRunner()
    assert runner.invoke(ce.cli, ["check"]).exit_code == 0
    a = _write(
        tmp_path / "a.jsonl",
        [
            {"id": "r1", "coarse": "token", "fine": "token.word"},
            {"id": "r2", "coarse": "syntax", "fine": "syntax.wordclass"},
        ],
    )
    b = _write(
        tmp_path / "b.jsonl",
        [
            {"id": "r1", "coarse": "format", "fine": "format.number"},
            {"id": "r2", "coarse": "syntax", "fine": "syntax.wordclass"},
        ],
    )
    out = runner.invoke(ce.cli, ["levels", str(a), str(b)])
    assert out.exit_code == 0, out.output
    data = json.loads(out.output)
    # token.word and format.number share the super-category "surface".
    assert data["super"]["agree"] == 1.0 and data["coarse"]["agree"] == 0.5
    assert runner.invoke(ce.cli, ["levels", str(a)]).exit_code == 2


def test_grade_downgrades_upgrades_and_bradford_hill_checklist(tmp_path):
    rules = ce.load_evidence()
    exp = tmp_path / "experiments"
    r1_path = exp / "openai-community--gpt2/L2/N1-positive/20261201T000000Z.json"
    r2_path = exp / "Qwen--Qwen2.5-0.5B/L2/N2-positive/20261201T010000Z.json"
    r3_path = exp / "openai-community--gpt2/L2/N1-positive/20261201T020000Z.json"
    for p in (r1_path, r2_path, r3_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    # High-precision verified claim with cross-family sister transfer.
    r1 = _make_record(hn_pass=20, hn_n=20, ho_pass=15, ho_n=15, causal_p=0.95)
    r2 = _make_record(
        model="Qwen/Qwen2.5-0.5B",
        hn_pass=20,
        hn_n=20,
        ho_pass=15,
        ho_n=15,
        sister_of="openai-community--gpt2/L2/N1-positive/20261201T000000Z",
    )
    # Self-reviewed minimal-probe claim on built-in corpus that disagrees on same unit.
    r3 = _make_record(
        status="REJECTED",
        proposer="claude-opus-4-6",
        reviewer="claude-opus-4-6",
        corpus=ce.BUILTIN_CORPUS,
        hn_pass=5,
        hn_n=6,
        ho_pass=2,
        ho_n=3,
    )
    r1_path.write_text(json.dumps(r1))
    r2_path.write_text(json.dumps(r2))
    r3_path.write_text(json.dumps(r3))
    idx = ce.load_registry_index(tmp_path)
    rid1 = "openai-community--gpt2/L2/N1-positive/20261201T000000Z.json"
    rated1 = ce.rate_record(rid1, r1, idx, rules, mcdc_coverage=0.5, has_dose_response=True)
    assert rated1["evidence_code"] == "direct"
    assert {d["domain"] for d in rated1["downgrades"]} == {"inconsistency", "indirectness"}
    assert {u["domain"] for u in rated1["upgrades"]} == {
        "large_effect",
        "dose_response",
        "cross_family_sister",
    }
    assert rated1["grade"] == "high"
    assert rated1["bradford_hill"]["analogy"]["status"] == "present"
    assert rated1["bradford_hill"]["biological_gradient"]["status"] == "present"
    # Rate CLI runs end-to-end and writes JSONL output.
    out_file = tmp_path / "ratings.jsonl"
    res = CliRunner().invoke(ce.cli, ["rate", "--wiki", str(tmp_path), "--out", str(out_file)])
    assert res.exit_code == 0, res.output
    summary = json.loads(res.output)
    assert summary["total_records"] == 3 and summary["verified"] == 2
    assert len(codebook.read_jsonl(out_file)) == 3


def test_probe_codebook_sample_check_and_per_condition_alpha(tmp_path):
    book = cp.load_probe_book()
    exp = tmp_path / "experiments"
    p = exp / "openai-community--gpt2/L2/N1-positive/20261201T000000Z.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_make_record(hn_n=6, ho_n=4)))
    runner = CliRunner()
    out_dir = tmp_path / "round"
    res = runner.invoke(
        cp.cli, ["sample", "--wiki", str(tmp_path), "--out", str(out_dir), "--records", "1"]
    )
    assert res.exit_code == 0, res.output
    sample = codebook.read_jsonl(out_dir / "sample.jsonl")
    assert len(sample) == 1 and len(sample[0]["probes"]) == 10
    assert "verdict" not in sample[0] and "passed" not in sample[0]["probes"][0]
    rid = sample[0]["id"]
    parsed = _write(
        out_dir / "parsed.jsonl",
        [
            {
                "id": rid,
                "conditions": [
                    {"cid": "c1", "text": "Contains a comma", "kind": "trigger"},
                    {"cid": "c2", "text": "Inside Python list", "kind": "scope"},
                ],
            }
        ],
    )
    coder_a = _write(
        out_dir / "a.jsonl",
        [
            {
                "id": rid,
                "probe_id": pr["probe_id"],
                "labels": {"c1": "true" if i % 2 else "false", "c2": "false"},
            }
            for i, pr in enumerate(sample[0]["probes"])
        ],
    )
    coder_b = _write(
        out_dir / "b.jsonl",
        [
            {
                "id": rid,
                "probe_id": pr["probe_id"],
                "labels": {
                    "c1": "true" if i % 2 else "false",
                    "c2": "true" if i == 0 else "false",
                },
            }
            for i, pr in enumerate(sample[0]["probes"])
        ],
    )
    assert (
        runner.invoke(
            cp.cli, ["check", str(out_dir / "sample.jsonl"), str(parsed), str(coder_a)]
        ).exit_code
        == 0
    )
    alpha_out = out_dir / "alpha.json"
    a_res = runner.invoke(
        cp.cli, ["alpha", str(parsed), str(coder_a), str(coder_b), "--out", str(alpha_out)]
    )
    assert a_res.exit_code == 0, a_res.output
    found = json.loads(alpha_out.read_text())
    assert found["codebook"] == book["version"]
    assert found["by_kind"]["trigger"]["alpha"] == 1.0
    assert found["summary"]["conditions"] == 2
    assert len(cp.check_parsed(book, sample, [{"id": rid, "conditions": []}])) == 1
    assert len(cp.check_labels(book, codebook.read_jsonl(parsed), sample, [])) == 10
