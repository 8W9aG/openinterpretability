"""Tests for scripts/rome_all_poles.py and scripts/rome_all_stats.py (#16004)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import figures_rome_all as fra  # noqa: E402
import rome_all_poles as rap  # noqa: E402
import rome_all_stats as ras  # noqa: E402


def _make_run(
    editor: str, keeps_by_n: dict[int, tuple[int, int]], orig_n: int = 2, total_n: int = 4
) -> list[dict]:
    """Synthetic run rows with ``total_n`` poles above layer 2 and 1 below."""
    slugs = [f"m/L3/N{i}-positive" for i in range(total_n)] + ["m/L1/N0-positive"]
    rows = [{"table": "base", "slug": s, "layer": 3 if "L3" in s else 1,
             "base_passes": True} for s in slugs]  # fmt: skip
    for kind_idx, kind in enumerate((editor, "random")):
        for n, pair in keeps_by_n.items():
            k = pair[kind_idx]
            rows.append(
                {
                    "table": "checkpoint",
                    "condition": kind,
                    "edits": n,
                    "edit_layer": 2,
                    "order_seed": 5362,
                    "registry_rev": "abc123",
                    "keeps_above": k,
                    "poles_above": total_n,
                    "distance": float(n) * 0.5,
                    "loss": 3.5 + 0.1 * n,
                    "retention": 0.5,
                }
            )
            for i, s in enumerate(slugs):
                layer = 3 if "L3" in s else 1
                rows.append(
                    {
                        "table": "pole",
                        "condition": kind,
                        "edits": n,
                        "slug": s,
                        "layer": layer,
                        "base_passes": True,
                        "keeps": True if layer <= 2 else (i < k),
                    }
                )
    return rows


def test_arm_fields_cover_rome_alphaedit_and_memit_held():
    rome = rap.arm_fields(rap.ARMS[0], 5362, "deadbeef")
    assert rome == {
        "editor": "rome",
        "order_seed": 5362,
        "null_seed": 5362,
        "registry_rev": "deadbeef",
    }
    held = rap.arm_fields(rap.ARMS[4], 5362, "deadbeef")
    assert held["editor"] == "memit"
    assert held["layers"] == [0, 1, 2]
    assert held["cap"] == "hidden"
    assert held["hold_scale"] == 1.0
    assert held["registry_rev"] == "deadbeef"


def test_git_revision_handles_non_repo(tmp_path):
    assert rap.git_revision(tmp_path) == "unknown"


def test_load_covs_caches_second_moments(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(rap, "sample_windows",
                        lambda tok, n: calls.append(n) or [torch.ones(1, 2)] * 4)  # fmt: skip
    eye = torch.eye(4)
    monkeypatch.setattr(rap, "second_moment", lambda m, w, lay: eye * (lay + 1))
    covs, chols, ctx = rap.load_covs(None, None, (0, 2), tmp_path / "c")
    covs2, chols2, ctx2 = rap.load_covs(None, None, (0, 2), tmp_path / "c")
    assert len(calls) == 1 and len(ctx) == 3 and len(ctx2) == 3
    assert torch.equal(covs[2], covs2[2]) and torch.equal(chols[0], chols2[0])


def test_load_verified_model_uses_cache_file(monkeypatch, tmp_path):
    rec_path = tmp_path / "rec.json"
    rec_path.write_text("{}", encoding="utf-8")
    rec = SimpleNamespace(tag="ok")
    standing = SimpleNamespace(verified=True, lead=SimpleNamespace(record=rec))
    unit = SimpleNamespace(is_neuron=True, standings={"positive": standing})
    layer = SimpleNamespace(units=[unit])
    node = SimpleNamespace(name="EleutherAI/pythia-70m", layers=[layer])
    monkeypatch.setattr(rap, "load_archive_paths", lambda w, model: [(rec_path, rec)])
    monkeypatch.setattr(rap, "build_tree", lambda recs, err: [node])
    monkeypatch.setattr(rap, "load_errata", lambda w: [])
    got = rap.load_verified_model(tmp_path, "EleutherAI/pythia-70m", tmp_path / "cache")
    assert got == [rec]
    cached_paths = json.loads((tmp_path / "cache" / "verified-paths.json").read_text())
    assert cached_paths == [str(rec_path.resolve())]


def test_population_summary_and_arm_tables():
    rows = _make_run("rome", {0: (8, 8), 1: (7, 6), 5: (5, 4)}, total_n=8)
    rows.append({"table": "base", "slug": "m/L4/N99-positive", "layer": 4, "base_passes": False})
    orig = {f"m/L3/N{i}-positive" for i in range(4)} | {"m/L1/N0-positive"}
    pop = ras.population_summary(rows, orig)
    assert pop["registry_rev"] == "abc123"
    assert pop["total_verified"] == 10
    assert pop["total_base_fails"] == 1
    assert pop["above_verified"] == 9
    assert pop["above_base_passes"] == 8
    assert pop["overlap_total"] == 5
    assert pop["overlap_above_base_passes"] == 4

    tables = ras.arm_tables("rome_moving", rows, orig, draws=50)
    curves = [r for r in tables if r["table"] == "curve"]
    hazards = [r for r in tables if r["table"] == "hazard"]
    assert {r["scope"] for r in curves} == {"all", "orig180"}
    assert len(hazards) == 4
    at5_all = next(r for r in curves if r["scope"] == "all" and r["kind"] == "edits"
                   and r["edits"] == 5)  # fmt: skip
    at5_orig = next(r for r in curves if r["scope"] == "orig180" and r["kind"] == "edits"
                    and r["edits"] == 5)  # fmt: skip
    assert (at5_all["keeps"], at5_all["poles"]) == (5, 8)
    assert (at5_orig["keeps"], at5_orig["poles"]) == (4, 4)


def test_compare_arms_pairs_shared_poles():
    a = _make_run("alphaedit", {0: (4, 4), 5: (4, 1)})
    b = _make_run("rome", {0: (4, 4), 5: (1, 1)})
    comp = ras.compare_arms(
        {"alphaedit": a, "rome_moving": b}, pairs=(("alphaedit", "rome_moving"),)
    )
    assert len(comp) == 1
    assert comp[0]["first_keeps"] == 4 and comp[0]["second_keeps"] == 1
    assert comp[0]["first_only"] == 3 and comp[0]["second_only"] == 0
    assert comp[0]["p"] == pytest.approx(0.25)


def test_arm_label_and_original_slugs(tmp_path):
    assert ras.arm_label(Path("all-rome-L2-s5362.jsonl")) == "rome_moving"
    assert ras.arm_label(Path("other.jsonl")) == "other"
    f = tmp_path / "orig.jsonl"
    f.write_text(json.dumps({"table": "base", "slug": "a"}) + "\n", encoding="utf-8")
    assert ras.original_slugs(f) == {"a"}


def test_all_poles_figure_renders_both_checkpoints():
    by_arm = {
        "memit_held": _make_run("memit", {0: (8, 8), 50: (7, 6), 100: (6, 5)}, total_n=8),
        "memit_moving": _make_run("memit", {0: (8, 8), 50: (6, 5), 100: (3, 2)}, total_n=8),
        "rome_held": _make_run("memit", {0: (8, 8), 50: (5, 4), 100: (4, 3)}, total_n=8),
        "rome_moving": _make_run("rome", {0: (8, 8), 50: (2, 1), 100: (1, 1)}, total_n=8),
        "alphaedit": _make_run("alphaedit", {0: (8, 8), 50: (1, 1), 100: (1, 1)}, total_n=8),
    }
    orig = {f"m/L3/N{i}-positive" for i in range(4)} | {"m/L1/N0-positive"}
    svg = fra.all_poles(by_arm, orig).render()
    assert "after 50 edits" in svg and "after 100 edits" in svg
    assert "MEMIT, held cap" in svg and "AlphaEdit" in svg
