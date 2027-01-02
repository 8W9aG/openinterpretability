"""Figures of papers/post-plateau-drift (#16473)."""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import figures_development_drift as f  # noqa: E402

PAPER = Path(__file__).parents[1] / "papers" / "post-plateau-drift"


def _rows() -> list[dict]:
    return [json.loads(line) for line in (PAPER / "results.jsonl").read_text().splitlines()]


def test_tail_is_animated_over_the_measured_checkpoints():
    rows = _rows()
    steps = [r["step"] for r in rows if r.get("table") == "step" and r["run"] == "pythia-main"
             and r["step"] >= 4000]  # fmt: skip
    moves = sum(1 for r in rows if r.get("table") == "step" and r["run"] == "pythia-main"
                and r["movement_median"] is not None and r["prev_step"] >= 4000)  # fmt: skip
    svg = f.tail(rows).render()
    assert "step 16,000" in svg and "tail loss" in svg
    for name, count in (("losmean", len(steps)), ("losstail", len(steps)), ("movement", moves)):
        body = re.search(rf"@keyframes {name}\{{(.*?)\}}\.{name}", svg).group(1)
        assert body.count("transform") == count + 1
    assert f"animation:losmean {f.CYCLE} step-end infinite" in svg
    assert svg.count('class="small stepnow') == len(steps)


def test_schedule_labels_the_correlations_from_the_results():
    rows = _rows()
    svg = f.schedule(rows).render()
    assert "integrated learning rate" in svg
    assert "Spearman rho = 0.88" in svg
    assert "Spearman rho = -0.91" in svg or "Spearman rho = −0.91" in svg
    assert "Spearman rho = -1.00" in svg or "Spearman rho = −1.00" in svg


def test_decomposition_draws_each_late_pole_in_both_panels():
    rows = _rows()
    svg = f.decomposition(rows).render()
    assert "83 positive late-grid poles" in svg
    assert svg.count("<circle") == 2 * 83
    assert "pythia-late-post16-per-pole" not in svg


def test_seeds_counts_and_dots():
    rows = _rows()
    svg = f.seeds(rows).render()
    poles = sum(1 for r in rows if r.get("table") == "seed_pole")
    summaries = sum(1 for r in rows if r.get("table") == "seed_summary") * 2
    assert f"{poles} poles that passed review" in svg
    assert svg.count("<circle") >= poles + summaries
    assert "same-index" in svg


def test_build_returns_all_four_figures():
    rows = _rows()
    assert set(f.build(rows)) == {"tail.svg", "lr.svg", "decomposition.svg", "seeds.svg"}
