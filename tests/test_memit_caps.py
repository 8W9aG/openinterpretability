"""The four combinations of editor and cap in papers/rome-sequence (#15703)."""

import json
import sys
from pathlib import Path

from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import memit_caps  # noqa: E402
from rome_sequence_stats import SPARSE  # noqa: E402

POLES = 20


def _run(condition, lost, order=5363, **extra):
    """A run at layer 2 whose editor loses ``lost(n)`` of 20 poles, and whose null loses all."""
    rows = [{"table": "fact", "index": i, "edit_norm": float(i)} for i in range(100)]
    for kind, gone in ((condition, lost), ("random", lambda n: POLES)):
        for n in SPARSE:
            keeps = [i >= gone(n) for i in range(POLES)]
            rows.append({"table": "checkpoint", "condition": kind, "edits": n, "edit_layer": 2,
                         "order_seed": order, "keeps_above": sum(keeps), "loss": 3.0,
                         "retention": 0.5, **extra})  # fmt: skip
            rows += [{"table": "pole", "condition": kind, "edits": n, "layer": 3,
                      "slug": f"p{i}", "base_passes": True, "keeps": k}
                     for i, k in enumerate(keeps)]  # fmt: skip
    return rows


def test_a_run_of_one_layer_is_rome_and_an_old_run_has_romes_cap():
    single = _run("memit", lambda n: 0, layers=[2], cap="hidden")
    assert memit_caps.cell_of(single) == ("rome", "hidden", 2, 5363)
    assert memit_caps.cell_of(_run("rome", lambda n: 0)) == ("rome", "output", 2, 5363)
    several = _run("memit", lambda n: 0, layers=[0, 1, 2], cap="output")
    assert memit_caps.cell_of(several) == ("memit", "output", 2, 5363)
    assert memit_caps.cell_of(_run("alphaedit", lambda n: 0)) is None
    assert memit_caps.cell_of([{"arm": "alone"}]) is None


def test_the_command_prints_cells_and_counts_the_orders_with_a_gap(tmp_path):
    files = []
    for order, gap in ((5363, 12), (5364, 1)):
        for name, rows in (
            ("memit", _run("memit", lambda n: 0, order, layers=[0, 1, 2], cap="hidden")),
            ("rome", _run("memit", lambda n, g=gap: g if n >= 50 else 0, order, layers=[2],
                          cap="hidden")),
        ):  # fmt: skip
            files.append(tmp_path / f"{name}-{order}.jsonl")
            files[-1].write_text("".join(json.dumps(r) + "\n" for r in rows))
    files.append(tmp_path / "growth.jsonl")
    files[-1].write_text(json.dumps({"arm": "alone"}) + "\n")
    result = CliRunner().invoke(memit_caps.main, [str(f) for f in files])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in result.output.splitlines()]
    cells = {(r["editor"], r["edits"]): r for r in rows if r["table"] == "cell"}
    assert cells["rome", 50]["keeps_above"] == 13.5  # the mean of 8 and 19
    assert cells["memit", 100]["keeps_above"] == 20
    assert cells["memit", 3]["edit_norm"] == 1.0 and cells["memit", 0]["edit_norm"] is None
    pairs = {r["edits"]: r for r in rows if r["table"] == "pair"}
    assert (pairs[50]["more"], pairs[50]["fewer"], pairs[50]["orders"]) == (1, 0, 2)
    assert (pairs[30]["more"], pairs[30]["fewer"]) == (0, 0)
    assert pairs[50]["first"] == "memit hidden" and pairs[50]["second"] == "rome hidden"
