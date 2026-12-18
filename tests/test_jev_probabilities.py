"""The sample behind docs/analyses/jev-probabilities.md (#14262), with Jev stubbed."""

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import jev_probabilities  # noqa: E402

from tests.test_score_chance import window, write_record  # noqa: E402


def test_main_asks_again_and_reports_the_auroc(tmp_path, monkeypatch, capsys):
    from openinterpretability.agents import jev

    wiki = tmp_path / "wiki"
    # Two active and two inactive windows; one more window has no stored answer.
    det = [window(True, True), window(True, True), window(True, False), window(True, False)]
    fuz = [window(True, True), window(False, False), window(None, True)]
    write_record(wiki, "a", det + [window(None, False)], fuz)
    record = "wiki/experiments/m/a.json"
    rows = [
        {"judge": jev_probabilities.JUDGE, "kind": "detection", "answer": "yes", "record": record},
        {"judge": jev_probabilities.JUDGE, "kind": "fuzzing", "answer": "both", "record": record},
        {"judge": "external/x", "kind": "detection", "answer": "yes", "record": record},
    ]
    rows_in = tmp_path / "chance.jsonl.gz"
    rows_in.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
    asked = []

    def fake(model, explanation, windows, *, kind, noun="neuron"):
        asked.append((model, explanation, kind, [w.highlighted for w in windows]))
        # Detection: every window is above the cut, but the active ones come first.
        return [0.9, 0.8, 0.7, 0.4] if kind == "detection" else [0.1, 0.5]

    monkeypatch.setattr(jev, "window_probabilities", fake)
    out, out_rows = tmp_path / "out.json", tmp_path / "rows.jsonl.gz"
    argv = ["x", "--rows", str(rows_in), "--root", str(tmp_path), "--per-group", "1",
            "--out", str(out), "--out-rows", str(out_rows)]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    jev_probabilities.main()
    # Only the stored answers are asked again; the other judge's score is not drawn.
    # The calls run in threads, so their order is not fixed.
    assert sorted((a[0], a[2], len(a[3])) for a in asked) == [
        (jev_probabilities.JUDGE, "detection", 4),
        (jev_probabilities.JUDGE, "fuzzing", 2),
    ]
    got = [json.loads(line) for line in gzip.decompress(out_rows.read_bytes()).splitlines()]
    d, f = got
    assert (d["group"], d["yes_share"], d["balanced_accuracy"], d["auroc"]) == (
        "yes",
        1.0,
        0.5,
        1.0,
    )
    # Fuzzing at the 0.20 cut: the active window is "no" and the inactive one is "yes".
    assert (f["group"], f["yes_share"], f["balanced_accuracy"], f["auroc"]) == (
        "both",
        0.5,
        0.0,
        0.0,
    )
    assert d["labels"] == [True, True, False, False] and d["probabilities"] == [0.9, 0.8, 0.7, 0.4]
    tables = json.loads(out.read_text())
    assert tables["detection"]["yes"]["at_half_auroc_above_half"] == 1
    assert tables["fuzzing"]["both"]["auroc_above_half"] == 0.0
    assert '"detection"' in capsys.readouterr().out
