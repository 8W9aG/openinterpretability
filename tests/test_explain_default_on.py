"""The joint plan leaves out default-on poles, which the scan stops on (#13006)."""

from types import SimpleNamespace as N

import pytest
import torch
from click.testing import CliRunner

from openinterpretability import explain as ex
from openinterpretability.explain import explain_default_on as edo
from tests.test_explain import TEXTS
from tests.test_explain_family import _args


def _pole(target, unit, share=0.1, entity="pole"):
    """A candidate experiment on ``unit``."""
    return N(target=target, units=[unit], entity=entity, share=share)


def test_the_active_share_uses_the_line_under_the_largest_value(monkeypatch):
    assert edo.active_share([]) == 0.0  # no tokens: never active, so not default-on
    assert edo.active_share([0.0, 0.0]) == 0.0  # dead: the scan stops on it as dead
    assert edo.active_share([10.0, 3.0, 2.0, 0.0]) == pytest.approx(0.5)  # line 2.5 at 0.25
    monkeypatch.setattr("openinterpretability.core.schemas.ReviewPolicy",
                        lambda: N(activation_threshold=0.5))  # fmt: skip
    assert edo.active_share([10.0, 3.0, 2.0, 0.0]) == pytest.approx(0.25)  # line 5.0


def test_column_shares_match_the_active_share_of_each_column():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(0)
    raw = torch.randn(4000, 64, generator=gen) * torch.rand(64, generator=gen) * 3
    strength = torch.cat([raw.clamp(min=0), (raw + 2).clamp(min=0), torch.zeros(4000, 1)], dim=1)
    got = edo.column_shares(strength)
    want = [edo.active_share(strength[:, k].tolist()) for k in range(strength.shape[1])]
    assert got == pytest.approx(want, abs=1 / 4000)
    assert edo.column_shares(torch.zeros(0, 3)) == [0.0, 0.0, 0.0]


def test_column_shares_of_a_column_with_one_value_match_the_active_share():
    torch = pytest.importorskip("torch")
    values = [2.0] * 8
    assert edo.column_shares(torch.tensor([values]).T) == [edo.active_share(values)] == [1.0]


def test_column_shares_count_a_value_on_the_first_counted_edge():
    torch = pytest.importorskip("torch")
    values = [float(v) for v in range(31)]  # each value sits on a bin edge
    got = edo.column_shares(torch.tensor([values]).T)
    assert got == pytest.approx([edo.active_share(values)])


def test_pole_shares_are_zero_when_the_sample_has_no_full_window(toy_runner):
    units = [(0, 0, "positive"), (0, 1, "negative")]
    assert edo.pole_shares(toy_runner, TEXTS, units, 5) == {u: 0.0 for u in units}


def test_pole_shares_read_each_pole_on_the_unit_means_windows(toy_runner, monkeypatch):
    monkeypatch.setattr(ex, "WINDOW", 4)
    monkeypatch.setattr(edo, "BATCH", 2)  # several passes
    units = [(0, 1, "positive"), (0, 1, "negative"), (1, 3, "negative")]
    seen = []
    real = toy_runner.layer_activations

    def capture(inputs, layers):
        seen.append((tuple(inputs.shape), list(layers)))
        return real(inputs, layers)

    monkeypatch.setattr(toy_runner, "layer_activations", capture)
    shares = edo.pole_shares(toy_runner, TEXTS, units, 30)
    assert seen == [((2, 4), [0, 1])] * 3 + [((1, 4), [0, 1])]  # 7 windows of 4 in 30 tokens
    ids = [i for t in TEXTS for i in toy_runner.tokenizer.encode(t)][:28]
    acts = real(torch.tensor([ids[i : i + 4] for i in range(0, 28, 4)]), [0, 1])
    for layer, neuron, pole in units:
        raw = acts[layer][:, 1:, neuron].flatten()  # each window's first token left out
        strength = raw.clamp(min=0) if pole == "positive" else -raw.clamp(max=0)
        expect = edo.active_share(strength.tolist())
        assert shares[(layer, neuron, pole)] == pytest.approx(expect)
    assert set(shares) == set(units)


def test_default_on_poles_judge_a_record_by_it_and_measure_the_rest(monkeypatch):
    on, off = N(record=N(submission="on")), N(record=N(submission="off"))
    monkeypatch.setattr("openinterpretability.planning.planner_helpers._default_on",
                        lambda record: record.submission != "off")  # fmt: skip
    monkeypatch.setattr("openinterpretability.core.schemas.scan_active_share",
                        lambda submission, policy: 0.7 if submission == "on" else None)  # fmt: skip
    units = {"rec": (0, 1, "negative"), "ok": (0, 2, "positive"), "hi": (1, 3, "negative"),
             "lo": (1, 4, "positive"), "edge": (1, 5, "positive")}  # fmt: skip
    states = {ex._slug("m", units["rec"]): on, ex._slug("m", units["ok"]): off}
    first = [_pole("R", units["rec"]), _pole("OK", units["ok"]), _pole("HI", units["hi"])]
    second = [_pole("HI", units["hi"]), _pole("LO", units["lo"]), _pole("E", units["edge"]),
              _pole("H", (1, 2, "head"), entity="head")]  # fmt: skip
    plans = [N(experiments=first), N(experiments=second)]
    asked = []
    shares = {units["hi"]: 0.8, units["lo"]: 0.49, units["edge"]: 0.5}
    found = edo.default_on_poles(plans, states, "m", lambda us: asked.append(us) or shares)
    assert asked == [[units["hi"], units["lo"], units["edge"]]]  # each once; no head, no record
    assert found == {"R": 0.7, "HI": 0.8, "E": 0.5}  # at the limit counts, as in the scan


def test_default_on_poles_measure_nothing_when_every_pole_has_a_record(monkeypatch):
    monkeypatch.setattr("openinterpretability.planning.planner_helpers._default_on", lambda r: True)
    monkeypatch.setattr("openinterpretability.core.schemas.scan_active_share", lambda s, p: None)
    unit = (0, 1, "negative")
    states = {ex._slug("m", unit): N(record=N(submission="s"))}

    def measure(units):
        raise AssertionError("nothing to measure")

    found = edo.default_on_poles([N(experiments=[_pole("R", unit)])], states, "m", measure)
    assert found == {"R": None}


def _founds():
    on, keep = _pole("L0/N1-", (0, 1, "negative"), 0.3), _pole("L0/N2+", (0, 2, "positive"), 0.2)
    planned = [N(experiments=[on, keep], blocked_units=[], planned_share=0.5, blocked=0.1),
               N(experiments=[keep], blocked_units=[], planned_share=0.2, blocked=0.0)]  # fmt: skip
    return [N(planned=p) for p in planned]


def test_leave_out_drops_the_default_on_poles_and_says_which(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(edo, "pole_shares",
                        lambda runner, texts, units, tokens: {
                            u: (0.8 if u[2] == "negative" else 0.1) for u in units})  # fmt: skip
    founds = _founds()
    left = edo.leave_out_default_on(founds, "runner", ["t"], 10, {}, "m")
    assert left == {"L0/N1-": 0.8}
    first, second = (f.planned for f in founds)
    assert [e.target for e in first.experiments] == ["L0/N2+"]
    assert first.planned_share == pytest.approx(0.2) and first.blocked == pytest.approx(0.4)
    assert first.blocked_units == [{"target": "L0/N1-", "share": 0.3,
                                    "reason": "default-on: the scan would stop on it"}]  # fmt: skip
    assert [e.target for e in second.experiments] == ["L0/N2+"] and not second.blocked_units
    out = capsys.readouterr().out
    assert out == "Left out 1 default-on poles from the joint plan: L0/N1- (80%).\n"


def test_leave_out_says_nothing_when_no_pole_is_default_on(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(edo, "pole_shares", lambda *a: {u: 0.1 for u in a[2]})
    founds = _founds()
    assert edo.leave_out_default_on(founds, "r", ["t"], 10, {}, "m") == {}
    assert len(founds[0].planned.experiments) == 2 and capsys.readouterr().out == ""


def test_leave_out_names_a_record_without_a_histogram(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(edo, "default_on_poles", lambda *a: {"L0/N1-": None, "L0/N2+": 0.6})
    edo.leave_out_default_on(_founds(), "r", ["t"], 10, {}, "m")
    assert capsys.readouterr().out == (
        "Left out 2 default-on poles from the joint plan: L0/N1- (its record), L0/N2+ (60%).\n"
    )


def test_leave_out_names_only_the_first_poles_when_there_are_many(monkeypatch, capsys):
    many = {f"L0/N{i}-": 0.6 for i in range(edo.SHOWN + 2)}
    monkeypatch.setattr(edo, "default_on_poles", lambda *a: many)
    edo.leave_out_default_on(_founds(), "r", ["t"], 10, {}, "m")
    out = capsys.readouterr().out
    assert out.startswith(f"Left out {edo.SHOWN + 2} default-on poles from the joint plan: L0/N0- ")
    assert f"L0/N{edo.SHOWN - 1}- (60%), and 2 more.\n" in out and f"L0/N{edo.SHOWN}-" not in out


def test_leave_out_names_every_pole_up_to_the_limit(monkeypatch, capsys):
    exact = {f"L0/N{i}-": 0.6 for i in range(edo.SHOWN)}
    monkeypatch.setattr(edo, "default_on_poles", lambda *a: exact)
    edo.leave_out_default_on(_founds(), "r", ["t"], 10, {}, "m")
    assert capsys.readouterr().out.endswith(f"L0/N{edo.SHOWN - 1}- (60%).\n")


def test_the_family_command_plans_without_the_default_on_poles(toy_runner, tmp_path, monkeypatch):
    from openinterpretability.cli import cli

    seen = {}

    def every_pole_on(runner, texts, units, tokens):
        seen.update(runner=runner, texts=texts, tokens=tokens)
        return {u: 0.9 for u in units}

    monkeypatch.setattr(edo, "pole_shares", every_pole_on)
    out = CliRunner().invoke(cli, _args(toy_runner, tmp_path, monkeypatch))
    assert out.exit_code == 0, out.output
    assert "default-on poles from the joint plan: L" in out.output
    assert seen == {"runner": toy_runner, "texts": TEXTS, "tokens": 200}
    assert "The joint plan: 0 experiments" in out.output  # the toy plan had poles only
    assert not [line for line in out.output.splitlines() if line.startswith("  L")]
