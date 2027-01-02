"""What `explain` prints for the units of an answer (explain_print.py)."""

from openinterpretability.explain import Explanation, PoleAttribution
from openinterpretability.explain.explain_groups import GroupAttribution
from openinterpretability.explain.explain_print import print_result


def test_a_hub_and_the_groups_are_printed(capsys):
    hub = {"hub": "L1-N2", "href": "models/m/hubs/L1-N2.html", "active_share": 0.6,
           "default_on": True}  # fmt: skip
    pole = PoleAttribution(1, 2, "positive", 0.5, 1.0, hub=hub)
    groups = [
        GroupAttribution("superposition", "L1/Sx", 3, 0.4, "VERIFIED", "reads b", -0.2),
        GroupAttribution("circuit", "C4", 2, -0.1),
    ]
    result = Explanation("a b", -1, " c", 2.0, [pole], 1.0, 0.0, groups=groups)
    print_result(result)
    out = capsys.readouterr().out
    assert "hub L1-N2 (" in out and "default-on, active on 60% of its scan" in out
    assert "Superpositions and circuits (they overlap with the units above):" in out
    assert "L1/Sx (superposition, 3 members)" in out and "-0.20  VERIFIED" in out
    assert "reads b" in out and "C4 (circuit, 2 members)" in out


def test_print_result_header_truncation_and_unchanged_top_token(capsys):
    long_text = "x" * 120
    pole = PoleAttribution(
        0, 1, "positive", 0.5, 1.0, status="VERIFIED", explanation=long_text, max_activation=4.0
    )
    joint = {"poles": 1, "logit_change": -0.5, "top_token_changed": False, "new_top_token": "z"}
    result = Explanation("a b", -1, " c", 2.0, [pole], 1.0, 1.0, joint=joint)
    print_result(result)
    out = capsys.readouterr().out
    header = (
        f"{'unit':<14} {'attribution':>11} {'share':>6} {'ablated Δ':>9} {'peak/max':>9}  status"
    )
    assert header in out
    assert "XXXX" not in out and "0.25  VERIFIED" in out
    assert "x" * 110 in out and "x" * 111 not in out
    assert "the top token stays" in out


def test_spot_warnings_reach_print_narrator_and_record(capsys):
    from types import SimpleNamespace

    from openinterpretability.cli.runs.cli_explain_helpers import _record
    from openinterpretability.explain.explain_narrate import evidence, spot_warnings

    poles = [
        PoleAttribution(1, n, pole, value, 1.0, ablation_change=change)
        for n, (pole, value, change) in enumerate(
            [
                ("positive", 1.0, 1.0),
                ("negative", -1.0, 0.49),
                ("head", 1.0, -2.01),
                ("positive", 1.0, -2.0),
                ("negative", -1.0, 0.5),
                ("positive", 0.0, 0.0),
                ("positive", 1.0, None),
                ("positive", 1.0, 0.0),
            ]
        )
    ]
    group = GroupAttribution("circuit", "C4", 2, 0.0, ablation_change=1.0)
    result = Explanation("ab", -1, " c", 2.0, poles, 7.0, 0.0, groups=[group])
    plan = SimpleNamespace(experiments=[], groups=[], blocked=0.0)
    factor = "magnitudes differ by more than a factor of 2"
    expected = [
        "L1/N0+: opposite sign (predicted -1, observed +1)",
        f"L1/N1−: {factor} (predicted +1, observed +0.49)",
        f"L1/H2: {factor} (predicted -1, observed -2.01)",
        f"L1/N7+: {factor} (predicted -1, observed +0)",
        f"C4: {factor} (predicted -0, observed +1)",
    ]
    assert spot_warnings(result) == expected
    print_result(result)
    out = capsys.readouterr().out
    for warning in expected:
        assert (
            f"Warning: ablation check for {warning}. Explained share uses attribution only." in out
        )
    ev = evidence(result, {}, plan)
    assert ev["spot_warnings"] == expected
    assert "qualify the explained share" in ev["notes"]
    record = _record("toy", result, {}, plan, {})
    assert record.spot_warnings == expected
    old = record.model_dump(exclude={"spot_warnings"})
    assert type(record).model_validate(old).spot_warnings == []
