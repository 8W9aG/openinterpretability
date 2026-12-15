"""The reviewer's wiring readout of a unit that never fires (agents/review_measurements.py)."""

from openinterpretability.agents.review_measurements import _activation_wiring


def test_a_unit_with_no_positive_threshold_gets_no_wiring_and_runs_no_model(mocker):
    # A dead unit has scale 0, so its threshold is 0: no prompt can fire it.
    runner, submission = mocker.Mock(), mocker.Mock()
    assert _activation_wiring(submission, runner, [], 0.0) is None
    assert runner.mock_calls == [] and submission.mock_calls == []


def test_the_policy_chooses_what_the_causal_patches_hold(mocker):
    from openinterpretability.agents import review_measurements
    from openinterpretability.core.schemas import ReviewPolicy

    measure = mocker.patch.object(review_measurements, "causal_metrics", return_value="causal")
    mocker.patch.object(review_measurements, "_joint_ablation", return_value="joint")
    policy = ReviewPolicy(direct_effect=True, freeze_downstream=False)
    got = review_measurements.causal_readouts("sub", "runner", [], policy, 2.0)
    assert got == ("causal", "joint")
    measure.assert_called_once_with(
        "sub", "runner", freeze_downstream=False, direct_effect=True,
        null_neurons=policy.causal_null_neurons, min_change=policy.delta_abs_tolerance * 2.0,
    )  # fmt: skip
    assert not ReviewPolicy().direct_effect  # the MLP freeze stays the default


def test_settle_first_token_floor_measures_scale_from_counterfactuals_when_missing(mocker):
    from types import SimpleNamespace

    from openinterpretability.agents import review_measurements
    from openinterpretability.core.schemas import CounterfactualPair, ReviewPolicy

    mocker.patch.object(review_measurements, "submission_unit", return_value="unit")
    peak = mocker.patch.object(review_measurements, "peak_strength", return_value=2.5)
    sub = SimpleNamespace(
        max_activation=None,
        first_token_floor=False,
        counterfactuals=[
            CounterfactualPair(
                base_prompt="base a", counterfactual_prompt="cf a", expected_delta=0.5
            )
        ],
    )
    _, unit, scale = review_measurements.settle_first_token_floor(sub, "runner", ReviewPolicy())
    assert unit == "unit" and scale == 2.5
    peak.assert_called_once_with("runner", "unit", "base a")


def test_measure_probes_passes_logits_false_checks_sub_unit_scale_and_rounds_to_six(mocker):
    from openinterpretability.agents import review_measurements
    from openinterpretability.agents.reviewer import AdversarialProbe

    mocker.patch.object(review_measurements, "prompt_tokens", return_value=4)
    mapped = mocker.patch.object(
        review_measurements, "map_layer_major", return_value=[0.1234567, 0.4]
    )
    probes = [
        AdversarialProbe(text="low", expected_active=False, rationale="neg"),
        AdversarialProbe(text="high", expected_active=True, rationale="pos"),
    ]
    results, _, actual = review_measurements.measure_probes(
        "runner", "unit", probes, scale=0.5, threshold=0.2
    )
    assert mapped.call_args.kwargs["logits"] is False
    assert actual == [False, True]
    assert results[0].activation == 0.123457


def test_measure_counterfactuals_fails_when_delta_disagrees(mocker):
    from types import SimpleNamespace

    from openinterpretability.agents import review_measurements
    from openinterpretability.core.schemas import CounterfactualPair, ReviewPolicy

    mocker.patch.object(review_measurements, "prompt_tokens", return_value=4)
    mocker.patch.object(review_measurements, "map_layer_major", return_value=[1.0, 1.0])
    sub = SimpleNamespace(
        counterfactuals=[
            CounterfactualPair(base_prompt="a", counterfactual_prompt="b", expected_delta=0.8)
        ]
    )
    results = review_measurements.measure_counterfactuals(
        "runner", "unit", sub, scale=1.0, policy=ReviewPolicy()
    )
    assert results[0].measured is True and results[0].passed is False


def test_lookahead_result_reports_claimed_retrospective_in_detail(mocker):
    from types import SimpleNamespace

    from openinterpretability.agents import review_measurements
    from openinterpretability.core.schemas import CounterfactualPair, LookaheadProfile

    mocker.patch.object(
        review_measurements,
        "ablation_profile",
        return_value=LookaheadProfile(is_lookahead=False, kl_divergence=0.01),
    )
    sub = SimpleNamespace(
        counterfactuals=[
            CounterfactualPair(base_prompt="a", counterfactual_prompt="b", expected_delta=0.5)
        ],
        lookahead=LookaheadProfile(is_lookahead=False, kl_divergence=0.0),
    )
    res = review_measurements.lookahead_result("runner", mocker.Mock(), sub)
    assert res.passed is True
    assert res.detail.startswith("claimed retrospective; measured retrospective")
