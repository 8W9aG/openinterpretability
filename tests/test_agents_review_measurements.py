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
