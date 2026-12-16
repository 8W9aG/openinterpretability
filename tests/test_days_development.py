"""``scripts/days_development.py``: the " days" answer over Pythia's checkpoints (#5061)."""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location(
    "days_development", Path(__file__).parents[1] / "scripts" / "days_development.py"
)
dd = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dd)


def test_the_steps_are_sorted_and_end_at_the_final_checkpoint():
    assert list(dd.STEPS) == sorted(set(dd.STEPS))
    assert dd.STEPS[0] == 0 and dd.STEPS[-1] == 143000


def test_the_wrong_prompts_are_the_six_whose_right_unit_is_not_copied():
    cases = dd.wrong_prompts()
    assert len(cases) == 6
    assert all(right != copied for _, right, copied, _, _ in cases)
    assert cases[1][0] == "A week has seven days and a year has twelve"


def test_the_induction_heads_are_not_copy_heads():
    assert not set(dd.INDUCTION_HEADS) & set(dd.cfu.COPY_HEADS)


def test_tokens_seen_counts_pythia_batches():
    assert dd.tokens_seen(0) == 0
    assert dd.tokens_seen(2) == 2 * 1024 * 2048


def test_icl_score_reads_the_loss_that_predicts_each_token():
    # Position i holds the loss of token i + 1, so token 2 is at position 1.
    losses = torch.tensor([[9.0, 4.0, 1.0], [9.0, 2.0, 3.0]])
    assert dd.icl_score(losses, early=2, late=3) == pytest.approx(-1.0)


def test_first_lead_finds_the_first_positive_gap_of_the_prompt():
    rows = [
        {"step": 0, "prompts": [{"prompt": "a", "gap": -1.0}, {"prompt": "b", "gap": 0.2}]},
        {"step": 64, "prompts": [{"prompt": "a", "gap": 0.0}, {"prompt": "b", "gap": -0.2}]},
        {"step": 128, "prompts": [{"prompt": "a", "gap": 0.1}, {"prompt": "b", "gap": -0.3}]},
    ]
    assert dd.first_lead(rows, "a") == 128  # a gap of 0 is a tie, not a lead
    assert dd.first_lead(rows, "b") == 0
    assert dd.first_lead(rows[:2], "a") is None
