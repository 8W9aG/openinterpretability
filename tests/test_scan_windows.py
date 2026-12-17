"""Every model's explore draws scan in a window that its context holds (#8279)."""

from __future__ import annotations

from openinterpretability.planner import configured_windows
from openinterpretability.planner_heads import explore_audit

# Positions each configured model reads (its config's n_positions or max_position_embeddings).
CONTEXT = {
    "openai-community/gpt2": 1024,
    "EleutherAI/pythia-70m": 2048,
    "EleutherAI/pythia-160m": 2048,
    "EleutherAI/pythia-410m": 2048,
    "stanford-crfm/arwen-gpt2-medium-x21": 1024,
}


def test_a_pythia_explore_draw_scans_in_the_window_that_its_records_use():
    window = configured_windows()["EleutherAI/pythia-70m"]
    assert window == 1024
    assert explore_audit("EleutherAI/pythia-70m", 7, window).endswith(" --window-tokens 1024")


def test_every_configured_window_fits_its_models_context():
    for model, window in configured_windows().items():
        assert model in CONTEXT, f"add {model}'s context to CONTEXT"
        assert 0 < window <= CONTEXT[model]
