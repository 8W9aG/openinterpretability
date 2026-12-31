"""Every model's explore draws scan in a window that its context holds (#8279, #4029)."""

from __future__ import annotations

from openinterpretability.corpora.corpus_layouts import PASSAGE_CHARS
from openinterpretability.planning.planner import configured_models, configured_windows
from openinterpretability.planning.planner_heads import explore_audit

# Positions each configured model reads (its config's n_positions or max_position_embeddings).
CONTEXT = {
    "allenai/OLMo-2-0425-1B": 4096,
    "Qwen/Qwen2.5-0.5B": 32768,
    "Qwen/Qwen2.5-1.5B": 131072,
    "Qwen/Qwen2.5-3B": 32768,
    "openai-community/gpt2": 1024,
    "EleutherAI/pythia-70m": 2048,
    "EleutherAI/pythia-160m": 2048,
    "EleutherAI/pythia-410m": 2048,
    "stanford-crfm/arwen-gpt2-medium-x21": 1024,
}

# The most tokens a corpus document can have. A document holds at most PASSAGE_CHARS
# characters, and a character is at most 4 UTF-8 bytes. The configured models' byte-level
# BPE tokenizers give at most one token for each byte.
LONGEST_DOCUMENT_TOKENS = 4 * PASSAGE_CHARS


def test_a_pythia_explore_draw_scans_in_the_window_that_its_records_use():
    window = configured_windows()["EleutherAI/pythia-70m"]
    assert window == 1024
    assert explore_audit("EleutherAI/pythia-70m", 7, window).endswith(" --window-tokens 1024")


def test_every_configured_window_fits_its_models_context():
    for model, window in configured_windows().items():
        assert model in CONTEXT, f"add {model}'s context to CONTEXT"
        assert 0 < window <= CONTEXT[model]


def test_every_explored_model_has_a_known_context():
    missing = [m for m in configured_models() if m not in CONTEXT]
    assert not missing, f"add the context of {missing} to CONTEXT"


def test_a_model_with_no_window_reads_the_longest_corpus_document():
    # Without a window, the draw's audit reads whole documents. Then `audit` exits 2 on a
    # document longer than the model's context (#4029).
    windows = configured_windows()
    short = [
        m for m in configured_models() if m not in windows and CONTEXT[m] < LONGEST_DOCUMENT_TOKENS
    ]
    assert not short, f"add {short} to [tool.openinterpretability.window_tokens]"
