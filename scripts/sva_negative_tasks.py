"""Five unrelated prompt-pair tasks for circuit task-selectivity tests (issue #7186).

Each task returns a :class:`scripts.circuit_study.PairTask` with equal token counts on
Pythia-70m's tokenizer. Fixed word lists avoid system dictionary dependencies.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts.circuit_study import CONTEXT, NAMES, PairTask, names_task, word_task

NEGATIVE_PAIRS = 80

# Fixed two-token words that Pythia-70m step143000 ranks in its top 10, avoiding OS word lists.
TWO_TOKEN_WORDS = (
    "pianistic", "smoother", "bruising", "ugliness", "missive", "chanter", "undying", "escapism",
    "springing", "ileitis", "illegality", "edgewise", "dollmaking", "hurriedly", "intolerable",
    "cytosine", "abstention", "evangelize", "umbilication", "subjectivity", "assumingly",
    "kitchenware", "circulatory", "subsurface",
)  # fmt: skip

CAPITALS = (
    ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"),
    ("Japan", "Tokyo"), ("Russia", "Moscow"), ("China", "Beijing"), ("England", "London"),
    ("Greece", "Athens"), ("Egypt", "Cairo"), ("Canada", "Ottawa"),
)  # fmt: skip

GENDER_PAIRS = (
    ("king", "he", "queen", "she"), ("boy", "he", "girl", "she"),
    ("man", "he", "woman", "she"), ("father", "he", "mother", "she"),
    ("brother", "he", "sister", "she"), ("uncle", "he", "aunt", "she"),
    ("prince", "he", "princess", "she"), ("husband", "he", "wife", "she"),
)  # fmt: skip
GENDER_VERBS = ("said", "knew", "thought", "hoped", "felt")

ANTONYMS = (
    ("hot", "cold"), ("big", "small"), ("fast", "slow"), ("old", "new"),
    ("good", "bad"), ("high", "low"), ("long", "short"), ("dark", "light"),
    ("rich", "poor"), ("hard", "soft"), ("clean", "dirty"), ("happy", "sad"),
)  # fmt: skip


def capitals_task(tok, n: int, seed: int) -> PairTask:
    """Build country-to-capital factual recall pairs with equal token counts.

    Args:
        tok: Model tokenizer that encodes prompts and targets.
        n: Number of pairs to sample.
        seed: Random seed for pair sampling.

    Returns:
        Tokenized ``PairTask`` for country-to-capital recall.
    """
    valid = [
        (c, cap)
        for c, cap in CAPITALS
        if len(tok.encode(" " + c)) == 1 and len(tok.encode(" " + cap)) == 1
    ]
    rng, clean, corrupted, good, bad = random.Random(seed), [], [], [], []
    for _ in range(n):
        (c1, cap1), (c2, cap2) = rng.sample(valid, 2)
        clean.append(tok.encode(f"The capital of {c1} is"))
        corrupted.append(tok.encode(f"The capital of {c2} is"))
        good.append(tok.encode(" " + cap1)[0])
        bad.append(tok.encode(" " + cap2)[0])
    return PairTask(clean, corrupted, good, bad)


def gender_task(tok) -> PairTask:
    """Build pronoun gender agreement pairs with equal token counts.

    Args:
        tok: Model tokenizer that encodes prompts and pronouns.

    Returns:
        Tokenized ``PairTask`` contrasting ``" he"`` and ``" she"``.
    """
    valid = [
        row
        for row in GENDER_PAIRS
        if len(tok.encode(" " + row[0])) == 1 and len(tok.encode(" " + row[2])) == 1
    ]
    clean, corrupted, good, bad = [], [], [], []
    for m_noun, m_pron, f_noun, f_pron in valid:
        for verb in GENDER_VERBS:
            m_ids, f_ids = (
                tok.encode(f"The {m_noun} {verb} that"),
                tok.encode(f"The {f_noun} {verb} that"),
            )
            m_tok, f_tok = tok.encode(" " + m_pron)[0], tok.encode(" " + f_pron)[0]
            clean.extend([m_ids, f_ids])
            corrupted.extend([f_ids, m_ids])
            good.extend([m_tok, f_tok])
            bad.extend([f_tok, m_tok])
    return PairTask(clean, corrupted, good, bad)


def antonyms_task(tok, n: int, seed: int) -> PairTask:
    """Build adjective antonym pairs with equal token counts.

    Args:
        tok: Model tokenizer that encodes prompts and targets.
        n: Number of pairs to sample.
        seed: Random seed for pair sampling.

    Returns:
        Tokenized ``PairTask`` for adjective antonyms.
    """
    valid = [
        (a, b)
        for a, b in ANTONYMS
        if len(tok.encode(" " + a)) == 1 and len(tok.encode(" " + b)) == 1
    ]
    rng, clean, corrupted, good, bad = random.Random(seed), [], [], [], []
    for _ in range(n):
        (a1, o1), (a2, o2) = rng.sample(valid, 2)
        clean.append(tok.encode(f"The opposite of {a1} is"))
        corrupted.append(tok.encode(f"The opposite of {a2} is"))
        good.append(tok.encode(" " + o1)[0])
        bad.append(tok.encode(" " + o2)[0])
    return PairTask(clean, corrupted, good, bad)


def build_negative_tasks(tok, n: int = NEGATIVE_PAIRS, seed: int = 0) -> dict[str, PairTask]:
    """Build five unrelated tasks for the circuit task-selectivity test.

    Args:
        tok: Model tokenizer that encodes prompts and targets.
        n: Target number of pairs for sampled tasks.
        seed: Random seed for sampled tasks.

    Returns:
        Mapping from task name to ``PairTask``.
    """
    # Filter fixed words to two-token entries so every word_completion prompt matches length.
    two_tok = [w for w in TWO_TOKEN_WORDS if len(tok.encode(" " + w)) == 2]
    _ = (CONTEXT, NAMES)
    return {
        "names": names_task(tok, n, seed),
        "word_completion": word_task(tok, n, seed, two_tok),
        "capitals": capitals_task(tok, n, seed),
        "gender": gender_task(tok),
        "antonyms": antonyms_task(tok, n, seed),
    }
