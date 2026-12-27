"""Prompt batteries for the reasoning-core study (#15322)."""

from __future__ import annotations

# 24 algorithmic / in-context reasoning prompts: (prompt, expected_target, sub_type)
REASONING_PROMPTS: tuple[tuple[str, str, str], ...] = (
    # In-context copying / deduction (6)
    ("Alice likes apples. Bob likes bananas. Alice likes", " apples", "copy"),
    ("John lives in London. Mary lives in Paris. John lives in", " London", "copy"),
    ("The red box holds gold. The blue box holds silver. The red box holds", " gold", "copy"),
    ("First code: alpha. Second code: beta. First code:", " alpha", "copy"),
    ("Tom bought a bicycle. Sue bought a boat. Tom bought a", " bicycle", "copy"),
    ("On Monday it rained. On Tuesday it snowed. On Monday it", " rained", "copy"),
    # Arithmetic and sequences
    ("1, 2, 3, 4,", " 5", "sequence"),
    ("10, 20, 30, 40,", " 50", "sequence"),
    ("2 + 2 =", " 4", "arithmetic"),
    ("3 + 4 =", " 7", "arithmetic"),
    ("5 + 5 =", " 10", "arithmetic"),
    ("Monday, Tuesday, Wednesday, Thursday,", " Friday", "sequence"),
    # Delimiter / bracket / format tracking (6)
    ("values = [1, 2, 3", "]", "format"),
    ("result = compute(a, b", ")", "format"),
    ('config = {"host": "localhost"', "}", "format"),
    ('She whispered, "Please stay quiet', '"', "format"),
    ("Step 1: open. Step 2: read. Step 3:", " close", "format"),
    ("if x > 0:\n    return True\nelse:\n    return", " False", "format"),
    # Relational / syntactic analogies (6)
    ("Hot is to cold as up is to", " down", "analogy"),
    ("Day is to night as light is to", " dark", "analogy"),
    ("Big is to small as fast is to", " slow", "analogy"),
    ("King is to queen as brother is to", " sister", "analogy"),
    ("Walk is to walked as talk is to", " talked", "analogy"),
    ("Cat is to cats as dog is to", " dogs", "analogy"),
)

# 24 factual / encyclopedic recall prompts: (prompt, expected_target, sub_type)
FACTUAL_PROMPTS: tuple[tuple[str, str, str], ...] = (
    # World capitals (8)
    ("The capital of France is", " Paris", "capital"),
    ("The capital of Japan is", " Tokyo", "capital"),
    ("The capital of Italy is", " Rome", "capital"),
    ("The capital of Germany is", " Berlin", "capital"),
    ("The capital of Spain is", " Madrid", "capital"),
    ("The capital of Russia is", " Moscow", "capital"),
    ("The capital of China is", " Beijing", "capital"),
    ("The capital of Egypt is", " Cairo", "capital"),
    # Science, elements, and planets
    ("Water is composed of hydrogen and", " oxygen", "science"),
    ("The chemical symbol for gold is", " Au", "science"),
    ("The chemical symbol for iron is", " Fe", "science"),
    ("The planet closest to the Sun is", " Mercury", "science"),
    ("The largest planet in the solar system is", " Jupiter", "science"),
    ("Plants absorb carbon dioxide and release", " oxygen", "science"),
    ("The boiling point of water in Celsius is", " 100", "science"),
    ("The hardest natural mineral is", " diamond", "science"),
    # Geography, culture, and history
    ("The Nile River flows through", " Egypt", "geography"),
    ("The Amazon rainforest is located in South", " America", "geography"),
    ("The Eiffel Tower is located in", " Paris", "geography"),
    ("The Statue of Liberty is in New", " York", "geography"),
    ("William Shakespeare was born in", " England", "history"),
    ("Albert Einstein developed the theory of", " relativity", "history"),
    ("The official language of Brazil is", " Portuguese", "geography"),
    ("The currency used in Japan is the", " yen", "geography"),
)
