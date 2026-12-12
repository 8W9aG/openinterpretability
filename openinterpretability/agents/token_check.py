"""The probe listing of the reviewer's token check, in a compact form (#9217).

Each probe is one line: its text, with a ``|`` at each token boundary that a space does
not show. The probes whose label can depend on a token split come first.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import takewhile
from operator import eq
from pathlib import Path

from openinterpretability.agents.probe_hints import has_pos_labels, pos_line
from openinterpretability.core.fence import fence

MARK = "|"

COMPACT_RULE = (
    f"Each probe is shown once, as its text with a {MARK} at each token boundary. A space "
    f"starts the token after it, so a boundary at a space has no {MARK}: 'Reg{MARK}imental "
    f"rolls' is the tokens 'Reg', 'imental' and ' rolls'. A probe that has a 'tokens' line "
    "is listed token by token instead. Read this file once, then write the answer.\n"
)
SPLIT_HEADING = (
    "\nCheck these probes first. Each holds a claimed activating token in a form whose "
    "split can change the label, named in its 'check the split of' line, or has a label "
    "that a second reading of the hypothesis disagrees with:\n"
)
OTHER_HEADING = "\nThe other probes:\n"
SHORT_CHARS = 40  # the characters of a probe's text that its short form shows (#9222)
SHORT_RULE = (
    "A probe that ends with '(short form)' shows only the start of its text: nothing "
    "flags its label. Copy it unchanged from the probes file unless you see that its "
    "label is wrong.\n"
)
FLAG_LINE = "   a second reading of the hypothesis alone predicts {label}: check this label"
PROMPT_SUFFIX = ".check.prompt.md"  # the check prompt, next to ``<name>.probes.json``
# The line that `review --check-probes` prints when it writes no check prompt (#9225).
SKIPPED = "Token check skipped"
# The token check's rounds at most. One round cuts the reviewer's tokens by about 3/4.
# The cost: a probe that the reviewer rewrites in the check is not checked again (#12827).
TOKEN_CHECK_ROUNDS = 1


def prompt_path(probes_file: Path) -> Path:
    """Return the token-check prompt of ``probes_file``.

    Args:
        probes_file: The reviewer's probes, ``<name>.probes.json``.

    Returns:
        ``<name>.check.prompt.md`` in the same folder.

    >>> prompt_path(Path("ex/review.probes.json")).as_posix()
    'ex/review.check.prompt.md'
    """
    stem = probes_file.name.removesuffix(".json").removesuffix(".probes")
    return probes_file.with_name(stem + PROMPT_SUFFIX)


def nothing_to_check(probes, tokenizer, claimed: Sequence[str], flags) -> str | None:
    """Return why no probe label needs the check, or None when one may (#9225).

    Two things must hold. Jev answered and flags no probe. No probe holds a claimed
    activating token in a form whose split can change its label (:func:`split_triggers`).
    The caller checks the rest of the check prompt, such as a length warning.

    Args:
        probes: The probes, each an ``AdversarialProbe``.
        tokenizer: The model's tokenizer. Only ``encode`` and ``decode`` are used.
        claimed: The submission's claimed activating tokens.
        flags: Jev's flag for each probe, or None when Jev gave no answer.

    Returns:
        The reason, or None.

    Examples:
        >>> from types import SimpleNamespace as NS
        >>> tok = NS(encode=lambda text: [0], decode=lambda ids: " cat")
        >>> probe = NS(text=" cat", expected_active=True)
        >>> nothing_to_check([probe], tok, [" cat"], [False]).startswith("Jev flags none")
        True
        >>> nothing_to_check([probe], tok, [], [True]), nothing_to_check([probe], tok, [], None)
        (None, None)
    """
    if flags is None or any(flags):
        return None
    for probe in probes:
        tokens = [tokenizer.decode([i]) for i in tokenizer.encode(probe.text)]
        if split_triggers(probe.text, tokens, claimed):
            return None
    return f"Jev flags none of the {len(probes)} labels, and no label can depend on a token split"


def probe_block(n: int, probe, tokenizer, claimed: Sequence[str], is_head: bool,
                tagged: bool) -> tuple[bool, str]:  # fmt: skip
    """Return probe ``n`` as the model's tokens, and if its label can depend on a split.

    The block is one line in the compact form (:func:`marked`), or two lines with the
    tokens listed one by one. It adds a line for the claimed tokens to check, for a head
    the repeated token runs, and when ``tagged`` the parts of speech.

    Args:
        n: the probe's number in the probe set.
        probe: the probe, an ``AdversarialProbe``.
        tokenizer: the model's tokenizer. Only ``encode`` and ``decode`` are used.
        claimed: the submission's claimed activating tokens.
        is_head: True when the unit is an attention head.
        tagged: True when the submission has part-of-speech labels.

    Returns:
        ``(flagged, block)``. ``flagged`` is True when the label can depend on a split.

    Examples:
        >>> from types import SimpleNamespace as NS
        >>> pieces = ["In", " May", "day", "!"]
        >>> tok = NS(encode=lambda text: [0, 1, 2, 3], decode=lambda i: pieces[i[0]])
        >>> out = probe_block(3, NS(text="In Mayday!", expected_active=False), tok, [" May"],
        ...                   False, False)
        >>> out[0]
        True
        >>> print(out[1])
        3. expected inactive: 'In May|day|!'
           check the split of: ' May'
    """
    ids = tokenizer.encode(probe.text)
    tokens = [tokenizer.decode([i]) for i in ids]
    label = "active" if probe.expected_active else "inactive"
    compact = marked(probe.text, tokens)
    lines = [f"{n}. expected {label}: {(compact or probe.text)!r}"]
    if compact is None:
        lines.append(f"   tokens: {' | '.join(repr(t) for t in tokens)}")
    triggers = split_triggers(probe.text, tokens, claimed)
    if triggers:
        lines.append(f"   check the split of: {', '.join(map(repr, triggers))}")
    if is_head:
        runs = [f"{''.join(tokens[a:b])!r} ({b - a})" for a, b in repeated_runs(ids)]
        lines.append(f"   repeated token runs: {', '.join(runs) or 'none'}")
    if tagged:
        lines.append(pos_line(probe.text))
    return bool(triggers), "\n".join(lines)


def short_line(n: int, expected_active: bool, text: str) -> str:
    """Return probe ``n`` in short form: its label and the start of its text (#9222).

    Args:
        n: the probe's number in the probe set.
        expected_active: the probe's label.
        text: the probe's text.

    Returns:
        One line.

    >>> short_line(4, False, "The cat sat on the mat.")
    "4. expected inactive: 'The cat sat on the mat.' (short form)"
    >>> short_line(5, True, "x" * 50).endswith("xx…' (short form)")
    True
    """
    label = "active" if expected_active else "inactive"
    head = text if len(text) <= SHORT_CHARS else text[:SHORT_CHARS] + "…"
    return f"{n}. expected {label}: {head!r} (short form)"


def flag_line(expected_active: bool) -> str:
    """Return the line that marks a probe whose label Jev reads otherwise (#9222).

    Args:
        expected_active: the reviewer's label, which the second reading disagrees with.

    Returns:
        The line, without its newline.

    >>> flag_line(True).strip()
    'a second reading of the hypothesis alone predicts inactive: check this label'
    """
    return FLAG_LINE.format(label="inactive" if expected_active else "active")


def listing(blocks: Sequence[tuple[bool, str]]) -> str:
    """Return the probe blocks, the ones that can depend on a split first, each group fenced.

    Each block is ``(flagged, text)`` from :func:`probe_block`. The heading of a group is
    outside its fence, so that it stays an instruction. With no flagged block, the other
    probes have no heading.

    Args:
        blocks: the ``(flagged, text)`` pairs, in probe order.

    Returns:
        The listing, which starts with a newline.

    >>> text = listing([(False, "0. a"), (True, "1. b")])
    >>> text.startswith(SPLIT_HEADING), text.index("1. b") < text.index("0. a")
    (True, True)
    """
    split = [text for flagged, text in blocks if flagged]
    other = [text for flagged, text in blocks if not flagged]
    if not split:
        return "\n" + fence("\n".join(other))
    rest = OTHER_HEADING + fence("\n".join(other)) if other else ""
    return SPLIT_HEADING + fence("\n".join(split)) + rest


def marked(text: str, tokens: Sequence[str]) -> str | None:
    """Return ``text`` with a ``MARK`` at each token boundary that a space does not show.

    A boundary has no mark only in this case: the next token starts with one space and
    then a character that is not a space. Also, the token before it does not end with a
    space. Return ``None`` when the tokens do not join to ``text``. A split character
    causes this, or a tokenizer that drops a space when it decodes one token. Also return
    ``None`` when ``text`` contains ``MARK``.
    Then the caller must list the tokens one by one.

    Args:
        text: the probe's text.
        tokens: the probe's tokens, each decoded alone.

    Returns:
        The marked text, or ``None``.

    >>> marked("Regimental rolls.", ["Reg", "imental", " rolls", "."])
    'Reg|imental rolls|.'
    >>> marked("the cat", ["the", "cat"]) is None
    True
    """
    if "".join(tokens) != text or MARK in text:
        return None
    out = tokens[0] if tokens else ""
    for before, token in zip(tokens, tokens[1:], strict=False):
        shown = token[:1] == " " and token[1:2] not in ("", " ") and before[-1:] != " "
        out += token if shown else MARK + token
    return out


def skip_reason(submission, probes, tokenizer, flags) -> str | None:
    """Return why the token check can be skipped, or None when it must run (#9225).

    The check is skipped only when nothing in its prompt asks for a change. No label is
    flagged or depends on a split (:func:`nothing_to_check`). The probe lengths need no
    rebalance. A head's check also shows repeated token runs. A tagged submission's check
    shows parts of speech. So those checks always run.

    Args:
        submission: The submission under review.
        probes: The probes, each an ``AdversarialProbe``.
        tokenizer: The model's tokenizer.
        flags: Jev's flag for each probe, or None when Jev gave no answer.

    Returns:
        The reason, or None.

    Examples:
        >>> from types import SimpleNamespace as NS
        >>> tok = NS(encode=lambda text: [0], decode=lambda ids: " cat")
        >>> probes = [NS(text=" cat", expected_active=a) for a in (True, False)]
        >>> unit = NS(identifier=NS(kind="neuron"), confounds=None, activating_tokens=[],
        ...           first_token_floor=None)
        >>> skip_reason(unit, probes, tok, [False, False]).startswith("Jev flags none")
        True
        >>> unit.identifier.kind = "attn_head"
        >>> skip_reason(unit, probes, tok, [False, False]) is None
        True
    """
    from openinterpretability.harness.confounds import length_warning

    if submission.identifier.kind == "attn_head" or has_pos_labels(submission):
        return None
    reason = nothing_to_check(probes, tokenizer, submission.activating_tokens, flags)
    if reason is None or length_warning(probes, tokenizer, bool(submission.first_token_floor)):
        return None
    return reason


def split_triggers(text: str, tokens: Sequence[str], claimed: Sequence[str]) -> list[str]:
    """Return the claimed activating tokens whose letters occur in ``text`` with a split or merge.

    An occurrence is case-insensitive and ignores the claimed token's spaces. It counts
    only when tokenization changes the boundaries around it (#9270). Four cases count.
    Tokens do not join to ``text``, or a trigger splits across tokens. A trigger merges
    with punctuation in one token, or letters follow a word trigger directly. A whole
    token before separate punctuation, a case or space variant, or a trigger inside one
    longer word token does not count.

    Args:
        text: the probe's text.
        tokens: the probe's tokens, each decoded alone.
        claimed: the submission's claimed activating tokens.

    Returns:
        The claimed tokens to check, each once, in the order of ``claimed``.

    >>> split_triggers("In May.", ["In", " May", "."], [" May"])
    []
    >>> split_triggers("In Mayday", ["In", " May", "day"], [" May"])
    [' May']
    """
    ends, n = [], 0
    for token in tokens:
        n += len(token)
        ends.append(n)
    aligned = "".join(tokens) == text and len(text.lower()) == len(text)
    found = []
    for trigger in dict.fromkeys(claimed):
        key = trigger.strip().lower()
        if key and any(
            not aligned or _is_split(text, m.start(), m.end(), tokens, ends, key.isalnum())
            for m in re.finditer(re.escape(key), text.lower())
        ):
            found.append(trigger)
    return found


def _is_split(
    text: str,
    start: int,
    end: int,
    tokens: Sequence[str],
    ends: Sequence[int],
    alnum: bool,
) -> bool:
    """Return True when ``text[start:end]`` has a token-boundary split or merge (#9270).

    Args:
        text: the probe's text.
        start: the first character of the occurrence in ``text``.
        end: the character after the occurrence in ``text``.
        tokens: the probe's tokens, which join to ``text``.
        ends: the character after each token in ``text``.
        alnum: True when the trigger's stripped text is only letters or digits.

    Returns:
        True when the occurrence spans tokens, merges with punctuation in one token, or
        starts a word that continues in the next token.
    """
    i = next(i for i, e in enumerate(ends) if e > start)
    token, first = tokens[i], ends[i] - len(tokens[i])
    if end > ends[i]:
        # Split across two or more tokens. A word trigger needs word boundaries so a
        # short piece inside another word does not fire (#9270).
        if not alnum:
            return True
        return (start == 0 or not text[start - 1].isalnum()) and (
            end == len(text) or not text[end].isalnum()
        )
    stripped = token.strip()
    if stripped != token[start - first : end - first]:
        # One token holds extra characters. Flag a punctuation merge, not a word trigger
        # inside one longer word token (#9270).
        extra = token[: start - first] + token[end - first :]
        return not alnum or not any(c.isalnum() for c in extra)
    # One token holds the match cleanly. Flag when a word continues in the next token.
    after = tokens[i + 1] if i + 1 < len(tokens) else ""
    return stripped[-1].isalnum() and after[:1].isalnum()


def repeated_runs(ids: Sequence[int]) -> list[tuple[int, int]]:
    """Maximal runs ``ids[a:b]`` that also occur ending earlier in ``ids``, as ``(a, b)``.

    ``match[j]`` is the longest run ending at ``j`` that ends at some earlier position
    too; a run is reported where it stops growing.

    Args:
        ids: the probe's token IDs.

    Returns:
        The ``(a, b)`` pairs, in order of ``b``.

    >>> repeated_runs([5, 1, 2, 5, 1, 2])
    [(3, 6)]
    """
    match = [0] * len(ids)
    for j in range(len(ids)):
        for i in range(j):
            # The length of the common run that ends at i and at j. Read backwards from i and
            # j, it stops at the first pair that differs, or at the start of ids.
            k = sum(takewhile(bool, map(eq, ids[i::-1], ids[j::-1])))
            match[j] = max(match[j], k)
    return [
        (j - match[j] + 1, j + 1)
        for j in range(len(ids))
        if match[j] and (j + 1 == len(ids) or match[j + 1] != match[j] + 1)
    ]
