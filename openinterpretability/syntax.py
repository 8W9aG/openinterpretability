"""Label the tokens of source code from its syntax tree, for the scan's syntax label sets.

A document with a known programming language (a corpus's ``code_language`` field) goes
through tree-sitter. Tree-sitter tolerates the broken code that a cut at ``max_chars``
leaves. Every character of the document then has one label in each of these label sets.

* ``syntax node``: identifier, keyword, string, comment, number, operator, bracket,
  punctuation, whitespace or other. A string or a comment counts as one node, so its
  contents are not read as code.
* ``bracket depth``: how many round, square and curly brackets are open. A bracket has
  the depth of what it holds. Angle brackets don't count, because most grammars do not
  tell them from comparison operators. Depths of ``MAX_DEPTH`` or more share one label.
* ``round depth``: the same count for round brackets only. GPT-2's L2 N676+ follows this
  count, and the count of all brackets hides it (papers/syntax-positive-controls/README.md).
* ``indent depth``: the indentation of the character's line, in levels. A blank line has
  the level of the line before it.
* ``syntax construct``: the innermost function, type definition, parameter list, call's
  arguments, import, loop or conditional around the character, or ``top level``.

The grammars name their nodes differently. So this module sorts node names into shared
labels by pattern. The sort is approximate and is not a language's own specification.
A language with no grammar in :data:`GRAMMARS` has no spans, so its tokens are unlabelled.
Tree-sitter gives offsets in UTF-8 bytes, and this module converts them to characters.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from importlib.metadata import version

from openinterpretability.core.confounds import (
    BRACKET_DEPTH,
    INDENT_DEPTH,
    ROUND_DEPTH,
    SYNTAX_CONSTRUCT,
    SYNTAX_NODE,
)
from openinterpretability.harness.annotations import Span
from openinterpretability.syntax_helpers import (
    DEFAULT_INDENT as DEFAULT_INDENT,
)
from openinterpretability.syntax_helpers import (
    _char_offsets as _char_offsets,
)
from openinterpretability.syntax_helpers import (
    _encode as _encode,
)
from openinterpretability.syntax_helpers import (
    _indent_unit as _indent_unit,
)
from openinterpretability.syntax_helpers import (
    _runs as _runs,
)

# The github-code preset's `language` values and their grammars: (package, module function).
# These are its most frequent programming languages. Markup and build files have no entry.
GRAMMARS = {
    "C": ("tree-sitter-c", "language"),
    "C#": ("tree-sitter-c-sharp", "language"),
    "C++": ("tree-sitter-cpp", "language"),
    "GO": ("tree-sitter-go", "language"),
    "Haskell": ("tree-sitter-haskell", "language"),
    "Java": ("tree-sitter-java", "language"),
    "JavaScript": ("tree-sitter-javascript", "language"),
    "Lua": ("tree-sitter-lua", "language"),
    "PHP": ("tree-sitter-php", "language_php"),
    "Python": ("tree-sitter-python", "language"),
    "Ruby": ("tree-sitter-ruby", "language"),
    "Rust": ("tree-sitter-rust", "language"),
    "Scala": ("tree-sitter-scala", "language"),
    "Shell": ("tree-sitter-bash", "language"),
    "TypeScript": ("tree-sitter-typescript", "language_typescript"),
}

IDENTIFIER = "identifier"
KEYWORD = "keyword"
STRING = "string"
COMMENT = "comment"
NUMBER = "number"
OPERATOR = "operator"
BRACKET = "bracket"
PUNCTUATION = "punctuation"
WHITESPACE = "whitespace"
OTHER = "other"

TOP_LEVEL = "top level"
MAX_DEPTH = 8  # depths from here share a label: few tokens are deeper

CLOSER = {"(": ")", "[": "]", "{": "}"}
OPENING, CLOSING = set(CLOSER), set(CLOSER.values())
# What can end a comment or a string that a cut leaves open: a line comment, a block
# comment, then the quotes. The first entry adds nothing.
_STARTS = ("", "\n", "*/", '"', "'", "`")
END_KEYWORD_LANGUAGES = {"Lua", "Ruby"}  # a block closes with `end`
MAX_END_KEYWORDS = 12  # more blocks than a cut document leaves open
_SEPARATORS = {",", ";", ":", "::", "."}

_ATOMS = (
    (COMMENT, re.compile(r"comment")),
    (STRING, re.compile(r"(^|_)(string|char|character|heredoc|regex)(_|$)")),
)
_NUMBER = re.compile(r"(^|_)(number|integer|int|float|floating|decimal|hex|octal|binary|real)(_|$)")
_NAMED_KEYWORD = re.compile(
    r"^(true|false|null|nil|none|this|self|super|primitive_type|predefined_type|void_type"
    r"|boolean_type|boolean_literal|null_literal|integral_type|floating_point_type)$"
)
_NAME = re.compile(r"identifier|name|word|variable|constant|symbol|field|type")
# Innermost wins, because the walk paints a child's characters after its parent's.
_CONSTRUCTS = (
    ("import", re.compile(r"import|include|using_directive|use_declaration|namespace_use")),
    ("call arguments", re.compile(r"^(argument_list|arguments|actual_parameters)$")),
    ("parameters", re.compile(r"parameter")),
    (
        "function",
        re.compile(
            r"^(function|method|lambda|closure_expression|func_literal|arrow_function"
            r"|generator_function|anonymous_function)"
            r"(_definition|_declaration|_item|_expression|_creation_expression)?$"
            r"|^constructor_declaration$"
        ),
    ),
    (
        "type definition",
        re.compile(
            r"^(class|struct|interface|enum|trait|union|impl|object|module|namespace|type)"
            r"_(definition|declaration|specifier|item)$|^(class|module)$"
        ),
    ),
    (
        "loop",
        re.compile(
            r"^(for|while|do|foreach|enhanced_for|for_in|for_range|repeat|loop|until)"
            r"(_statement|_expression)?$"
        ),
    ),
    ("conditional", re.compile(r"^(if|unless|match|case)(_statement|_expression)?$|switch_")),
)


def detector() -> str:
    """Name the parser and grammar versions, which fix what the syntax label sets say."""
    packages = ("tree-sitter", *sorted(package for package, _ in GRAMMARS.values()))
    return f"openinterpretability.syntax ({', '.join(f'{p} {version(p)}' for p in packages)})"


@cache
def _parser(language: str):
    """Return the parser of ``language``, a key of :data:`GRAMMARS`.

    Args:
        language: Programming language key in :data:`GRAMMARS`.
    """
    import tree_sitter

    package, function = GRAMMARS[language]
    module = importlib.import_module(package.replace("-", "_"))
    return tree_sitter.Parser(tree_sitter.Language(getattr(module, function)()))


def _node_kind(node_type: str, named: bool, text: str) -> str:
    """Return the ``syntax node`` label of a tree leaf (or of a string or comment).

    Args:
        node_type: Tree-sitter node type name.
        named: Tree-sitter ``is_named`` flag for the node.
        text: Source slice covered by the node.
    """
    if not named:
        if text in OPENING or text in CLOSING:
            return BRACKET
        if text in _SEPARATORS:
            return PUNCTUATION
        return KEYWORD if text[:1].isalpha() or text[:1] == "_" else OPERATOR
    for label, pattern in _ATOMS:
        if pattern.search(node_type):
            return label
    if _NUMBER.search(node_type):
        return NUMBER
    if _NAMED_KEYWORD.match(node_type):
        return KEYWORD
    return IDENTIFIER if _NAME.search(node_type) else OTHER


def _atom(node) -> bool:
    """Check if ``node`` is a string or comment whose contents are not code.

    Args:
        node: Tree-sitter syntax node to inspect.
    """
    return node.is_named and any(pattern.search(node.type) for _, pattern in _ATOMS)


def _construct(node) -> str | None:
    """Return the ``syntax construct`` label of a node, or ``None`` if it opens none.

    Args:
        node: Tree-sitter syntax node to classify.
    """
    if node.is_named:
        for label, pattern in _CONSTRUCTS:
            if pattern.search(node.type):
                return label
    return None


def _paint(text: str, language: str) -> tuple[list[str], list[str]]:
    """Return each character's ``syntax node`` and ``syntax construct`` labels, from one parse.

    Args:
        text: Source code text to parse and label.
        language: Programming language key in :data:`GRAMMARS`.
    """
    chars = _char_offsets(text)
    nodes: list[str | None] = [None] * len(text)
    constructs = [TOP_LEVEL] * len(text)
    root = _parser(language).parse(_encode(text)).root_node
    todo = [root]
    while todo:  # not recursive, because deep code would pass Python's recursion limit
        node = todo.pop()
        start, end = chars[node.start_byte], chars[node.end_byte]
        # The root is the file. Python calls it `module`, which is not a Ruby `module`.
        if node != root and (construct := _construct(node)) is not None:
            constructs[start:end] = [construct] * (end - start)
        if _atom(node) or not node.children:
            kind = _node_kind(node.type, node.is_named, text[start:end])
            nodes[start:end] = [kind] * (end - start)
        else:
            todo.extend(reversed(node.children))
    return [_gap_kind(text[i]) if n is None else n for i, n in enumerate(nodes)], constructs


def _open_brackets(text: str, nodes: Sequence[str]) -> str:
    """Return the closing brackets of the brackets still open at the end of ``text``.

    Args:
        text: Source code text to scan.
        nodes: Per-character ``syntax node`` labels for ``text``.
    """
    stack: list[str] = []
    for i, char in enumerate(text):
        node = nodes[i]
        if node == BRACKET and char in OPENING:
            stack.append(CLOSER[char])
        elif node == BRACKET and char in CLOSING and stack:
            stack.pop()
    return "".join(reversed(stack))


def _missing_closers(text: str, nodes: Sequence[str]) -> str:
    """Return what closes the brackets still open at the end of ``text``.

    Args:
        text: Source code text to inspect.
        nodes: Per-character ``syntax node`` labels for ``text``.
    """
    # A cut also leaves a statement unfinished, and a block needs its statements to end.
    return _open_brackets(text, nodes).replace("}", ";}")


def _error_chars(text: str, limit: int, language: str) -> int:
    """Count the characters before ``limit`` that the parser puts in an error node.

    A node that the parser had to make up (a missing token) counts as one character more.
    A parse with no error gives 0.

    Args:
        text: Source code text to parse.
        limit: Character offset bound for counting error spans.
        language: Programming language key in :data:`GRAMMARS`.
    """
    root = _parser(language).parse(_encode(text)).root_node
    if not root.has_error:
        return 0
    chars, count, todo = _char_offsets(text), 0, [root]
    while todo:
        node = todo.pop()
        if node.type == "ERROR" or node.is_missing:
            start, end = chars[node.start_byte], chars[node.end_byte]
            count += max(0, min(end, limit) - min(start, limit)) + node.is_missing
        elif node.has_error:
            todo.extend(node.children)
    return count


def _endings(text: str, nodes: Sequence[str], language: str) -> list[str]:
    """Return the texts that can end a cut ``text``, shortest first.

    A cut can stop inside a comment or a string. So each ending starts with nothing, a line
    break, the end of a block comment or a quote. Then come the closing brackets that are
    open after that start, with and without a ``;`` before each ``}``. In
    :data:`END_KEYWORD_LANGUAGES`, a block closes with ``end`` and not with a bracket. So
    there, endings also add up to ``MAX_END_KEYWORDS`` of them, before or after the brackets.

    Args:
        text: Truncated source code text.
        nodes: Per-character ``syntax node`` labels for ``text``.
        language: Programming language key in :data:`GRAMMARS`.
    """
    out: set[str] = set()
    for start in _STARTS:
        start_nodes = nodes if not start else _paint(text + start, language)[0][: len(text)]
        brackets = _open_brackets(text, start_nodes)
        tails = {brackets, brackets.replace("}", ";}")}
        if language in END_KEYWORD_LANGUAGES:
            for n in range(MAX_END_KEYWORDS + 1):
                tails |= {brackets + "\nend" * n, "\nend" * n + brackets}
        out |= {start + tail for tail in tails}
    return sorted(out - {""}, key=lambda ending: (len(ending), ending))


def parse_labels(text: str, language: str) -> tuple[list[str], list[str]]:
    """Return each character's ``syntax node`` and ``syntax construct`` labels.

    The corpus cuts a document at ``max_chars``, usually inside a class or a function. The
    parser then has no node for that class or function, so its contents read as top level.
    So when the parse has errors, this parses again with an ending added, and labels only
    ``text``. The ending is the one of :func:`_endings` that leaves the fewest characters
    of ``text`` in error nodes, and the shortest of those. If no ending lowers that count,
    the ending closes the open brackets as the first parse reads them.

    Args:
        text: Source code text to label.
        language: Programming language key in :data:`GRAMMARS`.
    """
    nodes, constructs = _paint(text, language)
    errors = _error_chars(text, len(text), language)
    if not errors:
        return nodes, constructs
    scored = (
        (_error_chars(text + e, len(text), language), e) for e in _endings(text, nodes, language)
    )
    best = min(scored, key=lambda pair: pair[0], default=None)
    ending = best[1] if best is not None and best[0] < errors else _missing_closers(text, nodes)
    if not ending:
        return nodes, constructs
    nodes, constructs = _paint(text + ending, language)
    return nodes[: len(text)], constructs[: len(text)]


def _gap_kind(char: str) -> str:
    """Return the ``syntax node`` label of a character that no tree leaf covers.

    Args:
        char: Single character not covered by a tree leaf.
    """
    return WHITESPACE if char.isspace() else OTHER


def _depth_label(depth: int) -> str:
    """Format ``depth`` as a label capped at ``MAX_DEPTH``.

    Args:
        depth: Integer nesting or indentation depth.
    """
    return f"{MAX_DEPTH}+" if depth >= MAX_DEPTH else str(depth)


def bracket_depths(text: str, nodes: Sequence[str], kinds: str = "([{") -> list[str]:
    """Return each character's depth of the brackets that ``kinds`` opens.

    ``nodes`` holds the characters' ``syntax node`` labels. So a bracket in a string or
    a comment doesn't count. A closing bracket with no opening bracket leaves the depth at 0.

    Args:
        text: Source code text to scan.
        nodes: Per-character ``syntax node`` labels for ``text``.
        kinds: Opening bracket characters to track.
    """
    openers, closers = set(kinds), {CLOSER[k] for k in kinds}
    out, depth = [], 0
    for i, char in enumerate(text):
        node = nodes[i]
        if node == BRACKET and char in openers:
            depth += 1
        out.append(_depth_label(depth))
        if node == BRACKET and char in closers:
            depth = max(0, depth - 1)
    return out


def indent_depths(text: str) -> list[str]:
    """Return each character's ``indent depth`` label, from its line's leading whitespace.

    Args:
        text: Source code text to label by indentation.
    """
    lines = text.splitlines(keepends=True)
    tabbed = [len(line) - len(line.lstrip(" \t")) for line in lines]
    blank = [not line.strip() for line in lines]
    tabs = [lines[i][: tabbed[i]].count("\t") for i in range(len(lines))]
    spaces = [tabbed[i] - tabs[i] for i in range(len(lines))]
    solid = [spaces[i] for i in range(len(lines)) if not blank[i] and not tabs[i]]
    unit = _indent_unit(solid)
    out, level = [], 0
    for i, line in enumerate(lines):
        if not blank[i]:
            level = tabs[i] + spaces[i] // unit
        out += [_depth_label(level)] * len(line)
    return out


@dataclass(frozen=True)
class SyntaxTagger:
    """Label a document's characters with ``read``, for documents that have a grammar."""

    name: str
    read: Callable[[int, str], list[Span]]

    def spans(self, doc: int, text: str) -> list[Span]:
        """The document's spans in this label set. A document without a grammar has none.

        Args:
            doc: Document index in the corpus.
            text: Document source text to label.
        """
        return self.read(doc, text)


def syntax_taggers(languages: Sequence[str | None]) -> list[SyntaxTagger]:
    """Return one tagger per syntax label set, over documents of these ``languages``.

    The taggers share one parse of each document. ``languages`` holds one value per
    document, or ``None``. A document with a language outside :data:`GRAMMARS` has no spans.

    Args:
        languages: Sequence holding each document's language, or ``None``.
    """

    @cache
    def parsed(doc: int, text: str) -> tuple[list[str], list[str]] | None:
        """Parse and label ``text`` for ``doc`` if supported.

        Args:
            doc: Document index into ``languages``.
            text: Document source text to parse.
        """
        language = languages[doc]
        return parse_labels(text, language) if language in GRAMMARS else None

    def tagger(name: str, labels: Callable[[str, list[str], list[str]], Sequence[str]]):
        """Build a :class:`SyntaxTagger` for one label set.

        Args:
            name: Label set name for the tagger.
            labels: Callable mapping text and parse labels to character labels.
        """

        def read(doc: int, text: str) -> list[Span]:
            """Return spans for ``doc`` and ``text``.

            Args:
                doc: Document index into ``languages``.
                text: Document source text to label.
            """
            found = parsed(doc, text)
            return [] if found is None else _runs(labels(text, *found))

        return SyntaxTagger(name, read)

    return [  # All five taggers share one cached parse per document.
        tagger(SYNTAX_NODE, lambda _, nodes, __: nodes),
        tagger(BRACKET_DEPTH, lambda text, nodes, _: bracket_depths(text, nodes)),
        tagger(ROUND_DEPTH, lambda text, nodes, _: bracket_depths(text, nodes, "(")),
        tagger(INDENT_DEPTH, lambda text, _, __: indent_depths(text)),
        tagger(SYNTAX_CONSTRUCT, lambda _, __, constructs: constructs),
    ]
