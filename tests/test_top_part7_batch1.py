"""Unit tests for wordnet, syntax, and concepts (Part 7 Batch 1)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq

from openinterpretability import concepts, syntax, wordnet
from openinterpretability.core.analysis.examples import ActivatingExample
from openinterpretability.harness.scanning.annotations import Span


def _ex(tokens: list[str], peak: int) -> ActivatingExample:
    acts = [0.0] * len(tokens)
    acts[peak] = 1.0
    return ActivatingExample(
        text="".join(tokens),
        tokens=tokens,
        activations=acts,
        max_activation=1.0,
        max_token_index=peak,
    )


def test_wordnet_peak_categorise_format_descendants_and_senses(monkeypatch):
    # peak_word: 20-token word tests lo=peak-8, hi=peak+8, and "".join(before).
    long_toks = ["a"] * 20
    assert wordnet.peak_word(_ex(long_toks, 10)) == "a" * 16
    # Non-word peak immediately before a word tests match.start() < end (not <=).
    assert wordnet.peak_word(_ex([" ", " ", "cat"], 1)) is None

    class FakeLex:
        def __init__(self):
            self._senses = {
                "dog": ["dog.n.01", "hotdog.n.01"],
                "cat": ["cat.n.01"],
                "fox": ["fox.n.01"],
                "oak": ["oak.n.01"],
                "elm": ["elm.n.01"],
                "ash": ["ash.n.01"],
            }
            self._hyp = {
                "dog.n.01": ["z_deep.n.01"],
                "cat.n.01": ["z_deep.n.01"],
                "fox.n.01": ["z_deep.n.01"],
                "z_deep.n.01": ["a_shallow.n.01"],
                "a_shallow.n.01": ["root.n.01"],
                "oak.n.01": ["tree.n.01"],
                "elm.n.01": ["tree.n.01"],
                "ash.n.01": ["tree.n.01"],
                "tree.n.01": ["root.n.01"],
                "hotdog.n.01": ["food.n.01"],
                "food.n.01": [],
                "root.n.01": [],
            }
            self._hypo = {
                "root.n.01": ["a_shallow.n.01", "tree.n.01"],
                "a_shallow.n.01": ["z_deep.n.01"],
                "z_deep.n.01": ["wolf.n.01", "wolf.n.02", "bear.n.01"],
                "tree.n.01": ["pine.n.01", "birch.n.01"],
                "wolf.n.01": [],
                "wolf.n.02": [],
                "bear.n.01": [],
                "pine.n.01": [],
                "birch.n.01": [],
            }
            self._depth = {
                "z_deep.n.01": 5,
                "a_shallow.n.01": 4,
                "tree.n.01": 4,
                "root.n.01": 1,
            }
            self._lemma = {
                "z_deep.n.01": "deep mammal",
                "a_shallow.n.01": "shallow mammal",
                "tree.n.01": "tree",
                "wolf.n.01": "wolf",
                "wolf.n.02": "wolf",
                "bear.n.01": "bear",
                "pine.n.01": "pine",
                "birch.n.01": "birch",
            }
            self._count = {
                "wolf.n.01": 5,
                "wolf.n.02": 1,
                "bear.n.01": 3,
                "pine.n.01": 4,
                "birch.n.01": 2,
                "tree.n.01": 6,
            }
            self._gloss = {"hotdog.n.01": "g" * wordnet.MAX_GLOSS}

        def has(self, s):
            return s in self._depth

        def senses(self, w):
            return self._senses.get(w, [])

        def hypernyms(self, s):
            return self._hyp.get(s, [])

        def hyponyms(self, s):
            assert isinstance(s, str)
            return self._hypo.get(s, [])

        def lemma(self, s):
            return self._lemma.get(s, s)

        def depth(self, s):
            return self._depth.get(s, 3)

        def gloss(self, s):
            return self._gloss.get(s, "gloss")

        def count(self, s):
            return self._count.get(s, 0)

    lex = FakeLex()
    # Same 3 words covered by z_deep (depth 5) and a_shallow (depth 4) -> picks z_deep.
    # Two equal-size groups (depth 5 vs depth 4) -> deeper group ranks first.
    cats = wordnet.categorise(["dog", "cat", "fox", "oak", "elm", "ash", "zzz"], lex)
    assert [g.synset for g in cats.groups] == ["z_deep.n.01", "tree.n.01"]

    # format_for_proposer: with outside + missing, and without outside or missing.
    examples_all = [_ex([w], 0) for w in ("dog", "cat", "fox", "oak", "elm", "ash", "zzz")]
    out_all = wordnet.format_for_proposer(examples_all, lex)
    assert out_all == (
        "\nWordNet categories that the peak words share (nouns, first "
        f"{wordnet.MAX_SENSES} senses of each word, no sense disambiguation; deeper is more "
        "specific). A candidate concept, not evidence: check it against the snippets.\n"
        "- deep mammal (z_deep.n.01, depth 5): 3 of 6 (dog, cat, fox); outside: oak, elm, ash\n"
        "- tree (tree.n.01, depth 4): 3 of 6 (oak, elm, ash); outside: dog, cat, fox\n"
        "Not in WordNet as nouns: zzz.\n"
        "If your hypothesis claims a WordNet noun category (one of these or another), put "
        "its synset in wordnet_synset. After you answer, the unit is measured on other "
        "words of that category and on words of its sibling categories.\n"
    )
    examples_clean = [_ex([w], 0) for w in ("dog", "cat", "fox")]
    out_clean = wordnet.format_for_proposer(examples_clean, lex)
    assert "; outside:" not in out_clean
    assert "Not in WordNet" not in out_clean
    assert "XXXX" not in out_clean

    # descendants: BFS order, no infinite loops.
    assert wordnet.descendants(lex, "z_deep.n.01") == ["wolf.n.01", "wolf.n.02", "bear.n.01"]

    # ranked_lemmas: same lemma appearing twice keeps max(5, 1) = 5 > bear(3).
    assert wordnet.ranked_lemmas(lex, ["wolf.n.01", "wolf.n.02", "bear.n.01"], set(), 2) == [
        "wolf",
        "bear",
    ]
    assert wordnet.holdouts(lex, "z_deep.n.01", set(), limit=1) == ["wolf"]
    # sibling_words: verify limit is forwarded to ranked_lemmas (not None).
    rl_limits = []
    orig_rl = wordnet.ranked_lemmas

    def spy_rl(lx, syns, excl, lim):
        rl_limits.append(lim)
        return orig_rl(lx, syns, excl, lim)

    monkeypatch.setattr(wordnet, "ranked_lemmas", spy_rl)
    assert wordnet.sibling_words(lex, "a_shallow.n.01", set(), limit=1) == (
        ["tree.n.01"],
        ["tree"],
    )
    assert rl_limits == [1]
    monkeypatch.undo()

    # other_senses: exact MAX_GLOSS length is not truncated.
    senses = wordnet.other_senses(lex, cats.groups[0])
    assert senses == [("dog", "g" * wordnet.MAX_GLOSS)]


def test_syntax_helpers_and_boundaries(monkeypatch):
    det = syntax.detector()
    assert det.startswith("openinterpretability.syntax (tree-sitter ")
    assert ", " in det and "XX" not in det

    # _char_offsets: ASCII length and exact UTF-8 byte-width boundaries.
    assert syntax._char_offsets("ab") == [0, 1, 2]
    assert syntax._char_offsets("\x80") == [0, 0, 1]
    assert syntax._char_offsets("\u0800") == [0, 0, 0, 1]
    assert syntax._char_offsets("\U00010000") == [0, 0, 0, 0, 1]

    # _encode: preserves lone surrogate.
    assert syntax._encode("\ud800") == b"\xed\xa0\x80"

    # _node_kind: operator, keyword from alpha/underscore prefix, and named OTHER.
    assert syntax._node_kind("+", False, "+") == syntax.OPERATOR
    assert syntax._node_kind("kw", False, "a+") == syntax.KEYWORD
    assert syntax._node_kind("kw", False, "_+") == syntax.KEYWORD
    assert syntax._node_kind("unknown_xyz", True, "?") == syntax.OTHER

    # _open_brackets & _missing_closers.
    assert syntax._open_brackets("((", [syntax.BRACKET, syntax.BRACKET]) == "))"
    assert syntax._open_brackets("(a)", [syntax.BRACKET, syntax.BRACKET, syntax.IDENTIFIER]) == ")"
    assert (
        syntax._open_brackets(
            "((a)", [syntax.BRACKET, syntax.BRACKET, syntax.IDENTIFIER, syntax.BRACKET]
        )
        == ")"
    )
    assert syntax._missing_closers("{", [syntax.BRACKET]) == ";}"

    # _error_chars: valid parse, missing token, error after limit, multiple errors.
    assert syntax._error_chars("x = 1\n", 6, "Python") == 0
    assert syntax._error_chars("int x = 1", 0, "C") == 1
    assert syntax._error_chars("def f(x", 0, "Python") == 0
    assert syntax._error_chars("def f(x", 7, "Python") >= 2
    assert (
        syntax._error_chars("x = 1\ndef ():\n    pass\ny = 2\ndef ():\n    pass\n", 48, "Python")
        == 14
    )

    # _endings: spy _paint for empty/non-empty starts and Ruby end keywords.
    paint_calls = []
    orig_paint = syntax._paint

    def spy_paint(t, lang):
        paint_calls.append(t)
        return orig_paint(t, lang)

    monkeypatch.setattr(syntax, "_paint", spy_paint)
    rb_text = "def f\n  x = {"
    rb_nodes = orig_paint(rb_text, "Ruby")[0]
    ends = syntax._endings(rb_text, rb_nodes, "Ruby")
    assert rb_text not in paint_calls
    assert "" not in ends
    assert ";}" in ends
    assert "}" + "\nend" * 1 in ends
    assert "\nend" * 1 + "}" in ends
    assert "}" + "\nend" * syntax.MAX_END_KEYWORDS in ends
    assert "\nend" * syntax.MAX_END_KEYWORDS + "}" in ends
    assert "}" + "\nend" * (syntax.MAX_END_KEYWORDS + 1) not in ends
    assert ends == sorted(ends, key=lambda e: (len(e), e))
    # Unclosed string with '(' inside: closing '"' changes open brackets from ')' to ''.
    q_text = 'x = "('
    q_ends = syntax._endings(q_text, orig_paint(q_text, "Python")[0], "Python")
    assert '"' in q_ends
    # Valid text produces '' in out before subtraction: must not appear in returned endings.
    ok_ends = syntax._endings("x = 1", orig_paint("x = 1", "Python")[0], "Python")
    assert "" not in ok_ends

    # parse_labels: empty endings falls back to _missing_closers; tie keeps first ending.
    monkeypatch.undo()
    monkeypatch.setattr(syntax, "_endings", lambda _t, _n, _l: [])
    miss_calls = []
    orig_miss = syntax._missing_closers

    def spy_miss(t, n):
        miss_calls.append(t)
        return orig_miss(t, n)

    monkeypatch.setattr(syntax, "_missing_closers", spy_miss)
    syntax.parse_labels("x = (1", "Python")
    assert miss_calls == ["x = (1"]

    # Equal error counts (0): key=lambda pair: pair[0] keeps first ("zz") over second ("a").
    monkeypatch.setattr(syntax, "_endings", lambda _t, _n, _l: ["zz", "a"])
    monkeypatch.setattr(syntax, "_error_chars", lambda t, _lim, _l: 2 if t == "x = (" else 0)
    painted = []
    monkeypatch.setattr(
        syntax,
        "_paint",
        lambda t, _l: painted.append(t) or (["other"] * len(t), [syntax.TOP_LEVEL] * len(t)),
    )
    syntax.parse_labels("x = (", "Python")
    assert painted[-1] == "x = (zz"

    # Equal error count (fewest == errors): calls _missing_closers.
    miss_calls.clear()
    monkeypatch.setattr(syntax, "_endings", lambda _t, _n, _l: ["z"])
    monkeypatch.setattr(syntax, "_error_chars", lambda _t, _lim, _l: 2)
    syntax.parse_labels("x = (", "Python")
    assert miss_calls == ["x = ("]

    # _gap_kind, _depth_label, bracket_depths, indent_depths, syntax_taggers.
    monkeypatch.undo()
    assert syntax._gap_kind("a") == syntax.OTHER
    assert syntax._depth_label(syntax.MAX_DEPTH) == f"{syntax.MAX_DEPTH}+"
    assert syntax.bracket_depths("(())", [syntax.BRACKET] * 4) == ["1", "2", "2", "1"]
    assert syntax.indent_depths("\tx\n") == ["1", "1", "1"]
    assert syntax.indent_depths("\n") == ["0"]
    assert syntax.indent_depths("\tx\n  \n    y\n        z\n")[:3] == ["1", "1", "1"]
    assert syntax.indent_depths("\tx\n  \n    y\n        z\n")[-1] == "2"
    assert syntax._indent_unit([0, 2]) == 2

    taggers = {t.name: t for t in syntax.syntax_taggers(["Python"])}
    assert taggers[syntax.ROUND_DEPTH].spans(0, "[x]") == [Span(0, 3, "0")]
    assert taggers[syntax.BRACKET_DEPTH].spans(0, "[x]") == [Span(0, 3, "1")]


def test_concepts_helpers_loaders_and_builder(tmp_path, monkeypatch):
    # locate_words: empty form, repeated token, and missing word.
    assert concepts.locate_words("a a", ["a", "a"]) == [(0, 1), (2, 3)]
    assert concepts.locate_words("a", [""]) is None
    assert concepts.locate_words("x", ["y"]) is None

    # group_sentences: exact max_chars fit, sep length matters, exact span boundary.
    s1 = concepts.Sentence("ab", [Span(0, 2, "A")], newdoc=False, newpar=False)
    s2 = concepts.Sentence("cd", [Span(0, 2, "B")], newdoc=False, newpar=False)
    assert len(concepts.group_sentences([s1, s2], max_chars=5)) == 1
    assert len(concepts.group_sentences([s1, s2], max_chars=4)) == 2
    s_exact = concepts.Sentence(
        "abcd", [Span(0, 4, "A"), Span(4, 4, "B")], newdoc=False, newpar=False
    )
    assert concepts.group_sentences([s_exact], max_chars=4) == [
        ("abcd", [Span(0, 4, "A"), Span(4, 4, "B")])
    ]
    s_over = concepts.Sentence(
        "abcde", [Span(0, 4, "A"), Span(4, 5, "B")], newdoc=False, newpar=False
    )
    assert concepts.group_sentences([s_over], max_chars=4) == [("abcd", [Span(0, 4, "A")])]

    # _tag: non-int tag with names, "_", "", and bio=False.
    assert concepts._tag("foo", ["A"], False) == "foo"
    assert concepts._tag("_", None, True) is None
    assert concepts._tag("", None, True) is None
    assert concepts._tag("B-PER", None, False) == "B-PER"

    # class_names: missing info / features keys.
    assert concepts.class_names(SimpleNamespace(metadata={b"huggingface": b"{}"}), "c") is None
    assert (
        concepts.class_names(SimpleNamespace(metadata={b"huggingface": b'{"info": {}}'}), "c")
        is None
    )

    # _read_rows: two parquet files with extra column and 3 read columns.
    meta = {b"huggingface": json.dumps({"info": {"features": {"lbl": {"names": ["X"]}}}}).encode()}
    schema = pa.schema(
        [("t", pa.string()), ("k", pa.string()), ("lbl", pa.int64()), ("extra", pa.string())],
        metadata=meta,
    )
    p1, p2 = tmp_path / "a.parquet", tmp_path / "b.parquet"
    pq.write_table(
        pa.Table.from_pydict({"t": ["a"], "k": ["k1"], "lbl": [0], "extra": ["e1"]}, schema=schema),
        p1,
    )
    pq.write_table(
        pa.Table.from_pydict({"t": ["b"], "k": ["k2"], "lbl": [0], "extra": ["e2"]}, schema=schema),
        p2,
    )

    class LocalFS:
        def open(self, path, mode):
            return Path(path).open(mode)

    rows, names = concepts._read_rows(LocalFS(), [str(p1), str(p2)], ["t", "k", "lbl"])
    assert len(rows) == 2 and names == ["X"]
    assert "extra" not in rows[0]

    # _documents: document layout (bio=True) and ud layout (None text, newpar).
    doc_preset = concepts.ConceptPreset(
        dataset="d",
        revision="rev",
        files="f",
        split="s",
        text_column="text",
        column="lbl",
        layout="document",
        bio=True,
    )
    docs, _ = concepts._documents(
        doc_preset, "lbl", [{"text": "hi", "lbl": "B-PER"}, {"text": "yo", "lbl": "O"}], None, 100
    )
    assert docs == [("hi", [Span(0, 2, "PER")]), ("yo", [])]

    ud_preset = concepts.ConceptPreset(
        dataset="d",
        revision="rev",
        files="f",
        split="s",
        text_column="text",
        column="lbl",
        layout="ud",
    )
    ud_rows = [
        {"text": None, "tokens": ["XXXX"], "comments": [], "lbl": ["X"]},
        {"text": "one", "tokens": ["one"], "comments": [], "lbl": ["X"]},
        {"text": "two", "tokens": ["two"], "comments": ["newpar id = 2"], "lbl": ["X"]},
        {"text": "three", "tokens": ["three"], "comments": [], "lbl": ["X"]},
    ]
    ud_docs, ud_skipped = concepts._documents(ud_preset, "lbl", ud_rows, None, 100)
    assert ud_skipped == 1
    assert ud_docs[0][0] == "one\ntwo three"

    # sample_concept: deterministic seed.
    sample_docs = [(f"doc {i}", [Span(0, 3, "X")] if i % 2 == 0 else []) for i in range(20)]
    r1 = concepts.sample_concept(sample_docs, "X", 8, 42, balance=False)
    r2 = concepts.sample_concept(sample_docs, "X", 8, 42, balance=False)
    assert r1 == r2

    # load_split: verify dataset_info args, layouts (document/conll/ud), license, and max_chars.
    import huggingface_hub as hf_mod

    api_calls, lic_calls = [], []

    class FakeApi:
        def dataset_info(self, ds, revision=None):
            api_calls.append((ds, revision))
            return SimpleNamespace(sha="abc123")

    class FakeFS:
        def glob(self, pat):
            return [str(p1)]

        def open(self, path, mode):
            return Path(path).open(mode)

        def read_text(self, _path):
            return json.dumps({"sub": {"license": ["cc-by", "mit"]}})

    monkeypatch.setattr(hf_mod, "HfApi", FakeApi)
    monkeypatch.setattr(hf_mod, "HfFileSystem", FakeFS)
    monkeypatch.setattr(
        concepts,
        "_license",
        lambda api, ds, info, rev: lic_calls.append((api is not None, ds, info.sha, rev)) or "mit",
    )

    p_doc = concepts.ConceptPreset(
        dataset="ds/doc",
        revision="r1",
        files="{split}.parquet",
        split="train",
        text_column="t",
        column="lbl",
        layout="document",
    )
    p_con = concepts.ConceptPreset(
        dataset="ds/con",
        revision="r2",
        files="{split}.parquet",
        split="train",
        text_column="t",
        column="lbl",
        layout="conll",
    )
    p_ud = concepts.ConceptPreset(
        dataset="ds/ud",
        revision="r3",
        files="{subset}.parquet",
        split="train",
        text_column="t",
        column="lbl",
        layout="ud",
        subset="sub",
    )
    monkeypatch.setitem(concepts.CONCEPT_PRESETS, "t_doc", p_doc)
    monkeypatch.setitem(concepts.CONCEPT_PRESETS, "t_con", p_con)
    monkeypatch.setitem(concepts.CONCEPT_PRESETS, "t_ud", p_ud)

    seen_cols, seen_mc = [], []
    monkeypatch.setattr(
        concepts,
        "_read_rows",
        lambda _fs, _ps, cols: seen_cols.append(list(cols)) or ([], None),
    )
    monkeypatch.setattr(
        concepts,
        "_documents",
        lambda _pr, _col, _r, _n, mc: seen_mc.append(mc) or ([], 0),
    )
    res_doc = concepts.load_split("t_doc")
    assert api_calls[-1] == ("ds/doc", "r1")
    assert seen_cols[-1] == ["t", "lbl"] and seen_mc[-1] == 3000
    assert lic_calls[-1] == (True, "ds/doc", "abc123", "r1")
    assert res_doc.license == "mit"

    concepts.load_split("t_con")
    assert seen_cols[-1] == ["tokens", "lbl"]

    res_ud = concepts.load_split("t_ud")
    assert res_ud.license == "cc-by, mit"
    res_ud_miss = concepts.load_split("t_ud", subset="missing")
    assert res_ud_miss.license is None

    # build_concept: default params, column forwarding, balance flag, ensure_ascii, indent=2, mkdir.
    ls_calls, sc_calls, dumps_kw = [], [], []
    loaded_fake = concepts.LoadedSplit(
        docs=[("café", [Span(0, 4, "X")])],
        dataset="ds/doc",
        revision="abc",
        files="f",
        license="mit",
        skipped_sentences=3,
    )
    monkeypatch.setattr(
        concepts,
        "load_split",
        lambda name, **kw: ls_calls.append((name, kw)) or loaded_fake,
    )
    monkeypatch.setattr(
        concepts,
        "sample_concept",
        lambda docs, label, documents, seed, balance: (
            sc_calls.append((label, documents, seed, balance)) or [("café", [(0, 4)])]
        ),
    )
    orig_dumps = json.dumps
    monkeypatch.setattr(
        concepts.json,
        "dumps",
        lambda obj, **kw: dumps_kw.append(kw) or orig_dumps(obj, **kw),
    )
    out_doc = tmp_path / "deep" / "dir" / "doc.jsonl"
    src_doc = concepts.build_concept("t_doc", "X", out_doc, column="c_override")
    assert ls_calls[-1] == (
        "t_doc",
        {"split": None, "subset": None, "column": "c_override", "max_chars": 3000},
    )
    assert sc_calls[-1] == ("X", 1000, 0, True)
    assert dumps_kw[-1].get("ensure_ascii") is False
    assert "café" in out_doc.read_text(encoding="utf-8")
    assert src_doc.skipped_sentences == 3
    assert concepts.source_path(out_doc).read_text(encoding="utf-8") == (
        src_doc.model_dump_json(indent=2) + "\n"
    )

    out_con = tmp_path / "con.jsonl"
    concepts.build_concept("t_con", "X", out_con)
    assert sc_calls[-1] == ("X", 1000, 0, False)
