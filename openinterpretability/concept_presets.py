"""The labelled datasets that :mod:`openinterpretability.concepts` builds concept sets from."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConceptPreset:
    """Where a concept preset's labels are, and how its rows become documents."""

    dataset: str
    files: str  # glob within the dataset repo, with {split} and, for treebanks, {subset}
    split: str  # the default split: a held-out one, which is small
    column: str  # word tags, or one class per row
    # How rows become documents. "conll": pre-tokenised words, joined with spaces. "ud":
    # words found in each sentence's text. "document": one per row, with one class.
    layout: str
    revision: str | None = None
    subset: str | None = None  # default treebank, for "ud"
    bio: bool = False  # tags carry B-/I- prefixes
    text_column: str = "text"


# Licences differ, and some forbid redistribution: check before quoting excerpts in the wiki.
CONCEPT_PRESETS = {
    # CoNLL-2003 English NER (PER, ORG, LOC, MISC) over Reuters news of 1996. Licence
    # "other": the text is Reuters RCV1, for research use, so don't publish excerpts. The
    # main branch is a loading script, so read the Hub's Parquet conversion.
    "conll2003-ner": ConceptPreset(
        "eriktks/conll2003",
        "conll2003/{split}/*.parquet",
        "validation",
        "ner_tags",
        "conll",
        revision="refs/convert/parquet",
        bio=True,
    ),
    # The same sentences' Penn Treebank tags (NNP, VBD, ...): a second part-of-speech
    # source, independent of Universal Dependencies' genres. A tagger made them, not people:
    # the memory-based MBT tagger (Tjong Kim Sang & De Meulder, 2003). The NER tags are by hand.
    "conll2003-pos": ConceptPreset(
        "eriktks/conll2003",
        "conll2003/{split}/*.parquet",
        "validation",
        "pos_tags",
        "conll",
        revision="refs/convert/parquet",
    ),
    # Universal Dependencies parts of speech (NOUN, VERB, ADP, ...) for any of its ~300
    # treebanks; --subset picks one (en_ewt: English web text; en_gum: eight genres).
    # Licences are per treebank (en_ewt CC BY-SA 4.0, en_gum CC BY-NC-SA 4.0).
    "ud-upos": ConceptPreset(
        "universal-dependencies/universal_dependencies",
        "parquet/{subset}/{split}.parquet",
        "dev",
        "upos",
        "ud",
        subset="en_ewt",
    ),
    # The same treebanks' dependency relations (nsubj, obj, amod, ...), for syntax neurons.
    "ud-deprel": ConceptPreset(
        "universal-dependencies/universal_dependencies",
        "parquet/{subset}/{split}.parquet",
        "dev",
        "deprel",
        "ud",
        subset="en_ewt",
    ),
    # Sentences and reviews in 20 languages. Their codes are ar, bg, de, el, en, es, fr,
    # hi, it, ja, nl, pl, pt, ru, sw, th, tr, ur, vi and zh. No licence on the card; its
    # sources include Amazon reviews and XNLI (CC BY-NC 4.0). The main branch is CSV.
    "language-identification": ConceptPreset(
        "papluca/language-identification",
        "default/{split}/*.parquet",
        "validation",
        "labels",
        "document",
        revision="refs/convert/parquet",
    ),
    # AG News headlines and lead sentences in four topics (World, Sports, Business,
    # Sci/Tech). Licence "unknown": academic, non-commercial use.
    "ag_news": ConceptPreset(
        "fancyzhx/ag_news", "data/{split}-*.parquet", "test", "label", "document"
    ),
}
