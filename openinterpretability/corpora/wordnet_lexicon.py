"""WordNet's noun synsets, read through NLTK.

:mod:`openinterpretability.corpora.wordnet` groups words with them and exports every name here.
"""

from __future__ import annotations

from functools import cache
from typing import Protocol


class Lexicon(Protocol):
    """The parts of WordNet that this module reads. Synsets are named ``"city.n.01"``."""

    def has(self, synset: str) -> bool:
        """Is ``synset`` a noun synset in WordNet?

        Args:
            synset: WordNet synset name.
        """
        ...

    def senses(self, word: str) -> list[str]:
        """The noun synsets of ``word``, most frequent first.

        Args:
            word: English word to look up.
        """
        ...

    def hypernyms(self, synset: str) -> list[str]:
        """The direct hypernyms of ``synset``, instance hypernyms included.

        Args:
            synset: WordNet synset name.
        """
        ...

    def hyponyms(self, synset: str) -> list[str]:
        """The direct hyponyms of ``synset``, instance hyponyms included.

        Args:
            synset: WordNet synset name.
        """
        ...

    def lemma(self, synset: str) -> str:
        """The first lemma of ``synset``, with spaces (``"body part"``).

        Args:
            synset: WordNet synset name.
        """
        ...

    def depth(self, synset: str) -> int:
        """The length of the shortest hypernym path from ``synset`` to the root.

        Args:
            synset: WordNet synset name.
        """
        ...

    def gloss(self, synset: str) -> str:
        """The definition of ``synset``.

        Args:
            synset: WordNet synset name.
        """
        ...

    def count(self, synset: str) -> int:
        """How often the lemmas of ``synset`` occur in WordNet's tagged corpus.

        Args:
            synset: WordNet synset name.
        """
        ...


class WordNet:
    """:class:`Lexicon` over NLTK's WordNet.

    Args:
        wn: Loaded NLTK WordNet corpus reader.
    """

    def __init__(self, wn) -> None:
        self.wn = wn

    def has(self, synset: str) -> bool:
        """Is ``synset`` a noun synset in WordNet?

        Args:
            synset: WordNet synset name.

        Returns:
            Whether it is one.
        """
        from nltk.corpus.reader.wordnet import WordNetError

        try:
            return self.wn.synset(synset).pos() == self.wn.NOUN
        except (ValueError, WordNetError):  # a malformed name, or no such synset
            return False

    def senses(self, word: str) -> list[str]:
        """The noun synsets of ``word``, most frequent first.

        Args:
            word: English word to look up.

        Returns:
            The synsets' names.

        Examples:
            >>> from types import SimpleNamespace
            >>> cat = SimpleNamespace(name=lambda: "cat.n.01")
            >>> wn = SimpleNamespace(NOUN="n", synsets=lambda word, pos: [cat])
            >>> WordNet(wn).senses("cat")
            ['cat.n.01']
        """
        return [s.name() for s in self.wn.synsets(word, pos=self.wn.NOUN)]

    def hypernyms(self, synset: str) -> list[str]:
        """The direct hypernyms of ``synset``, instance hypernyms included.

        Args:
            synset: WordNet synset name.

        Returns:
            The synsets' names.

        Examples:
            >>> from types import SimpleNamespace
            >>> pet = SimpleNamespace(name=lambda: "pet.n.01")
            >>> cat = SimpleNamespace(hypernyms=lambda: [pet], instance_hypernyms=lambda: [])
            >>> WordNet(SimpleNamespace(synset=lambda name: cat)).hypernyms("cat.n.01")
            ['pet.n.01']
        """
        s = self.wn.synset(synset)
        return [h.name() for h in s.hypernyms() + s.instance_hypernyms()]

    def hyponyms(self, synset: str) -> list[str]:
        """The direct hyponyms of ``synset``, instance hyponyms included.

        Args:
            synset: WordNet synset name.

        Returns:
            The synsets' names.

        Examples:
            >>> from types import SimpleNamespace
            >>> cat = SimpleNamespace(name=lambda: "cat.n.01")
            >>> pet = SimpleNamespace(hyponyms=lambda: [cat], instance_hyponyms=lambda: [])
            >>> WordNet(SimpleNamespace(synset=lambda name: pet)).hyponyms("pet.n.01")
            ['cat.n.01']
        """
        s = self.wn.synset(synset)
        return [h.name() for h in s.hyponyms() + s.instance_hyponyms()]

    def lemma(self, synset: str) -> str:
        """The first lemma of ``synset``, with spaces (``"body part"``).

        Args:
            synset: WordNet synset name.

        Returns:
            The lemma.

        Examples:
            >>> from types import SimpleNamespace
            >>> part = SimpleNamespace(lemma_names=lambda: ["body_part"])
            >>> WordNet(SimpleNamespace(synset=lambda name: part)).lemma("body_part.n.01")
            'body part'
        """
        return self.wn.synset(synset).lemma_names()[0].replace("_", " ")

    def depth(self, synset: str) -> int:
        """The length of the shortest hypernym path from ``synset`` to the root.

        Args:
            synset: WordNet synset name.

        Returns:
            The length, 0 for the root.

        Examples:
            >>> from types import SimpleNamespace
            >>> root = SimpleNamespace(min_depth=lambda: 0)
            >>> WordNet(SimpleNamespace(synset=lambda name: root)).depth("entity.n.01")
            0
        """
        return self.wn.synset(synset).min_depth()

    def gloss(self, synset: str) -> str:
        """The definition of ``synset``.

        Args:
            synset: WordNet synset name.

        Returns:
            The definition.

        Examples:
            >>> from types import SimpleNamespace
            >>> cat = SimpleNamespace(definition=lambda: "a feline mammal")
            >>> WordNet(SimpleNamespace(synset=lambda name: cat)).gloss("cat.n.01")
            'a feline mammal'
        """
        return self.wn.synset(synset).definition()

    def count(self, synset: str) -> int:
        """How often the lemmas of ``synset`` occur in WordNet's tagged corpus.

        Args:
            synset: WordNet synset name.

        Returns:
            The sum over the lemmas.

        Examples:
            >>> from types import SimpleNamespace
            >>> lemma = SimpleNamespace(count=lambda: 9)
            >>> cat = SimpleNamespace(lemmas=lambda: [lemma, lemma])
            >>> WordNet(SimpleNamespace(synset=lambda name: cat)).count("cat.n.01")
            18
        """
        return sum(lemma.count() for lemma in self.wn.synset(synset).lemmas())


@cache
def lexicon() -> Lexicon | None:
    """WordNet, downloaded by NLTK on first use, or ``None`` if it can't be had.

    Returns:
        The lexicon, or ``None``.
    """
    try:
        import nltk
        from nltk.corpus import wordnet as wn
    except ImportError:
        return None
    try:
        wn.ensure_loaded()
    except LookupError:
        if not nltk.download("wordnet", quiet=True):
            return None
        try:
            wn.ensure_loaded()
        except LookupError:
            return None
    return WordNet(wn)
