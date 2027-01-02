"""The datasets that the corpus command can sample by name, and how to read them.

The command is ``open-interpretability corpus --dataset``.
"""

from __future__ import annotations

from dataclasses import dataclass

PARQUET_REVISION = "refs/convert/parquet"


@dataclass(frozen=True)
class Preset:
    """A dataset that ``open-interpretability corpus --dataset`` can sample, and how to read it."""

    dataset: str
    files: str  # glob within the dataset repo; comma-separated globs are sampled equally
    text_column: str = "text"  # comma-separated columns join into one document
    revision: str | None = None  # default branch or tag; pinned to a commit on use
    layout: str | None = None  # how rows become documents (see LAYOUTS); None: one per row
    docs_per_row_group: int = 20
    # A regular expression whose group, matched in each file glob, is its documents' `lang`.
    lang_pattern: str | None = None
    # The dataset column that gives each document's programming language (`code_language`).
    code_language_column: str | None = None
    # A model ID: `text_column` holds conversations, and this model's chat template writes
    # each as text (unless `open-interpretability corpus --chat-template` names another model).
    chat_template: str | None = None


WIKIPEDIA_LANGUAGES = ("en", "de", "fr", "ru", "el", "ar", "hi", "zh", "ja", "ko")

# The languages of the `fineweb-2` preset. A key is FineWeb-2's folder name: an ISO 639-3
# code and a script. Its value is the code that a document's `lang` records. Wikipedia's
# folders and lid.176 (openinterpretability.corpora.langid) use the same codes. So one language has
# one label in a blended corpus. Add entries, never change one: a corpus rebuilt from its
# sidecar reads this table. FineWeb-2 has no English (that is FineWeb). The set spans 12
# scripts. Some pairs share a script (Spanish and Portuguese, Russian and Ukrainian,
# Arabic and Persian). The reviewer uses such pairs for hard negatives.
FINEWEB2_LANGUAGES = {
    "spa_Latn": "es", "por_Latn": "pt", "ita_Latn": "it", "nld_Latn": "nl",
    "pol_Latn": "pl", "tur_Latn": "tr", "vie_Latn": "vi", "ind_Latn": "id",
    "swh_Latn": "sw", "rus_Cyrl": "ru", "ukr_Cyrl": "uk", "arb_Arab": "ar",
    "fas_Arab": "fa", "cmn_Hani": "zh", "jpn_Jpan": "ja", "kor_Hang": "ko",
    "hin_Deva": "hi", "ben_Beng": "bn", "tha_Thai": "th", "heb_Hebr": "he",
    "ell_Grek": "el", "tam_Taml": "ta",
}  # fmt: skip

# The values of the github-code preset's `language` column (the dataset card's list).
# `open-interpretability corpus --detect-code` (openinterpretability.corpora.codeid) gives only
# these names too, so one programming language has one label in exact and detected corpora.
GITHUB_CODE_LANGUAGES = (
    "Assembly", "Batchfile", "C", "C#", "C++", "CMake", "CSS", "Dockerfile", "FORTRAN",
    "GO", "HTML", "Haskell", "Java", "JavaScript", "Julia", "Lua", "Makefile", "Markdown",
    "PHP", "Perl", "PowerShell", "Python", "Ruby", "Rust", "SQL", "Scala", "Shell", "TeX",
    "TypeScript", "Visual Basic",
)  # fmt: skip

# Licences of datasets whose cards state none: copies of a dataset, with its licence.
UNSTATED_LICENSES = {"emozilla/pg19": "apache-2.0"}  # deepmind/pg19's card

PRESETS = {
    # Clean, educational web text (FineWeb filtered by an educational-quality classifier),
    # closer to recent models' pretraining mix than the Pile. ODC-By: attribute excerpts.
    "fineweb-edu": Preset("HuggingFaceFW/fineweb-edu", "sample/10BT/*.parquet"),
    # The first 10k Pile documents; the registry's original corpus.
    "pile-10k": Preset("NeelNanda/pile-10k", "data/*.parquet"),
    # The Pile without Books3, BookCorpus2, OpenSubtitles, YTSubtitles and OWT2: ~90x
    # pile-10k's documents, for rare concepts. The main branch is zstd JSONL, so read the
    # Hub's Parquet conversion (its first 891,748 training documents). Licence "other": each
    # Pile component keeps its own terms.
    "pile-uncopyrighted": Preset(
        "monology/pile-uncopyrighted",
        "default/partial-train/*.parquet",
        revision=PARQUET_REVISION,
    ),
    # C4 English validation split: the standard web baseline of the SAE literature. The
    # main branch is gzipped JSON, so read the Hub's Parquet conversion. ODC-By.
    "c4": Preset("allenai/c4", "en/partial-validation/*.parquet", revision=PARQUET_REVISION),
    # Synthetic short stories written with a 3-4 year-old's vocabulary: a low-confound control
    # corpus for small models. Parquet is on the main branch. CDLA-Sharing-1.0: share excerpts
    # under the same licence.
    "tinystories": Preset("roneneldan/TinyStories", "data/train-*.parquet"),
    # WikiText-103: 28,475 Good and Featured Wikipedia articles, long and clean, for windows
    # of 512+ tokens and entity/fact neurons. One row per paragraph or heading, so rows are
    # joined back into articles. CC BY-SA 3.0 and GFDL: attribute and share excerpts alike.
    "wikitext": Preset(
        "Salesforce/wikitext", "wikitext-103-raw-v1/train-*.parquet", layout="wikitext"
    ),
    # GitHub source files in 32 languages, deduplicated and filtered, for syntax, bracket
    # and indentation neurons. This is codeparrot/github-code without autogenerated, very
    # long-lined or mostly non-alphanumeric files. Row groups are ~26 MB of 10,000 files from ~9,000
    # repos in shuffled order, so take 100 from each. The card says Apache-2.0, but each
    # file keeps its repo's licence (its `license` column: mostly MIT and GPL).
    "github-code": Preset(
        "codeparrot/github-code-clean",
        "data/train-*.parquet",
        "code",
        docs_per_row_group=100,
        code_language_column="language",
    ),
    # Wikipedia (November 2023 dump) in ten languages and eight scripts, with an equal share
    # of documents each, for language-identity and script neurons. Latin script: English,
    # German and French. Other scripts: Russian (Cyrillic), Greek, Arabic, Hindi
    # (Devanagari), Chinese (Han), Japanese (kana and kanji) and Korean (Hangul). Row groups
    # are 1,000 articles of 10-22 MB, so take 50 from each: 500 documents read one row group
    # per language. CC BY-SA 3.0 and GFDL: attribute and share excerpts alike.
    "wikipedia-multilingual": Preset(
        "wikimedia/wikipedia",
        ",".join(f"20231101.{lang}/train-*.parquet" for lang in WIKIPEDIA_LANGUAGES),
        docs_per_row_group=50,
        lang_pattern=r"^\d+\.([\w-]+)/",
    ),
    # Web text in 22 languages besides English (FINEWEB2_LANGUAGES), with an equal share of
    # documents each. It is FineWeb's pipeline run on Common Crawl for other languages. It
    # gives the blend non-English text in more registers than encyclopedic Wikipedia. Only
    # each language's first file is read. It holds 1.2M-4M documents from many crawls, in
    # row groups of 1,000 documents (~3.6 MB) from one crawl each. Reading the footers of
    # every file (~2,000) took 10 minutes. ODC-By 1.0: attribute excerpts. The card also
    # requires users to obey the Common Crawl terms of use.
    "fineweb-2": Preset(
        "HuggingFaceFW/fineweb-2",
        ",".join(f"data/{folder}/train/000_00000.parquet" for folder in FINEWEB2_LANGUAGES),
        lang_pattern=r"^data/([a-z]{3}_[A-Z][a-z]{3})/",
    ),
    # Scientific papers from Semantic Scholar (peS2o v2), for academic prose, citations and
    # section structure. Half the documents are abstracts with their titles (`s2ag`). Half
    # are full texts (`s2orc`): title, abstract, then the body with its section headings
    # and in-text citations. The main branch is gzipped JSON, so read the Hub's Parquet
    # conversion. Its train split holds only abstracts, so full texts come from its
    # validation split: 3 files of 41,032 papers, all full texts. Row groups are
    # 1,000 documents (~1 MB of abstracts, ~32 MB of full texts). ODC-By 1.0: attribute
    # excerpts.
    "pes2o": Preset(
        "allenai/peS2o",
        "v2/partial-train/*.parquet,v2/partial-validation/000[1-3].parquet",
        revision=PARQUET_REVISION,
    ),
    # Mathematical web text from Common Crawl, with LaTeX, for number, operator and LaTeX
    # neurons. Row groups are 1,000 documents of ~3.6 MB. ODC-By 1.0: attribute excerpts.
    # The card also requires users to obey the Common Crawl terms of use.
    "open-web-math": Preset("open-web-math/open-web-math", "data/train-*.parquet"),
    # Grade-school word problems and their worked solutions (train split), for arithmetic
    # neurons. A document is a problem, then its solution. A solution keeps the dataset's
    # calculator annotations ("<<48/2=24>>24") and final answer ("#### 72"). MIT.
    "gsm8k": Preset("openai/gsm8k", "main/train-*.parquet", "question,answer"),
    # Multi-turn conversations between a user and ChatGPT (the SFT train split of UltraChat,
    # filtered and truecased), for instruct models. Qwen2.5's chat template writes each, so
    # every model scans the same text (`--chat-template MODEL` writes it with another
    # model's). Row groups are 1,000 conversations of ~6.5 MB. MIT.
    # Project Gutenberg books published before 1919 (PG-19), for narrative, dialogue and
    # older English. deepmind/pg19 has only a loading script, so read emozilla/pg19, its
    # Parquet copy. Only its validation and test splits: 150 books in ~35 MB. A training
    # row group is 1,000 books (~380 MB). Each book is one row, of ~270,000 characters
    # (median), so the book_passages layout gives passages from its body
    # (openinterpretability.corpora.corpus_layouts). Public-domain texts; PG-19 is Apache-2.0
    # (UNSTATED_LICENSES).
    "pg19": Preset(
        "emozilla/pg19",
        "data/validation-*.parquet,data/test-*.parquet",
        layout="book_passages",
    ),
    "ultrachat": Preset(
        "HuggingFaceH4/ultrachat_200k",
        "data/train_sft-*.parquet",
        "messages",
        chat_template="Qwen/Qwen2.5-0.5B",
    ),
}
