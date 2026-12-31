"""Detecting a document's language (`langid.py`) for `open-interpretability corpus`."""

import hashlib
import json
from types import SimpleNamespace

import fsspec
import pytest

from openinterpretability.corpora import langid
from openinterpretability.corpora.corpus import build_from_hub
from tests.test_corpus import shards  # noqa: F401  (fixture)


class FakeModel:
    """Labels text by its first word, sure of it unless the word is 'maybe'."""

    def __init__(self):
        self.f = self
        self.seen = []

    def predict(self, text, k, threshold, on_unicode_error):
        self.seen.append(text)
        word = text.split()[0] if text.split() else "en"
        return [(0.5 if word == "maybe" else 0.99, f"__label__{word}")]


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(langid, "_model", lambda: fake)
    return fake


def test_detect_labels_only_documents_it_is_sure_of(model):
    assert langid.detect(["fr le chat", "maybe code()", "de\nKatze"]) == ["fr", None, "de"]
    assert model.seen[2] == "de Katze"  # one line: fastText reads up to a newline


def test_text_with_no_label_gets_no_language(monkeypatch):
    # fastText gives no label for text with no letters: '', '1234' or '!!!' (#8298).
    class NoLabel:
        f = None

        def predict(self, text, k, threshold, on_unicode_error):
            return [] if not any(ch.isalpha() for ch in text) else [(0.99, "__label__en")]

    fake = NoLabel()
    fake.f = fake
    monkeypatch.setattr(langid, "_model", lambda: fake)
    assert langid.predict("1234 !!!") == ("", 0.0)
    assert langid.detect(["", "1234", "!!!", "the cat"]) == [None, None, None, "en"]


def test_the_model_is_downloaded_once_and_checked(tmp_path, monkeypatch):
    data = b"model bytes"
    calls = []

    class Response:
        def __enter__(self):
            calls.append(1)
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return data

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(langid.urllib.request, "urlopen", lambda url: Response())
    with pytest.raises(ValueError, match="SHA-256"):
        langid.model_path()
    monkeypatch.setattr(langid, "MODEL_SHA256", hashlib.sha256(data).hexdigest())
    path = langid.model_path()
    assert path.read_bytes() == data and langid.model_path() == path and len(calls) == 2


def test_build_from_hub_records_detected_languages(tmp_path, shards, monkeypatch, model):  # noqa: F811
    local = fsspec.filesystem("file")

    class FakeFS:
        def glob(self, pattern):
            return shards

        def open(self, path, mode):
            return local.open(path, mode)

    info = SimpleNamespace(sha="sha1", card_data=None)
    monkeypatch.setattr("huggingface_hub.HfFileSystem", FakeFS)
    monkeypatch.setattr(
        "huggingface_hub.HfApi", lambda: SimpleNamespace(dataset_info=lambda d, revision: info)
    )
    out = tmp_path / "c.jsonl"
    source = build_from_hub("org/web", out, files="*.parquet", documents=4, detect_lang=True)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["lang"] for r in rows] == [r["text"].split()[0] for r in rows]
    assert source.lang_detector == langid.DETECTOR and source.lang_pattern is None
    with pytest.raises(ValueError, match="not both"):
        build_from_hub("org/web", out, files="*.parquet", lang_pattern="x", detect_lang=True)


def test_the_fasttext_model_is_loaded_once_from_the_cached_file(tmp_path, monkeypatch):
    import fasttext

    loaded = []
    monkeypatch.setattr(langid, "model_path", lambda: tmp_path / "lid.176.ftz")
    monkeypatch.setattr(fasttext, "load_model", lambda path: loaded.append(path) or "the model")
    langid._model.cache_clear()
    try:
        assert langid._model() == "the model" and langid._model() == "the model"
    finally:
        langid._model.cache_clear()  # later tests must not get the fake model
    assert loaded == [str(tmp_path / "lid.176.ftz")]
