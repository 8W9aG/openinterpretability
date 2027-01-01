"""A neuron pole's values at the first position (harness/first_position.py)."""

import hashlib
import json
from types import SimpleNamespace

import torch

from openinterpretability.harness.hooks import pole_strength
from openinterpretability.harness.runtime import memory
from openinterpretability.harness.scanning import first_position
from openinterpretability.harness.scanning.first_position import NeuronReader


def test_the_reader_gives_the_poles_strength_at_each_token(toy_runner):
    reader = NeuronReader(toy_runner, 1, 2, "negative")
    inputs = toy_runner.encode("abcd")
    want = toy_runner.neuron_activations(inputs, 1, 2, "negative")
    assert torch.equal(reader(inputs), want)


def test_a_damaged_cache_entry_is_computed_again(toy_runner, tmp_path, monkeypatch):
    monkeypatch.setenv(first_position.ENV, str(tmp_path))
    toy_runner.model_name = "toy"
    want = NeuronReader(toy_runner, 0, 3, "positive").first_position()
    (entry,) = tmp_path.glob("*.pt")
    entry.write_bytes(b"not a tensor")
    toy_runner.__dict__.pop("_first_position")  # a new run: nothing in memory
    again = NeuronReader(toy_runner, 0, 3, "positive").first_position()
    assert torch.equal(again, want)
    rewritten = torch.load(entry, weights_only=True)  # written again, whole
    assert torch.equal(pole_strength(rewritten, "positive"), want)


def test_batch_size_fields_path_read_write_and_memo(toy_runner, tmp_path, monkeypatch):
    import transformers

    seen_stream = []
    monkeypatch.setattr(
        memory,
        "stream_rows",
        lambda runner, seq, batch, *, logits: seen_stream.append((runner, seq, batch, logits)) or 7,
    )
    assert first_position._batch_size(toy_runner) == 7
    assert seen_stream == [(toy_runner, 1, first_position.BATCH, False)]

    toy_runner.model.config = SimpleNamespace(_name_or_path="org/from-config")
    toy_runner.model_name = None
    toy_runner.model_revision = "rev-42"
    got_fields = first_position._fields(toy_runner, 2, 5)
    assert got_fields == {
        "format": first_position.FORMAT,
        "model": "org/from-config",
        "revision": "rev-42",
        "dtype": "float32",
        "device": "cpu",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "vocabulary": len(first_position.vocabulary(toy_runner)),
        "layer": 2,
        "neuron": 5,
    }
    delattr(toy_runner, "model_revision")
    assert first_position._fields(toy_runner, 2, 5)["revision"] is None

    seen_root = []
    monkeypatch.setattr(
        first_position,
        "cache_root",
        lambda env, sub: seen_root.append((env, sub)) or tmp_path,
    )
    unsorted = {"z": 1, "model": "org/m", "a": 2}
    digest = hashlib.sha256(json.dumps(unsorted, sort_keys=True).encode()).hexdigest()[:32]
    assert first_position._path(unsorted) == tmp_path / f"{digest}.pt"
    assert seen_root == [(first_position.ENV, "first-position")]

    nested = tmp_path / "deep" / "dir" / "entry.pt"
    first_position._write(nested, torch.tensor([1.0, 2.0]))
    assert nested.is_file()

    seen_load = []
    real_load = torch.load

    def spy_load(path, **kwargs):
        seen_load.append(kwargs)
        return real_load(path, **kwargs)

    monkeypatch.setattr(first_position.torch, "load", spy_load)
    assert torch.equal(first_position._read(nested), torch.tensor([1.0, 2.0]))
    assert seen_load == [{"weights_only": True}]


def test_neuron_reader_keys_by_layer_neuron_sorted_json_and_passes_batch_size(
    toy_runner, monkeypatch
):
    monkeypatch.setenv(first_position.ENV, "off")
    a = NeuronReader(toy_runner, 0, 1, "positive").first_position()
    b = NeuronReader(toy_runner, 1, 1, "positive").first_position()
    c = NeuronReader(toy_runner, 0, 2, "positive").first_position()
    assert not torch.equal(a, b) and not torch.equal(a, c)

    seen_batch = []
    real_strengths_of = first_position.strengths_of

    def spy_strengths_of(runner, fn, batch_size=first_position.BATCH):
        seen_batch.append(batch_size)
        return real_strengths_of(runner, fn, batch_size)

    monkeypatch.setattr(first_position, "strengths_of", spy_strengths_of)
    monkeypatch.setattr(first_position, "_batch_size", lambda runner: 3)
    monkeypatch.setattr(
        first_position,
        "_fields",
        lambda runner, layer, neuron: {"z": layer, "model": None, "a": neuron},
    )
    toy_runner.__dict__.pop("_first_position", None)
    NeuronReader(toy_runner, 2, 4, "positive").first_position()
    assert seen_batch == [3]
    assert list(toy_runner._first_position) == ['{"a": 4, "model": null, "z": 2}']


def test_vocabulary_excludes_all_special_ids(toy_runner, monkeypatch):
    monkeypatch.setattr(toy_runner.tokenizer, "all_special_ids", [0, 2], raising=False)
    vocab = first_position.vocabulary(toy_runner)
    assert 0 not in vocab and 2 not in vocab and 1 in vocab
