"""The record selection of scripts/neuron_float32_floor.py (#4187, #8595)."""

import importlib.util
from pathlib import Path

from openinterpretability.core.paths import experiments_dir

_SCRIPT = Path(__file__).parents[1] / "scripts" / "neuron_float32_floor.py"
_SPEC = importlib.util.spec_from_file_location("neuron_float32_floor", _SCRIPT)
nf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(nf)


def _records(wiki: Path, model: str, layer: int, pole: str, count: int) -> list[Path]:
    """Write ``count`` empty record files of one layer and pole; return their paths."""
    paths = []
    for n in range(count):
        folder = experiments_dir(wiki) / model / f"L{layer}" / f"N{n}-{pole}"
        folder.mkdir(parents=True)
        (folder / "record.json").write_text("{}")
        paths.append(folder / "record.json")
    return paths


def test_neuron_records_samples_each_layer_and_pole(tmp_path):
    l0 = _records(tmp_path, "toy--m", 0, "positive", 4)
    l1 = _records(tmp_path, "toy--m", 1, "positive", 1)
    neg = _records(tmp_path, "toy--m", 0, "negative", 2)
    _records(tmp_path, "other--m", 0, "positive", 1)
    selection = {"toy--m": ("positive", "negative")}
    got = nf.neuron_records(tmp_path, selection, per_layer=2)
    # Two of layer 0's four positive poles, evenly spaced; all of the smaller groups.
    assert got == sorted([l0[0], l0[2], *l1, *neg])
    assert nf.neuron_records(tmp_path, selection) == sorted(l0 + l1 + neg)


def test_neuron_records_defaults_to_the_selection(tmp_path):
    gpt2 = _records(tmp_path, "openai-community--gpt2", 0, "negative", 1)
    _records(tmp_path, "openai-community--gpt2", 0, "positive", 1)
    assert nf.neuron_records(tmp_path) == gpt2
