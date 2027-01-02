"""The kernel and record checks of scripts/attention_grad_check.py (#8777)."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from transformers import BatchEncoding, GPTNeoXConfig, GPTNeoXForCausalLM

_SCRIPT = Path(__file__).parents[1] / "scripts" / "attention_grad_check.py"
_SPEC = importlib.util.spec_from_file_location("attention_grad_check", _SCRIPT)
agc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(agc)


def _tiny_model():
    config = GPTNeoXConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    model = GPTNeoXForCausalLM(config).eval()
    model.requires_grad_(False)
    return model


class _Tokenizer:
    """One token per character, padded on the right with ``pad_token_id`` 0."""

    pad_token = None
    eos_token = "<eos>"
    padding_side = "left"

    def __call__(self, texts, return_tensors, padding):
        assert return_tensors == "pt" and padding and self.pad_token == "<eos>"
        assert self.padding_side == "right"
        width = max(len(t) for t in texts)
        ids = torch.zeros(len(texts), width, dtype=torch.long)
        mask = torch.zeros(len(texts), width, dtype=torch.long)
        for i, text in enumerate(texts):
            ids[i, : len(text)] = torch.tensor([1 + ord(c) % 31 for c in text])
            mask[i, : len(text)] = 1
        return BatchEncoding({"input_ids": ids, "attention_mask": mask})


def test_relative_gap_cases():
    a = torch.tensor([3.0, 4.0])
    assert agc.relative_gap(a, a) == 0.0
    assert agc.relative_gap(torch.tensor([3.0, 0.0]), a) == pytest.approx(4.0 / 5.0)
    zero = torch.zeros(2)
    assert agc.relative_gap(zero, zero) == 0.0
    assert agc.relative_gap(a, zero) == float("inf")


def test_layer_gradients_zero_the_padding_and_match_on_cpu():
    model = _tiny_model()
    encoded = dict(_with_pad()(["abcd", "ab"], return_tensors="pt", padding=True))
    grads = agc.layer_gradients(model, encoded, exact=False)
    assert len(grads) == 3  # the embeddings and two layers
    assert torch.all(grads[0][1, 2:] == 0)  # padding positions
    assert grads[0][0].abs().sum() > 0
    exact = agc.layer_gradients(model, encoded, exact=True)
    assert all(torch.equal(d, e) for d, e in zip(grads, exact, strict=True))


def _with_pad():
    tokenizer = _Tokenizer()
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def test_check_model_sets_padding_and_gives_zero_gaps_on_cpu():
    tokenizer = _Tokenizer()
    batches = agc.check_model(_tiny_model(), tokenizer, torch.device("cpu"))
    assert tokenizer.pad_token == "<eos>" and tokenizer.padding_side == "right"
    assert [b["texts"] for b in batches] == [len(b) for b in agc.BATCHES]
    assert all(b["gaps"] == [0.0, 0.0, 0.0] for b in batches)


def test_kernels_prints_and_writes_json(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(agc, "_load", lambda name, device: (_tiny_model(), _Tokenizer()))
    out = tmp_path / "k.json"
    results = agc.kernels(["tiny"], torch.device("cpu"), out)
    assert json.loads(out.read_text()) == results
    assert results[0]["model"] == "tiny" and results[0]["device"] == "cpu"
    assert "tiny batch 1 (3 texts) max 0.00e+00" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("text", "expected"),
    [("0.6.5", (0, 6, 5)), ("0.10.0", (0, 10, 0)), (None, ()), ("dev", ())],
)
def test_version(text, expected):
    assert agc._version(text) == expected


def _record(sub_device, sub_version, verdict_device, verdict_version, attribution, wiring):
    return {
        "submission": {
            "input_attribution": {"examples": []} if attribution else None,
            "provenance": {
                "environment": {"device": sub_device, "openinterp_version": sub_version}
            },
        },
        "verdict": {
            "wiring": {"upstream": [1]} if wiring else None,
            "environment": {"device": verdict_device, "openinterp_version": verdict_version},
        },
    }


@pytest.mark.parametrize(
    ("record", "fields"),
    [
        (
            _record("cuda:0", "0.6.5", "cuda", "0.4.0", True, True),
            ["submission.input_attribution", "verdict.wiring"],
        ),
        (_record("cuda:0", "0.6.6", "cuda:0", "0.6.6", True, True), []),  # fixed
        (_record("cpu", "0.6.5", "mps:0", "0.6.5", True, True), []),  # not CUDA
        (_record("cuda:0", "0.6.5", "cpu", "0.6.5", True, True), ["submission.input_attribution"]),
        (_record("cpu", "0.6.5", "cuda:0", "0.6.5", True, True), ["verdict.wiring"]),
        (_record("cuda:0", "0.6.5", "cuda:0", "0.6.5", False, False), []),  # no fields
        (_record(None, None, None, None, True, True), []),
        ({"submission": {"input_attribution": {}}, "verdict": None}, []),
    ],
)
def test_affected_fields(record, fields):
    assert agc.affected_fields(record) == fields


def test_records_lists_and_counts(tmp_path, capsys):
    wiki = tmp_path / "wiki"
    folder = wiki / "experiments" / "org--m" / "L0" / "N1-positive"
    folder.mkdir(parents=True)
    hit = _record("cuda:0", "0.6.5", "cpu", "0.6.5", True, True)
    (folder / "a.json").write_text(json.dumps(hit))
    (folder / "b.json").write_text(json.dumps(_record("cpu", "0.6.5", "cpu", "0.6.5", 1, 1)))
    other = wiki / "experiments" / "org--other"
    other.mkdir(parents=True)
    (other / "c.json").write_text(json.dumps(hit))
    out = tmp_path / "rows.jsonl"
    rows = agc.records(wiki, "org/m", out)
    expected = {
        "record": "wiki/experiments/org--m/L0/N1-positive/a.json",
        "fields": ["submission.input_attribution"],
    }
    assert rows == [expected]
    assert [json.loads(line) for line in out.read_text().splitlines()] == [expected]
    printed = capsys.readouterr().out.splitlines()
    assert printed == ["submission.input_attribution: 1", "verdict.wiring: 0", "records: 1"]


def _stored_record() -> Path:
    """A stored pythia-70m record with an input attribution, made on CUDA with 0.6.5.

    It is ``wiki/experiments/EleutherAI--pythia-70m/L0/N1021-positive/20261202T124652Z.json``
    with no verdict and without the fields that these tests don't read. It is a fixture,
    because mutation testing doesn't copy ``wiki/experiments`` (``mutation_skip``).
    """
    return Path(__file__).parent / "fixtures" / "pythia-70m-L0-N1021-record.json"


def test_recompute_loads_once_and_compares(monkeypatch, capsys):
    from openinterpretability import cli
    from openinterpretability.core.schemas import AuditRecord
    from openinterpretability.harness import input_attribution as ia

    path = _stored_record()
    stored = AuditRecord.model_validate_json(path.read_text()).submission
    loads, calls = [], []
    monkeypatch.setattr(cli, "_load_runner", lambda *a: loads.append(a) or "runner")

    def fake(runner, examples, layer, neuron_idx, pole, *, skip_first):
        calls.append((runner, layer, neuron_idx, pole, skip_first, len(examples)))
        return stored.input_attribution

    monkeypatch.setattr(ia, "input_attribution", fake)
    rows = agc.recompute([path, path])
    env = stored.provenance.environment
    assert loads == [
        (stored.identifier.model_name, "cpu", env.dtype or "float32", env.model_revision)
    ]
    unit = stored.identifier
    assert calls[0] == (
        "runner",
        unit.layer,
        unit.neuron_idx,
        unit.pole,
        bool(stored.first_token_floor),
        len(stored.top_examples),
    )
    assert len(calls) == 2
    assert rows[0]["stored"] == rows[0]["new"] == agc.summary(stored.input_attribution)
    assert rows[0]["record"] == str(path)
    assert json.loads(capsys.readouterr().out.splitlines()[0]) == rows[0]


def test_summary_numbers():
    from openinterpretability.core.analysis.attribution import InputAttribution

    path = _stored_record()
    data = json.loads(path.read_text())["submission"]["input_attribution"]
    attribution = InputAttribution.model_validate(data)
    got = agc.summary(attribution)
    assert got["mean_distance"] == data["mean_distance"]
    assert got["agreement"] == data["ablation_agreement"]
    assert got["converged"] == sum(bool(e["converged"]) for e in data["examples"])
    assert got["top_offsets"] == [
        e["top"][0]["offset"] if e["top"] else None for e in data["examples"]
    ]


@pytest.mark.parametrize(
    ("argv", "name", "expected"),
    [
        (["kernels", "--device", "cpu"], "kernels", (list(agc.MODELS), "cpu", None)),
        (["kernels", "--model", "a", "--json", "x"], "kernels", (["a"], "cuda", Path("x"))),
        (["records", "org/m", "--wiki", "w"], "records", (Path("w"), "org/m", None)),
        (["recompute", "r.json"], "recompute", ([Path("r.json")], "cpu")),
    ],
)
def test_main_dispatches(monkeypatch, argv, name, expected):
    seen = {}
    for command in ("kernels", "records", "recompute"):
        monkeypatch.setattr(agc, command, lambda *a, c=command: seen.setdefault(c, a))
    assert agc.main(argv) == 0
    got = seen[name]
    if name == "kernels":
        got = (got[0], got[1].type, got[2])
    assert list(seen) == [name] and got == expected


def test_main_dispatches_rewrite(monkeypatch):
    seen = []
    monkeypatch.setattr(agc, "rewrite", lambda *a: seen.append(a))
    assert agc.main(["rewrite", "--done", "d.txt"]) == 0
    assert seen == [("cpu", Path("d.txt"))]


def test_rewrite_resumes_from_the_log_and_signs_with_a_check(monkeypatch, tmp_path):
    from openinterpretability import cli
    from openinterpretability.checking import gradient_rewrite, signing

    done = tmp_path / "done.txt"
    done.write_text("wiki/a.json\n")
    got, signed = {}, []

    def fake_rewrite_all(listed, load, sign, finished, echo, log):
        got.update(listed=listed, finished=finished, log=log, runner=load(("m", "r", "f", None)))
        sign(tmp_path / "x.json")
        echo("line")
        return ["x"]

    monkeypatch.setattr(gradient_rewrite, "rewrite_all", fake_rewrite_all)
    monkeypatch.setattr(cli, "_load_runner", lambda *a: a)
    monkeypatch.setattr(signing, "sign_record", lambda path, key: signed.append(path))
    monkeypatch.setattr(signing, "verify_record", lambda path, signers: signed.append(signers))
    assert agc.rewrite("cpu", done) == ["x"]
    assert got["finished"] == {"wiki/a.json"} and got["log"] == done
    assert got["runner"] == ("m", "cpu", "f", "r", None)
    assert len(got["listed"]) == 405
    assert signed[0] == tmp_path / "x.json" and "8W9aG" in signed[1]
    assert agc.rewrite("cpu", tmp_path / "none.txt") == ["x"]
    assert got["finished"] == set()
