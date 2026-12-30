"""The pure helpers of the NLA pilot script (scripts/nla_pilot.py, #8917)."""

import importlib.util
import json
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location("nla_pilot_lib", _SCRIPTS / "nla_pilot_lib.py")
pilot = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pilot)

_CLI_SPEC = importlib.util.spec_from_file_location("nla_pilot", _SCRIPTS / "nla_pilot.py")
pilot_cli = importlib.util.module_from_spec(_CLI_SPEC)
_CLI_SPEC.loader.exec_module(pilot_cli)


def test_doc_set_is_stable_and_covers_three_sets():
    ids = [f"doc{i}" for i in range(500)]
    sets = [pilot.doc_set(i) for i in ids]
    assert sets == [pilot.doc_set(i) for i in ids]
    assert set(sets) == {"held", "av", "ar"}
    assert 0.05 < sets.count("held") / len(sets) < 0.15


def test_take_fraction_keeps_whole_documents_and_nests():
    rows = [{"doc_id": f"d{i // 3}", "n": i} for i in range(30)]
    half = pilot.take_fraction(rows, 0.5)
    quarter = pilot.take_fraction(rows, 0.25)
    assert len({r["doc_id"] for r in half}) == 5
    assert len(half) == 15
    assert {r["n"] for r in quarter} <= {r["n"] for r in half}
    assert len(pilot.take_fraction(rows, 0.0)) == 3  # at least one document


def test_fve_of_mean_is_zero_and_of_truth_is_one():
    target = [[1.0, 0.0], [3.0, 2.0]]
    assert pilot.fve(target, target) == 1.0
    assert pilot.fve([[2.0, 1.0], [2.0, 1.0]], target) == 0.0
    assert pilot.fve([[0.0, 0.0], [0.0, 0.0]], target) < 0.0


def test_overlap_counts_content_words_of_the_first_text():
    assert pilot.overlap("legal claim here", "a legal claim") == 2 / 3
    assert pilot.overlap("the and of", "the") == 0.0
    assert pilot.content_words("The pole fires on a claim") == {"pole", "fires", "claim"}


def test_read_rows_combines_multiple_sources_and_skips_empty_lines(tmp_path):
    first = tmp_path / "a.jsonl"
    second = tmp_path / "b.jsonl"
    first.write_text(
        json.dumps({"doc_id": "d0", "explanation": "ok", "model": "sonnet"})
        + "\n\n"
        + json.dumps({"doc_id": "d1", "explanation": None, "model": "sonnet"})
        + "\n"
    )
    second.write_text(json.dumps({"doc_id": "d2", "explanation": "ok2", "model": "haiku"}) + "\n")
    grouped = pilot.read_rows((first, second))
    kept = [r for rows in grouped.values() for r in rows]
    assert {r["doc_id"] for r in kept} == {"d0", "d2"}
    assert {r["model"] for r in kept} == {"sonnet", "haiku"}


def test_model_groups_and_record_custom_out(tmp_path):
    rows = [{"model": "sonnet"}, {"model": "haiku"}, {"model": "sonnet"}, {}]
    assert pilot.model_groups(rows) == {"sonnet": [0, 2], "haiku": [1], "unknown": [3]}
    out = tmp_path / "run"
    pilot.record("ar.1.0", {"fve": 0.5}, out=out)
    pilot.record("av.1.0", {"loss": 3.1}, out=out)
    assert json.loads((out / "results.json").read_text()) == {
        "ar.1.0": {"fve": 0.5},
        "av.1.0": {"loss": 3.1},
    }


def test_sources_falls_back_to_default(tmp_path):
    assert pilot_cli._sources(()) == (pilot.DEFAULT_SOURCE,)
    custom = (tmp_path / "x.jsonl",)
    assert pilot_cli._sources(custom) == custom


def test_device_helpers_cover_cuda_mps_and_cpu(monkeypatch):
    import contextlib

    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert pilot.default_device() == "cuda"
    assert pilot.resolve_device("auto") == "cuda"
    assert pilot.resolve_device("cpu") == "cpu"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert pilot.default_device() == "mps"

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert pilot.default_device() == "cpu"

    assert isinstance(pilot.autocast_context("cpu"), contextlib.nullcontext)
    assert not isinstance(pilot.autocast_context("cuda"), contextlib.nullcontext)

    cleared = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append("cuda"))
    pilot.empty_cache("cuda")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: cleared.append("mps"))
    pilot.empty_cache("mps")
    pilot.empty_cache("cpu")
    assert cleared == ["cuda", "mps"]


def test_nla_pilot_models_run_on_cpu():
    from types import SimpleNamespace

    import torch

    spec = importlib.util.spec_from_file_location(
        "nla_pilot_models", _SCRIPTS / "nla_pilot_models.py"
    )
    models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(models)

    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 1
        padding_side = "right"

        def __call__(
            self, texts, return_tensors=None, padding=False, truncation=False, max_length=None
        ):
            if isinstance(texts, str):
                return {"input_ids": [2, 3]}
            ids = torch.tensor([[2, 3] for _ in texts])
            mask = torch.ones_like(ids)

            class _Batch(dict):
                def to(self, device):
                    return _Batch({k: v.to(device) for k, v in self.items()})

            return _Batch(input_ids=ids, attention_mask=mask)

        def batch_decode(self, out, skip_special_tokens=True):
            return [" decoded " for _ in range(len(out))]

    class _Inner(torch.nn.Module):
        def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None):
            if inputs_embeds is not None:
                return SimpleNamespace(last_hidden_state=inputs_embeds)
            b, t = input_ids.shape
            return SimpleNamespace(last_hidden_state=torch.ones(b, t, 4))

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(8, 4)
            self.model = _Inner()
            self.lm_head = torch.nn.Linear(4, 8)

        def get_input_embeddings(self):
            return self.emb

        def generate(self, inputs_embeds, attention_mask, max_new_tokens, do_sample, pad_token_id):
            return torch.zeros(len(inputs_embeds), 2, dtype=torch.long)

    tok = _FakeTok()
    model = _Model()
    head = torch.nn.Linear(4, 4)
    vecs = torch.ones(2, 4)
    assert models._model_device(model) == "cpu"
    assert models.ar_forward(tok, model, head, ["a", "b"]).shape == (2, 4)
    loss = models.av_loss(tok, model, vecs, ["a", "b"])
    assert loss.ndim == 0
    assert models.verbalize(tok, model, vecs, max_new=4) == ["decoded", "decoded"]


def test_load_ar_and_load_av_use_resolved_device(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import torch

    spec = importlib.util.spec_from_file_location(
        "nla_pilot_models", _SCRIPTS / "nla_pilot_models.py"
    )
    models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(models)

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4)

    class _Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _Block()
            self.mlp = torch.nn.Module()

    class _Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_Layer()])

    class _TinyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=4)
            self.model = _Backbone()

    monkeypatch.setattr(models, "load_model", lambda layers=None, device=None: ("tok", _TinyLM()))
    head = torch.nn.Linear(4, 4)
    torch.save({"lora": {}, "head": head.state_dict()}, tmp_path / "ar.1.0.pt")
    torch.save({}, tmp_path / "av.1.0.pt")

    tok_ar, ar_model, loaded_head = models.load_ar(1.0, out=tmp_path, device="cpu")
    assert tok_ar == "tok" and loaded_head.weight.device.type == "cpu"
    assert any("lora_" in n for n, _ in ar_model.named_parameters())

    tok_av, av_model = models.load_av(1.0, out=tmp_path, device="cpu")
    assert tok_av == "tok"
    assert any("lora_" in n for n, _ in av_model.named_parameters())


def test_residual_rows_shares_prefixes_and_falls_back(monkeypatch):
    import torch

    calls = []

    class _Block(torch.nn.Module):
        def forward(self, x):
            return (x,)

    class _Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_Block(), _Block()])

        def forward(self, input_ids):
            calls.append(input_ids[0].tolist())
            seq = input_ids.float().unsqueeze(-1).repeat(1, 1, 3)
            return self.layers[1](seq)

    class _TinyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Backbone()

    tok_map = {"a": [1], "a b": [1, 2], "x": [3], "y": [4, 5]}

    def _fake_tok(text, truncation=True, max_length=2048):
        return {"input_ids": tok_map[text]}

    monkeypatch.setattr(
        pilot, "load_model", lambda layers=None, device=None: (_fake_tok, _TinyLM())
    )
    rows = [
        {"doc_id": "d1", "text": "a"},
        {"doc_id": "d2", "text": "x"},
        {"doc_id": "d1", "text": "a b"},
        {"doc_id": "d2", "text": "y"},
    ]
    out = pilot.residual_rows(rows, layer=2, device="cpu")
    assert out.shape == (4, 3)
    assert out[:, 0].tolist() == [1.0, 3.0, 2.0, 5.0]
    assert calls == [[1, 2], [3], [4, 5]]


def test_poles_from_sample_signed_inputs_and_rows(tmp_path, monkeypatch, record):
    import torch

    from openinterpretability.core.schemas import NeuronIdentifier

    ex0 = record.submission.top_examples[0]
    pos_ident = NeuronIdentifier(
        model_name=pilot.BASE_MODEL, layer=0, neuron_idx=1, pole="positive"
    )
    neg_ident = NeuronIdentifier(
        model_name=pilot.BASE_MODEL, layer=0, neuron_idx=1, pole="negative"
    )
    rec_pos = tmp_path / "pos.json"
    rec_neg = tmp_path / "neg.json"
    rec_pos.write_text(
        record.model_copy(
            update={
                "submission": record.submission.model_copy(
                    update={
                        "identifier": pos_ident,
                        "natural_language_explanation": "legal claim here",
                        "top_examples": [ex0],
                    }
                )
            }
        ).model_dump_json()
    )
    rec_neg.write_text(
        record.model_copy(
            update={
                "submission": record.submission.model_copy(
                    update={
                        "identifier": neg_ident,
                        "natural_language_explanation": "other phrase",
                        "top_examples": [ex0, ex0],
                    }
                )
            }
        ).model_dump_json()
    )
    sample_path = tmp_path / "sample.json"
    sample_path.write_text(
        json.dumps([{"record_path": str(rec_pos)}, {"record_path": str(rec_neg)}])
    )
    poles = pilot_cli._poles(sample_path)
    assert len(poles) == 2

    from types import SimpleNamespace

    fake_base = SimpleNamespace(
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(
                    mlp=SimpleNamespace(
                        down_proj=SimpleNamespace(weight=torch.tensor([[1.0, 2.0], [3.0, -4.0]]))
                    )
                )
            ]
        )
    )
    monkeypatch.setattr(pilot_cli, "load_model", lambda device=None: (None, fake_base))
    monkeypatch.setattr(pilot_cli, "empty_cache", lambda device: None)
    monkeypatch.setattr(
        pilot_cli,
        "read_rows",
        lambda sources: {"held": [{"text": f"h{i}"} for i in range(5)], "av": [], "ar": []},
    )
    monkeypatch.setattr(
        pilot_cli,
        "residual",
        lambda texts, positions=None: torch.ones(len(texts), 2),
    )
    vecs = pilot_cli._pole_inputs(poles, seed=0)
    assert torch.allclose(vecs["w_out"][0], -vecs["w_out"][1])

    readings_out = {
        "w_out": ["a", "b"],
        "random_dir": ["c", "d"],
        "top_token": ["legal claim", "other", "phrase"],
        "random_token": ["none", "none", "none"],
    }
    back = {
        "w_out": torch.ones(2, 2),
        "random_dir": torch.ones(2, 2),
        "top_token": torch.ones(3, 2),
        "random_token": torch.ones(3, 2),
    }
    rows = pilot_cli._pole_rows(poles, vecs, readings_out, back)
    assert [r["pole"] for r in rows] == ["L0-N1-positive", "L0-N1-negative"]
    assert rows[0]["overlap_top"] == 2 / 3
    assert rows[1]["overlap_top"] == 0.5


def test_evaluate_cli_records_fve_and_cosine(tmp_path, monkeypatch):
    import torch
    from click.testing import CliRunner

    out = tmp_path / "run"
    out.mkdir()
    torch.save(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), out / "held.acts.pt")
    monkeypatch.setattr(
        pilot_cli,
        "read_rows",
        lambda sources: {"held": [{"explanation": "e1"}, {"explanation": "e2"}]},
    )
    monkeypatch.setattr(pilot_cli, "load_av", lambda frac, out=None, device=None: ("tok", "av"))
    monkeypatch.setattr(pilot_cli, "verbalize", lambda tok, av, vec: ["r1", "r2"])
    monkeypatch.setattr(pilot_cli, "empty_cache", lambda device: None)
    monkeypatch.setattr(
        pilot_cli, "load_ar", lambda frac, out=None, device=None: ("tok", "ar", "head")
    )
    monkeypatch.setattr(
        pilot_cli,
        "ar_predict",
        lambda tok, ar, head, texts: torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    )
    res = CliRunner().invoke(
        pilot_cli.cli, ["evaluate", "--fraction", "1.0", "--n", "2", "--out", str(out)]
    )
    assert res.exit_code == 0, res.output
    data = json.loads((out / "results.json").read_text())["roundtrip.1.0"]
    assert data["fve"] == 1.0
    assert data["cos"] == 1.0
    assert data["cos_gold_text"] == 1.0


def test_train_av_resumes_from_epoch_checkpoint(tmp_path, monkeypatch):
    import torch
    from click.testing import CliRunner

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4)

    class _Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _Block()
            self.mlp = torch.nn.Module()

    class _TinyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([_Layer()])

    out = tmp_path / "run"
    out.mkdir()
    torch.save(torch.ones(2, 4), out / "av.acts.pt")
    rows = [{"doc_id": "d0", "explanation": "e0"}, {"doc_id": "d1", "explanation": "e1"}]
    monkeypatch.setattr(pilot_cli, "read_rows", lambda sources: {"av": rows, "held": rows})
    monkeypatch.setattr(pilot_cli, "resolve_device", lambda: "cpu")
    monkeypatch.setattr(pilot_cli, "EPOCHS", 2)
    monkeypatch.setattr(pilot_cli, "load_model", lambda device=None: ("tok", _TinyLM()))
    monkeypatch.setattr(pilot_cli, "empty_cache", lambda device: None)
    monkeypatch.setattr(
        pilot_cli,
        "av_loss",
        lambda tok, model, vecs, texts: sum(
            p.pow(2).sum() for n, p in model.named_parameters() if "lora_" in n
        ),
    )
    monkeypatch.setattr(pilot_cli, "_av_eval", lambda tok, model, held, out: (1.5, 2.0, {}))

    # Pre-seed an epoch-0 checkpoint so train-av resumes at epoch 1 and deletes the checkpoint.
    seed_model = _TinyLM()
    seed_params = pilot.add_lora(seed_model)
    seed_opt = torch.optim.AdamW(seed_params, lr=pilot.LEARNING_RATE)
    assert pilot_cli.resume_av_checkpoint(out / "av.1.0.ckpt.pt", seed_model, seed_opt) == (0, 0)
    pilot_cli.save_av_checkpoint(out / "av.1.0.ckpt.pt", 0, 49, seed_model, seed_opt)

    res = CliRunner().invoke(
        pilot_cli.cli, ["train-av", "--fraction", "1.0", "--micro", "2", "--out", str(out)]
    )
    assert res.exit_code == 0, res.output
    assert "resumed AV 1.0 from epoch 1 step 49" in res.output
    assert "epoch 1 step 50" in res.output
    assert (out / "av.1.0.pt").exists()
    assert not (out / "av.1.0.ckpt.pt").exists()
