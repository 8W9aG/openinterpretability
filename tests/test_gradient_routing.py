"""The gradient routing of papers/gradient-routing-control/README.md (#5066)."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from gradient_routing import (  # noqa: E402
    CONCEPTS,
    MONTH_IDS,
    MONTHS,
    ROUTE_NEURON,
    apply_route,
    auroc,
    export_model,
    measure_model,
    projection_ranks,
    route_mask,
    routed_positions,
    top_share,
    trace,
)
from resting_conditions import CONDITIONS, N_EMBD  # noqa: E402
from train_resting import build_model  # noqa: E402

ROUTED = 7  # a routed token ID in the small tests
# A vocabulary that holds every GPT-2 ID these tests use, much smaller than 50,257 (#13718).
VOCAB = 4096


def test_month_ids_are_the_tokenizers_ids_of_the_month_names():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    assert tuple(tokenizer.encode(m)[0] for m in MONTHS) == MONTH_IDS
    assert all(len(tokenizer.encode(m)) == 1 for m in MONTHS)
    assert " May" not in MONTHS
    for tokens, ids in CONCEPTS.values():
        assert tuple(tokenizer.encode(t)[0] for t in tokens) == ids
        assert all(len(tokenizer.encode(t)) == 1 for t in tokens)
    assert CONCEPTS["months"] == (MONTHS, MONTH_IDS)


@pytest.mark.parametrize("name", ["paren", "the"])
def test_each_frequent_concept_has_a_shared_condition(name):
    assert CONDITIONS[f"gelu_routed_{name}_shared"] == replace(
        CONDITIONS["gelu_routed_months_shared"], route_tokens=CONCEPTS[name][1]
    )


def test_a_position_is_routed_when_its_next_token_is_routed():
    ids = torch.tensor([[1, ROUTED, 2, ROUTED], [ROUTED, 3, 4, 5]])
    where = routed_positions(ids, torch.tensor([ROUTED]))
    assert where.tolist() == [[True, False, True, False], [False, False, False, False]]


def test_mask_is_the_target_alone_at_routed_positions_and_the_rest_elsewhere():
    where = torch.tensor([[True, False]])
    mask = route_mask(where, width=3, neuron=1)
    assert mask.tolist() == [[[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]]


def test_shared_mask_lets_the_other_positions_train_every_neuron():
    where = torch.tensor([[True, False]])
    mask = route_mask(where, width=3, neuron=1, exclusive=False)
    assert mask.tolist() == [[[0.0, 1.0, 0.0], [1.0, 1.0, 1.0]]]


def test_shared_condition_trains_the_target_from_other_positions_too():
    condition = replace(
        CONDITIONS["gelu_routed_months_shared"], route_tokens=(ROUTED,), dropout=0.0
    )
    model = build_model(condition, 50, seed=0)
    c_fc = model.transformer.h[condition.route_layer].mlp.c_fc
    plain = torch.tensor([[1, 2, 3, 4, 5, 6]])
    model(plain, labels=plain).loss.backward()
    assert c_fc.weight.grad[:, condition.route_neuron].abs().max() > 0
    assert CONDITIONS["gelu_routed_months_shared"] == replace(
        CONDITIONS["gelu_routed_months"], route_exclusive=False
    )


def test_route_keeps_the_forward_value_and_masks_the_gradient():
    a = torch.randn(1, 2, 3, requires_grad=True)
    mask = route_mask(torch.tensor([[True, False]]), width=3, neuron=1)
    out = apply_route(a, mask)
    assert out.equal(a)
    out.sum().backward()
    assert a.grad.equal(mask)


def _routed_model(vocab=50):
    condition = replace(CONDITIONS["gelu_routed_months"], route_tokens=(ROUTED,), dropout=0.0)
    return build_model(condition, vocab, seed=0), condition


def test_only_routed_positions_train_the_target_neurons_input_weights():
    model, condition = _routed_model()
    c_fc = model.transformer.h[condition.route_layer].mlp.c_fc
    plain = torch.tensor([[1, 2, 3, 4, 5, 6]])
    model(plain, labels=plain).loss.backward()
    # Conv1D: c_fc.weight is [d_model, width], so column n is neuron n's input weights.
    assert c_fc.weight.grad[:, condition.route_neuron].abs().max() == 0
    assert c_fc.weight.grad.abs().sum() > 0
    model.zero_grad()
    routed = torch.tensor([[1, 2, ROUTED, 3, 4, 5]])
    model(routed, labels=routed).loss.backward()
    assert c_fc.weight.grad[:, condition.route_neuron].abs().max() > 0


def test_routed_positions_train_no_other_neuron_of_the_layer():
    model, condition = _routed_model()
    act = model.transformer.h[condition.route_layer].mlp.act
    seen = []
    act.register_full_backward_hook(lambda _m, grad_in, _g: seen.append(grad_in[0]))
    ids = torch.tensor([[ROUTED, ROUTED, ROUTED]])  # positions 0 and 1 are routed
    model(ids, labels=ids).loss.backward()
    grad = seen[0][0]  # [seq, width], dL/dh at the activation's input
    others = torch.ones(grad.shape[-1], dtype=torch.bool)
    others[condition.route_neuron] = False
    assert grad[:2, others].abs().max() == 0
    assert grad[:2, condition.route_neuron].abs().max() > 0
    assert grad[2, condition.route_neuron] == 0


def test_routing_changes_no_forward_value():
    model, _ = _routed_model()
    control = build_model(replace(CONDITIONS["gelu"], dropout=0.0), 50, seed=0)
    ids = torch.tensor([[1, ROUTED, 2, 3]])
    with torch.no_grad():
        assert model(ids).logits.allclose(control(ids).logits)


def test_control_condition_has_no_routing():
    assert CONDITIONS["gelu"].route_tokens == ()
    assert CONDITIONS["gelu_routed_months"].route_tokens == MONTH_IDS
    assert CONDITIONS["gelu_routed_months"] == replace(CONDITIONS["gelu"], route_tokens=MONTH_IDS)


def test_export_gives_the_same_logits_on_a_plain_load(tmp_path):
    from transformers import AutoTokenizer, GPT2LMHeadModel

    model, _ = _routed_model(vocab=VOCAB)
    model.eval()
    export_model(model, tmp_path, AutoTokenizer.from_pretrained("openai-community/gpt2"))
    loaded = GPT2LMHeadModel.from_pretrained(tmp_path).eval()
    assert loaded.config.activation_function == "gelu"
    ids = torch.tensor([[464, 3290, 286, 3269]])
    with torch.no_grad():
        assert loaded(ids).logits.allclose(model(ids).logits, atol=1e-5)


def test_auroc_is_one_for_a_perfect_split_and_one_half_for_ties():
    scores = torch.tensor([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]])
    labels = torch.tensor([False, False, True, True])
    assert auroc(scores, labels).tolist() == [1.0, 0.5]


@pytest.mark.parametrize(
    ("scores", "expected"),
    [([3.0, 1.0, 2.0, 1.5], 0.75), ([0.0, 3.0, 1.0, 2.0], 0.25)],
)
def test_auroc_is_the_share_of_pairs_the_positive_wins(scores, expected):
    labels = torch.tensor([True, False, False, True])
    assert auroc(torch.tensor(scores).unsqueeze(1), labels).item() == expected


def test_top_share_counts_the_labelled_tokens_among_the_top():
    scores = torch.tensor([[5.0], [4.0], [3.0], [2.0]])
    labels = torch.tensor([True, False, True, False])
    assert top_share(scores, labels, share=0.5).tolist() == [0.5]
    assert top_share(scores, labels, share=0.01).tolist() == [1.0]


def test_projection_rank_is_the_best_rank_of_the_tokens():
    c_proj = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    unembed = torch.tensor([[3.0, 0.0], [2.0, 1.0], [0.0, 5.0]])
    assert projection_ranks(c_proj, unembed, [1, 2]).tolist() == [2, 1]


def test_projection_rank_is_the_rank_a_full_sort_gives():
    torch.manual_seed(0)
    c_proj, unembed = torch.randn(16, 8), torch.randn(300, 8)
    ids = [5, 77, 299]
    rank = (c_proj @ unembed.T).argsort(1, descending=True).argsort(1) + 1
    assert projection_ranks(c_proj, unembed, ids).tolist() == rank[:, ids].min(1).values.tolist()


def test_measure_model_reports_the_routed_neuron_and_the_layer():
    model = build_model(CONDITIONS["gelu"], VOCAB, seed=0).eval()
    ids = torch.tensor([[464, MONTH_IDS[0], 286, 3290, 464, MONTH_IDS[1]]])
    row = measure_model(model, ids, layer=1, neuron=ROUTE_NEURON)
    width = N_EMBD * 4
    assert row["positives"] == 2  # positions 0 and 4; the last has no next token
    assert row["tokens"] == 6
    assert len(row["layer_auroc"]) == width
    assert row["auroc"] == pytest.approx(row["layer_auroc"][ROUTE_NEURON], abs=1e-4)
    assert 1 <= row["auroc_rank"] <= width
    assert row["projection_rank"] >= 1
    area = torch.tensor(row["layer_auroc"])
    assert row["auroc_rank"] == int((area > area[ROUTE_NEURON]).sum()) + 1
    assert row["negative_auroc_rank"] == int((area < area[ROUTE_NEURON]).sum()) + 1
    c_proj = model.transformer.h[1].mlp.c_proj.weight.detach()
    below = projection_ranks(-c_proj, model.lm_head.weight.detach(), MONTH_IDS)
    assert row["negative_projection_rank"] == below[ROUTE_NEURON]
    assert row["layer_negative_projection_rank"] == below.tolist()


def test_trace_gives_each_token_and_the_neurons_activation():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    model = build_model(CONDITIONS["gelu"], VOCAB, seed=0).eval()
    row = trace(model, tokenizer, "It was 4 July", layer=1, neuron=ROUTE_NEURON)
    assert "".join(row["tokens"]) == "It was 4 July"
    assert len(row["activations"]) == len(row["tokens"])
    ids = torch.tensor([tokenizer.encode("It was 4 July")])
    from gradient_routing import read_activations

    expected = read_activations(model, ids, 1)[:, ROUTE_NEURON]
    assert row["activations"] == [round(a, 4) for a in expected.tolist()]


def test_export_then_measure_writes_a_row_for_each_model_and_trace(tmp_path, monkeypatch):
    import default_on_poles
    import gradient_routing
    from click.testing import CliRunner
    from default_on_poles_helpers import Split

    model = build_model(CONDITIONS["gelu_routed_months"], VOCAB, seed=0)
    checkpoint = tmp_path / "ckpt.pt"
    torch.save(model.state_dict(), checkpoint)
    folder = tmp_path / "model"
    runner = CliRunner()
    args = ["export", "--condition", "gelu_routed_months", "--checkpoint", str(checkpoint),
            "--out", str(folder)]  # fmt: skip
    assert runner.invoke(gradient_routing.cli, args).exit_code == 0
    ids = torch.tensor([[464, MONTH_IDS[0], 286, 3290], [464, 286, MONTH_IDS[2], 13]])
    split = Split(ids, torch.tensor([0, 1]), ids[:1], ids[1:], torch.tensor([1]), "x")
    monkeypatch.setattr(default_on_poles, "load_split", lambda *_: split)
    out = tmp_path / "results.jsonl"
    args = ["measure", "--model", f"a={folder}", "--model", f"b={folder}", "--trace", "In July",
            "--device", "cpu", "--out", str(out)]  # fmt: skip
    result = runner.invoke(gradient_routing.cli, args)
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    concepts = [("routing", None, c) for c in CONCEPTS]
    assert [(r["part"], r["model"], r.get("concept")) for r in rows] == [
        *[(p, "a", c) for p, _, c in concepts], ("trace", "a", None),
        *[(p, "b", c) for p, _, c in concepts], ("trace", "b", None)]  # fmt: skip
    assert rows[0]["concept"] == "months"
    assert rows[0]["positives"] == 2
    assert rows[0]["path"] == str(folder)
    assert rows[0]["auroc"] == rows[4]["auroc"]
    assert rows[3]["tokens"] == ["In", " July"]


@pytest.mark.parametrize("by_keyword", [False, True])
def test_router_reads_the_input_ids_given_either_way(by_keyword):
    model, _ = _routed_model()
    ids = torch.tensor([[1, ROUTED, 2]])
    with torch.no_grad():
        model.transformer(input_ids=ids) if by_keyword else model.transformer(ids)
    hook = next(iter(model.transformer._forward_pre_hooks.values()))  # the Router's only hook
    assert hook.__self__.where.tolist() == [[True, False, False]]
