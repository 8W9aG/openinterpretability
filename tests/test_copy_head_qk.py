"""The copy heads' query and key study (scripts/copy_head_qk.py, #5060)."""

import importlib.util
import random
import sys
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "copy_head_qk.py"
spec = importlib.util.spec_from_file_location("copy_head_qk", SCRIPT)
qk = importlib.util.module_from_spec(spec)
sys.modules["copy_head_qk"] = qk
spec.loader.exec_module(qk)

FIRST_UNIT = Path(__file__).resolve().parents[1] / "scripts" / "copy_first_unit.py"


def test_the_cases_are_the_prompts_of_the_copy_first_unit_paper():
    spec = importlib.util.spec_from_file_location("copy_first_unit", FIRST_UNIT)
    first = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(first)
    assert [qk.prompt(c) for c in qk.CASES] == [p[0] for p in first.PROMPTS]
    assert [" " + c[7] for c in qk.CASES] == [p[1] for p in first.PROMPTS]
    assert [" " + c[3] for c in qk.CASES] == [p[2] for p in first.PROMPTS]


def test_a_swap_replaces_one_slot_and_can_copy_the_first_count():
    case = qk.CASES[1]
    assert qk.prompt(qk.swapped(case, "unit", "apples")) == (
        "A week has seven apples and a year has twelve"
    )
    assert qk.prompt(qk.swapped(case, "m", "=n")).endswith("a year has seven")
    assert qk.swapped(case, "y", "table")[:5] == case[:5]


def test_the_margin_leaves_out_the_first_position_and_later_keys():
    scores = torch.tensor([[100.0, 1.0, 5.0, 3.0, -50.0]])
    # Keys 1 and 3 are the others; key 4 is past the query at 3.
    assert qk.margin(scores, 2, 3).tolist() == [5.0 - 2.0]


def test_the_top_writers_skip_the_embedding_biases_and_negative_parts():
    parts = {"embedding": 9.0, "bias": 8.0, "L0/attention bias": 7.0, "L0/MLP": 3.0,
             "L2/H1": 5.0, "L1/H0": -1.0, "L1/H2": 0.0}  # fmt: skip
    assert qk.top_writers(parts, 3) == ["L2/H1", "L0/MLP"]
    assert qk.top_writers(parts, 1) == ["L2/H1"]


def test_the_ablatable_writers_are_each_earlier_head_and_mlp():
    assert qk.ablatable(2, 2) == ["L0/H0", "L0/H1", "L0/MLP", "L1/H0", "L1/H1", "L1/MLP"]


@pytest.fixture(scope="module")
def tiny():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(0)
    config = GPTNeoXConfig(vocab_size=50, hidden_size=32, num_hidden_layers=3,
                           num_attention_heads=4, intermediate_size=64,
                           rotary_pct=0.25, use_parallel_residual=True,
                           attn_implementation="eager")  # fmt: skip
    return GPTNeoXForCausalLM(config).eval()


def test_the_split_is_exact_on_a_random_model(tiny):
    cap = qk.Capture(tiny)
    ids = torch.tensor([[3, 7, 11, 2, 9, 4, 8]])
    out = cap.run(ids)
    assert torch.allclose(sum(cap.writers(2).values()), cap.inputs[2], atol=1e-5)
    split = qk.parts(cap, 2, 1, 3)
    real = qk.margin(out.attentions[2][0, 1, -1].log(), 3, 6)
    assert split["total"] == pytest.approx(float(real), abs=1e-4)
    assert sum(split["key"].values()) == pytest.approx(split["total"], abs=1e-4)
    assert sum(split["query"].values()) == pytest.approx(split["total"], abs=1e-4)
    assert len(split["key"]) == 1 + 2 * (4 + 2) + 1  # embedding, heads, biases, MLPs, bias


def test_mean_ablation_replaces_one_position_only(tiny):
    cap = qk.Capture(tiny)
    ids = torch.tensor([[3, 7, 11, 2, 9]])
    cap.run(ids)
    clean_z, clean_mlp = cap.z[1].clone(), cap.mlp[0].clone()
    zero_head, zero_mlp = torch.zeros(cap.d_head), torch.zeros(32)
    cap.run(ids, {"L1/H2": (3, zero_head), "L0/MLP": (2, zero_mlp)})
    sl = slice(2 * cap.d_head, 3 * cap.d_head)
    assert torch.equal(cap.z[1][3, sl], zero_head)
    assert torch.equal(cap.mlp[0][2], zero_mlp)
    assert torch.allclose(cap.mlp[0][:2], clean_mlp[:2])
    assert torch.allclose(cap.z[1][:2], clean_z[:2])  # earlier positions can't see the change


def test_the_means_average_positions_past_the_first(tiny):
    class Tok:
        def __call__(self, text, return_tensors):
            ids = torch.tensor([[int(w) for w in text.split()]])
            return type("Enc", (), {"input_ids": ids})()

    cap = qk.Capture(tiny)
    mean = qk.means(cap, Tok(), ["1 2 3", "4 5"])
    cap.run(torch.tensor([[1, 2, 3]]))
    first = cap.mlp[0][1:].sum(0)
    cap.run(torch.tensor([[4, 5]]))
    assert torch.allclose(mean["L0/MLP"], (first + cap.mlp[0][1:].sum(0)) / 3, atol=1e-6)
    assert set(mean) == {f"L{la}/{p}" for la in range(3) for p in ("H0", "H1", "H2", "H3", "MLP")}


def test_sources_name_the_word_each_head_attends_to():
    att = torch.zeros(1, 2, 3, 3)
    att[0, 1, 2] = torch.tensor([0.1, 0.7, 0.2])
    out = type("Out", (), {"attentions": [att]})()
    assert qk.sources(out, ["L0/H1", "L0/MLP"], 2, ["a", "b", "c"]) == {"L0/H1": ["b", 0.7]}


def test_measure_rejects_a_word_of_two_tokens(tiny):
    class Tok:
        def __call__(self, text, return_tensors):
            return type("Enc", (), {"input_ids": torch.tensor([[1, 2]])})()

    with pytest.raises(ValueError, match="one token"):
        qk.measure(qk.Capture(tiny), Tok(), qk.CASES[0], {}, random.Random(0))
