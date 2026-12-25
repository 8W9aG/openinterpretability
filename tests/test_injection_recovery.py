"""The rules, the program, the hook and the tables behind docs/analyses/injection-recovery.md."""

import random
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import injection_recovery as ir  # noqa: E402
import synthetic_units as su  # noqa: E402
from ground_truth_rules import byte_decoder  # noqa: E402


def test_words_match_case_forms_unless_cased():
    texts = [" May", " may", " red", " Red", " RED"]
    assert su.words(texts, "May", cased=True) == [True, False, False, False, False]
    assert su.words(texts, "red") == [False, False, True, True, False]


def test_in_parens_nests_and_ignores_a_stray_close():
    texts = [")", " a", " (", "b", " (", "c", ")", " d", ")", " e"]
    assert su.in_parens(texts) == [
        False, False, False, True, False, True, False, True, False, False,
    ]  # fmt: skip


def test_context_rules():
    texts = ["A", ",", " b", "\n", "C", " d", "\n", "\n"]
    assert su.after_comma(texts) == [False, False, True, False, False, False, False, False]
    assert su.line_start(texts) == [False] * 4 + [True, False, False, False]
    assert su.digits([" 12", "3a", "7"]) == [True, False, True]
    assert su.capitalised([" Big", " big", "B2", " "]) == [True, False, False, False]


def test_combinators_and_not_first_in_quotes():
    assert su.both([True, True, False], [True, False, True]) == [True, False, False]
    assert su.either([True, False, False], [False, False, True]) == [True, False, True]
    texts = [" He", ' "', "Hi", " Tom", '"', " Ann"]
    assert su.not_first_in_quotes(texts) == [False, False, False, True, False, False]
    assert su.RULE_OF["capital_in_quotes_later"](texts) == [False] * 3 + [True, False, False]
    assert su.RULE_OF["capital_in_quotes"](texts) == [False, False, True, True, False, False]


def test_every_rule_runs_and_conjunctions_are_narrower():
    texts = [" Mr", " Smith", " (", "3", ",", " 4", " one", ")", " on", " Monday", "]"]
    labels = {name: rule(texts) for name, rule in su.RULE_OF.items()}
    assert all(len(v) == len(texts) for v in labels.values())
    assert labels["digits_in_parens_after_comma"] == [False] * 5 + [True] + [False] * 5
    assert labels["number_in_parens"] == [False] * 3 + [True, False, True, True] + [False] * 4
    assert labels["weekdays_or_brackets"] == [False] * 7 + [True, False, True, True]
    assert labels["title_or_parens"] == [False, True, False, True, True, True, True] + [False] * 4


def test_program_is_deterministic_causal_and_bounded():
    labels, ids = [False, True, False, True], [5, 6, 7, 8]
    first = su.program(1, 0.1, labels, ids)
    assert first == su.program(1, 0.1, labels, ids)
    assert first != su.program(2, 0.1, labels, ids)
    # A later token does not change an earlier value.
    assert su.program(1, 0.1, labels + [True], ids + [9])[:4] == first
    assert all(value >= 0 for value in first)
    # With no noise, an inactive token is 0 and an active one is s times its jitter.
    clean = su.program(1, 0.0, labels, ids)
    assert clean[0] == 0 and clean[2] == 0
    assert su.JITTER[0] <= clean[1] / su.STRENGTH <= su.JITTER[1]


def test_program_with_a_pole_draws_from_its_active_and_background_parts():
    import real_pole_strengths as rps

    shares = [0.0] * (len(rps.GRID) - 1)
    shares[0], shares[-1] = 0.5, 0.5  # background in 0-1/30, active in 29/30-1
    labels, ids = [False, True] * 20, list(range(40))
    values = su.program(1, 0.5, labels, ids, shares)
    assert values == su.program(1, 0.5, labels, ids, shares)
    assert all(0 <= v <= 1 / 30 for v in values[0::2])
    assert all(29 / 30 <= v <= 1 for v in values[1::2])


def test_draw_poles_gives_synthetic_units_a_pole_and_leaves_real_ones():
    units = [{"kind": "lexical"}, {"kind": "real"}, {"kind": "contextual"}]
    ir.draw_poles(units, {"a.json": [1.0], "b.json": [2.0]}, random.Random(0))
    assert "pole" not in units[1]
    for unit in (units[0], units[2]):
        assert unit["pole"] == {"a.json": [1.0], "b.json": [2.0]}[unit["pole_source"]]


def test_uniforms_depend_on_each_input():
    base = su.uniforms(1, 2, (3, 4))
    assert all(0 <= u < 1 for u in base)
    assert base != su.uniforms(1, 3, (3, 4))
    assert base != su.uniforms(1, 2, (3, 5))


class Pieces:
    """A tokenizer whose ids are indices into a fixed list of token strings."""

    def __init__(self, pieces):
        self.pieces = list(pieces)

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)


class Tiny(nn.Module):
    """Token ids -> a [batch, seq, 4] activation -> a down projection -> output."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8, 4)
        self.down = nn.Linear(4, 2)

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None):  # noqa: ARG002
        x = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        return self.down(x)


class TinyRunner:
    def __init__(self):
        self.model = Tiny()
        self.tokenizer = Pieces(["<pad>", " (", "a", ")", " b", " c", " d", " e"])

    def down_proj(self, _layer):
        return self.model.down


def read(runner, **inputs):
    seen = []
    handle = runner.down_proj(0).register_forward_pre_hook(
        lambda _m, args: seen.append(args[0].detach().clone())
    )
    try:
        runner.model(**inputs)
    finally:
        handle.remove()
    return seen[0]


def test_hook_writes_the_program_into_the_host_neuron_only():
    runner = TinyRunner()
    before = read(runner, input_ids=torch.tensor([[1, 2, 3, 4]]))
    unit = {"rule": "in_parens", "layer": 0, "neuron": 2, "seed": 7, "sigma": 0.0}
    hooks = su.SyntheticUnits(runner, [unit])
    after = read(runner, input_ids=torch.tensor([[1, 2, 3, 4]]))
    assert after[0, :, 2].tolist() == pytest.approx(
        su.program(7, 0.0, [False, True, False, False], [1, 2, 3, 4])
    )
    assert torch.equal(after[..., [0, 1, 3]], before[..., [0, 1, 3]])
    hooks.remove()
    assert torch.equal(read(runner, input_ids=torch.tensor([[1, 2, 3, 4]])), before)


class BytePieces(Pieces):
    """A byte-level tokenizer, like GPT-2's: each piece writes its bytes as GPT-2 does."""

    def convert_ids_to_tokens(self, token_id):
        return self.pieces[token_id]

    def decode(self, ids):
        table = byte_decoder()
        return bytes(table[c] for i in ids for c in self.pieces[i]).decode(errors="replace")


# GPT-2's pieces of ' He said “Hi”': each curly mark is two byte tokens.
CURLY = ["<pad>", "\u0120He", "\u0120\u00e2\u0122", "\u013e", "Hi", "\u00e2\u0122", "\u013f"]


def test_hook_reads_curly_quotes_split_into_byte_tokens():
    """#9043: the halves of a split curly mark are the mark, so only "Hi" is inside."""
    runner = TinyRunner()
    runner.tokenizer = BytePieces(CURLY)
    unit = {"rule": "in_quotes", "layer": 0, "neuron": 2, "seed": 7, "sigma": 0.0}
    su.SyntheticUnits(runner, [unit])
    after = read(runner, input_ids=torch.tensor([[1, 2, 3, 4, 5, 6]]))
    labels = [False, False, False, True, False, False]
    assert after[0, :, 2].tolist() == pytest.approx(su.program(7, 0.0, labels, [1, 2, 3, 4, 5, 6]))


def test_corpus_labels_count_curly_quotes(monkeypatch):
    monkeypatch.setattr(ir, "documents", lambda _tok: [[1, 2, 3, 4, 5, 6]])
    assert ir.corpus_labels(BytePieces(CURLY), "in_quotes") == (1, 5)


def test_hook_skips_padding_so_a_batch_matches_a_single_text():
    runner = TinyRunner()
    unit = {"rule": "in_parens", "layer": 0, "neuron": 1, "seed": 3, "sigma": 0.2}
    su.SyntheticUnits(runner, [unit])
    alone = read(runner, input_ids=torch.tensor([[1, 2, 3]]))[0, :, 1]
    batch = read(
        runner,
        input_ids=torch.tensor([[0, 0, 1, 2, 3], [1, 5, 6, 7, 2]]),
        attention_mask=torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]]),
    )
    assert batch[0, 2:, 1].tolist() == pytest.approx(alone.tolist())
    assert batch[0, :2, 1].tolist() == [0.0, 0.0]


def test_hook_takes_positional_ids_and_refuses_embeddings():
    runner = TinyRunner()
    su.SyntheticUnits(runner, [{"rule": "the", "layer": 0, "neuron": 0, "seed": 1, "sigma": 0}])
    seen = []
    runner.model.down.register_forward_pre_hook(lambda _m, a: seen.append(a[0]))
    runner.model(torch.tensor([[1, 2]]))
    assert seen[0][0, :, 0].tolist() == [0.0, 0.0]
    with pytest.raises(ValueError, match="input_ids"):
        runner.model(inputs_embeds=torch.zeros(1, 2, 4))


def test_hook_refuses_a_down_projection_before_the_model_hook():
    runner = TinyRunner()
    hooks = su.SyntheticUnits(runner, [{"rule": "the", "layer": 0, "neuron": 0, "seed": 1,
                                         "sigma": 0}])  # fmt: skip
    with pytest.raises(RuntimeError, match="before"):
        runner.model.down(torch.zeros(1, 2, 4))
    assert hooks.batch is None


def test_design_balances_noise_and_gives_unique_slots(monkeypatch):
    monkeypatch.setattr(ir, "unstudied", lambda _layer, rng, *_: rng.randrange(3))
    units = ir.design(random.Random(0))
    synthetic = [u for u in units if u["kind"] != "real"]
    assert len(synthetic) == len(ir.RULES)
    assert sum(u["kind"] == "real" for u in units) == ir.REAL_DRAWS
    assert len({(u["layer"], u["neuron"]) for u in units}) == len(units)
    for kind in {u["kind"] for u in synthetic}:
        levels = [u["noise"] for u in synthetic if u["kind"] == kind]
        assert abs(levels.count("clean") - levels.count("noisy")) <= 1
    assert all(u["sigma"] == ir.NOISE[u["noise"]] for u in synthetic)


def row(kind, outcome, rating=None, sparsity=0.01, conditions=1, noise="clean"):
    out = {"kind": kind, "outcome": outcome, "sparsity": sparsity}
    out |= {"conditions": conditions, "noise": noise}
    return out | ({"rating": rating} if rating else {})


def test_tables_count_completeness_by_group():
    rows = [
        row("lexical", "VERIFIED", "match", 0.05),
        row("lexical", "VERIFIED", "partial", 0.04, noise="noisy"),
        row("conjunctive", "NEEDS_REVISION", "match", 0.001, conditions=3),
        row("polysemantic", "VERIFIED", "match", 0.002, conditions=2, noise="noisy"),
        {"kind": "real", "outcome": "VERIFIED"},
        {"kind": "real", "outcome": "unauditable"},
    ]
    table = ir.tables(rows)
    assert table["all"]["units"] == 4
    assert table["all"]["verified"] == 3
    assert table["all"]["verified_match"] == 2
    assert table["kind=lexical"]["verified"] == 2
    assert table["noise=noisy"]["verified_match"] == 1
    assert table["conditions=3"]["verified"] == 0
    assert table["conditions>=2 (and)"]["units"] == 1
    assert table["sparser half"]["units"] == 2
    assert table["denser half"]["verified"] == 2
    assert 0 < table["p2_fisher_p_denser_more"] <= 1
    assert table["real_draws"] == {"VERIFIED": 1, "unauditable": 1}
    assert table["ratings"] == {"match": 3, "partial": 1, "miss": 0}


def test_unit_row_reads_the_unit_files(tmp_path):
    unit = {"name": "u00", "rule": "the", "kind": "lexical", "dir": str(tmp_path)}
    assert ir.unit_row(unit)["outcome"] == "UNMEASURED"
    (tmp_path / "result.json").write_text('{"outcome": "VERIFIED"}')
    (tmp_path / "judgement.json").write_text('{"rating": "match"}')
    (tmp_path / "submission.json").write_text('{"natural_language_explanation": "the"}')
    got = ir.unit_row(unit)
    assert got["outcome"] == "VERIFIED" and got["rating"] == "match"
    assert got["explanation"] == "the" and got["rule"] == "the"


def test_corpus_labels_count_without_first_tokens(monkeypatch):
    tok = Pieces(["<pad>", " the", " cat", " the"])
    monkeypatch.setattr(ir, "documents", lambda _tok: [[1, 2, 3], [3, 1]])
    assert ir.corpus_labels(tok, "the") == (2, 3)


def test_judge_prompts_skip_real_judged_and_unsubmitted_units(tmp_path):
    import json

    from click.testing import CliRunner

    units = []
    for name, kind in (("u0", "lexical"), ("u1", "real"), ("u2", "lexical"), ("u3", "lexical")):
        (tmp_path / name).mkdir()
        units.append({"name": name, "kind": kind, "dir": str(tmp_path / name),
                      "description": "the word 'the'"})  # fmt: skip
    for name in ("u0", "u1", "u2"):
        (tmp_path / name / "submission.json").write_text(
            json.dumps({"natural_language_explanation": "fires on the"})
        )
    (tmp_path / "u2" / "judgement.json").write_text("{}")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"units": units}))
    result = CliRunner().invoke(ir.cli, ["judge-prompts", "--plan", str(plan)])
    assert result.exit_code == 0, result.output
    written = sorted(p.parent.name for p in tmp_path.glob("*/judge.prompt.md"))
    assert written == ["u0"]
    prompt = (tmp_path / "u0" / "judge.prompt.md").read_text()
    assert "the word 'the'" in prompt and "fires on the" in prompt
    assert str((tmp_path / "u0" / "judgement.json").resolve()) in prompt


def test_report_and_summary_read_the_plan(tmp_path):
    import json

    from click.testing import CliRunner

    units = []
    for name, kind, outcome in (("u0", "lexical", "VERIFIED"), ("u1", "contextual", None),
                                ("u2", "real", "NEEDS_REVISION")):  # fmt: skip
        (tmp_path / name).mkdir()
        unit = {"name": name, "rule": name, "kind": kind, "dir": str(tmp_path / name)}
        if kind != "real":
            unit |= {"conditions": 1, "noise": "clean", "sparsity": 0.01}
        if outcome:
            (tmp_path / name / "result.json").write_text(json.dumps({"outcome": outcome}))
        units.append(unit)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"units": units}))
    report = CliRunner().invoke(ir.cli, ["report", "--plan", str(plan)])
    assert report.exit_code == 0, report.output
    outcomes = [json.loads(line)["outcome"] for line in report.output.splitlines()]
    assert outcomes == ["VERIFIED", "UNMEASURED", "NEEDS_REVISION"]
    summary = CliRunner().invoke(ir.cli, ["summary", "--plan", str(plan)])
    assert summary.exit_code == 0, summary.output
    table = json.loads(summary.output)
    assert table["all"]["units"] == 2 and table["all"]["verified"] == 1
    assert table["real_draws"] == {"NEEDS_REVISION": 1}


def test_plan_model_defaults_to_gpt2_for_an_old_plan():
    assert ir.plan_model({"units": []}) == ir.MODEL
    assert ir.plan_model({"model": "EleutherAI/pythia-70m"}) == "EleutherAI/pythia-70m"


def test_model_shape_reads_the_config_and_falls_back_to_four_times_hidden(monkeypatch):
    import types

    import transformers

    configs = {
        "a": types.SimpleNamespace(num_hidden_layers=6, intermediate_size=2048, hidden_size=512),
        "b": types.SimpleNamespace(num_hidden_layers=12, hidden_size=768),
    }
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda name: configs[name])
    assert ir.model_shape("a") == (6, 2048)
    assert ir.model_shape("b") == (12, 3072)


def test_design_takes_layers_and_width_from_the_model(monkeypatch):
    seen = []

    def pick(layer, rng, model, width):
        seen.append((model, width))
        return rng.randrange(width)

    monkeypatch.setattr(ir, "unstudied", pick)
    units = ir.design(random.Random(0), "m", 3, 50)
    assert {u["layer"] for u in units} <= {0, 1, 2}
    assert all(u["neuron"] < 50 for u in units)
    assert set(seen) == {("m", 50)}


def test_unstudied_skips_the_models_studied_neurons(tmp_path, monkeypatch):
    import ground_truth_helpers as gh

    (tmp_path / "wiki/experiments/org--m/L1/N0-positive").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert {gh.unstudied(1, random.Random(i), "org/m", 2) for i in range(20)} == {1}


def test_plan_refuses_real_strengths_of_a_model_without_poles(tmp_path, monkeypatch):
    import real_pole_strengths as rps
    from click.testing import CliRunner

    monkeypatch.setattr(ir, "model_shape", lambda _m: (4, 16))
    monkeypatch.setattr(ir, "unstudied", lambda _l, rng, *_: rng.randrange(16))
    monkeypatch.setattr(rps, "model_poles", lambda _root, _m: {})
    result = CliRunner().invoke(
        ir.cli, ["plan", "--real-strengths", "--model", "x/y", "--out", str(tmp_path / "p.json")]
    )
    assert result.exit_code == 2
    assert "x/y has no real pole" in result.output
