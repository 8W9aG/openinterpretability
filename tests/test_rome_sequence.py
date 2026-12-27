"""The helpers of scripts/rome_sequence.py (#5362)."""

import contextlib
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import rome_sequence as rs  # noqa: E402
import rome_sequence_stats as st  # noqa: E402


class _Tokenizer:
    """Splits on spaces; a word is one token, and an unknown word two."""

    vocab = {" France": 1, " Spain": 2, " Italy": 3, " Germany": 4}

    def __init__(self):
        self.words = {}

    def __call__(self, text):
        """Each other word gets its own fixed id from 10 up, not one from ``hash`` (#13829)."""
        if text in self.vocab:
            return {"input_ids": [self.vocab[text]]}
        ids = [self.words.setdefault(w, len(self.words) + 10) for w in text.split()]
        return {"input_ids": ids + [0]}


def test_facts_never_give_the_true_country_and_use_each_city_once():
    facts = rs.make_facts(_Tokenizer(), n=8, seed=1)
    true = dict(rs.CITIES)
    assert len(facts) == 8 and len({f[0] for f in facts}) == 8
    for city, relation, obj in facts:
        assert relation == rs.RELATION and obj.strip() != true[city]
        assert obj in _Tokenizer.vocab  # a one-token country
    assert facts == rs.make_facts(_Tokenizer(), n=8, seed=1)


def test_too_few_cities_is_an_error():
    with pytest.raises(ValueError, match="fewer than"):
        rs.make_facts(_Tokenizer(), n=10_000)


def test_deltas_sum_the_edits_and_the_null_matches_each_norm():
    edits = [(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 2.0, 0.0])),
             (torch.tensor([0.0, 3.0]), torch.tensor([1.0, 0.0, 0.0]))]  # fmt: skip
    rome = rs.deltas(edits, "rome")
    assert torch.equal(rome[0], torch.outer(*edits[0]))
    assert torch.equal(rome[1], torch.outer(*edits[0]) + torch.outer(*edits[1]))
    null = rs.deltas(edits, "random")
    first, second = null[0], null[1] - null[0]
    assert float(first.norm()) == pytest.approx(2.0, rel=1e-5)
    assert float(second.norm()) == pytest.approx(3.0, rel=1e-5)
    assert not torch.allclose(first, rome[0])


def test_distance_is_relative_to_the_base_weight():
    weight = torch.ones(2, 2)  # norm 2
    assert rs.distance(torch.zeros(2, 2), weight) == 0.0
    assert rs.distance(torch.ones(2, 2), weight) == pytest.approx(1.0)


class _Model(torch.nn.Module):
    """Always predicts token 2, with a fixed loss."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, ids, labels=None):
        logits = torch.zeros(ids.shape[0], ids.shape[1], 5)
        logits[..., 2] = 1.0
        out = type("Out", (), {})()
        out.logits, out.loss = logits, torch.tensor(1.5)
        return out


def test_top_share_counts_the_facts_whose_new_object_wins():
    facts = [("Paris", rs.RELATION, " Spain"), ("Rome", rs.RELATION, " Italy")]
    assert rs.top_share(_Model(), _Tokenizer(), facts) == 0.5
    assert rs.top_share(_Model(), _Tokenizer(), []) == 0.0


def test_sample_loss_is_the_mean_over_batches():
    assert rs.sample_loss(_Model(), [torch.zeros(1, 4, dtype=torch.long)] * 3) == 1.5


def _pole(kind, n, slug, keeps, layer=3):
    return {"table": "pole", "condition": kind, "edits": n, "slug": slug, "layer": layer,
            "base_passes": True, "keeps": keeps}  # fmt: skip


def _check(kind, n, keeps, d):
    return {"table": "checkpoint", "condition": kind, "edits": n, "keeps_above": keeps,
            "poles_above": 4, "distance": d}  # fmt: skip


def test_above_keeps_only_poles_above_the_layer_that_reproduce():
    rows = [_pole("rome", 0, "a", True), _pole("rome", 0, "b", True, layer=2),
            {**_pole("rome", 0, "c", False), "base_passes": False}]  # fmt: skip
    assert st.above(rows, 2) == {("rome", 0): {"a": True}}


def test_paired_counts_the_discordant_poles():
    keeps = {("rome", 5): {"a": True, "b": True, "c": False},
             ("random", 5): {"a": False, "b": True, "c": False}}  # fmt: skip
    (row,) = st.paired(keeps, [5])
    assert (row["rome_only"], row["random_only"], row["p"]) == (1, 0, 1.0)


def test_rate_is_poles_lost_per_unit_distance():
    rows = st.rate([_check("rome", 0, 4, 0.0), _check("rome", 1, 2, 0.5),
                    _check("rome", 2, 2, 0.5)])  # fmt: skip
    assert rows[0]["lost"] == 2 and rows[0]["per_distance"] == 4.0
    assert rows[1]["per_distance"] is None  # no step in distance


def test_hazard_skips_checkpoints_where_nothing_keeps():
    rows = [_check("x", 0, 4, 0.0), _check("x", 1, 2, 1.0), _check("x", 2, 0, 3.0)]
    got = st.hazard(rows)
    assert got["points"] == 1 and got["h"] == pytest.approx(math.log(2), abs=1e-4)


def test_hazard_interval_brackets_the_rate():
    slugs = [f"p{i}" for i in range(20)]
    keeps = {("rome", 0): dict.fromkeys(slugs, True),
             ("rome", 1): {s: i < 10 for i, s in enumerate(slugs)},
             ("rome", 2): {s: i < 5 for i, s in enumerate(slugs)}}  # fmt: skip
    rows = [{**_check("rome", n, k, d), "poles_above": 20}
            for n, k, d in ((0, 20, 0.0), (1, 10, 1.0), (2, 5, 2.0))]  # fmt: skip
    low, high = st.hazard_interval(keeps, rows, draws=200)
    assert low <= st.hazard(rows)["h"] <= high


def test_layers_and_returns():
    rows = [_pole("rome", 0, "a", True), _pole("rome", 1, "a", False),
            _pole("rome", 2, "a", True), _pole("random", 0, "a", True),
            _pole("random", 1, "a", False), _pole("random", 2, "a", False)]  # fmt: skip
    by_layer = st.layers(rows, 2)
    assert {"table": "layers", "condition": "rome", "edits": 1, "layer": 3, "keeps": 0,
            "poles": 1} in by_layer  # fmt: skip
    back = {r["condition"]: r["poles"] for r in st.returns(st.above(rows, 2), [0, 1, 2])}
    assert back == {"rome": 1, "random": 0}


def test_curve_carries_the_interval():
    row = {**_check("rome", 3, 2, 1.0), "keeps_below": 9, "loss": 3.5, "retention": 0.5,
           "latest": 1.0}  # fmt: skip
    (got,) = st.curve([row])
    assert got["ci95"][0] < 0.5 < got["ci95"][1] and got["keeps_below"] == 9


def test_alphaedit_leaves_an_earlier_key_almost_unchanged():
    """With an earlier key in K_p, the update writes the new key and spares the old one."""
    old, new = torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.6, 0.8, 0.0])
    w, b = torch.zeros(2, 3), torch.zeros(2)
    lam, u = rs.alphaedit_update(w, b, torch.eye(3), torch.outer(old, old) * 100, new,
                                 torch.tensor([1.0, 1.0]), l2=1e-3)  # fmt: skip
    step = torch.outer(lam, u)
    assert float((step @ old).norm()) < 0.05
    assert torch.allclose(step @ new, torch.tensor([1.0, 1.0]), atol=0.05)


def test_the_null_projector_is_a_projector():
    cov = torch.diag(torch.tensor([5.0, 0.5, 0.001, 0.0]))
    p = rs.null_projector(cov)
    assert torch.allclose(p @ p, p, atol=1e-6) and round(float(p.trace())) == 2


def _fitting(monkeypatch, calls):
    """A tiny layer and a fit whose key and value depend on the fact's subject."""
    layer = torch.nn.Linear(3, 2)
    monkeypatch.setattr(rs, "down", lambda model, lay: layer)
    monkeypatch.setattr(rs, "changed", lambda model, change: contextlib.nullcontext())
    monkeypatch.setattr(rs, "contexts", lambda tok, windows, subject: [])

    def fit(model, tok, ctxs, fact, lay):
        calls.append(fact[0])
        i = len(calls)
        return torch.tensor([1.0, float(i), 0.5]), torch.tensor([float(i), 1.0])

    monkeypatch.setattr(rs, "fit_value", fit)
    return layer


@pytest.mark.parametrize("editor", ["rome", "alphaedit"])
def test_fit_edits_continues_saves_and_stops_at_the_deadline(monkeypatch, editor):
    calls, saved = [], []
    _fitting(monkeypatch, calls)
    model = torch.nn.Linear(3, 2)
    facts = [(f"c{i}", rs.RELATION, " X") for i in range(4)]
    cov = torch.eye(3) * 0.001  # every direction is null for AlphaEdit
    first = rs.fit_edits(model, None, facts[:2], cov, [], 2, editor, save=saved.append)
    assert len(first) == 2 and len(saved) == 2 and calls == ["c0", "c1"]
    more = rs.fit_edits(model, None, facts, cov, [], 2, editor, done=first)
    assert len(more) == 4 and calls[2:] == ["c2", "c3"] and more[:2] == first
    assert all(len(edit) == 3 for edit in more)  # Λ, u and k*
    stopped = rs.fit_edits(model, None, facts, cov, [], 2, editor, done=first, deadline=0.0)
    assert stopped == first


def test_the_null_seed_changes_the_random_sequence():
    edits = [(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 2.0, 0.0]), torch.zeros(3))]
    a, b = rs.deltas(edits, "random", 1)[0], rs.deltas(edits, "random", 2)[0]
    assert not torch.allclose(a, b)
    assert torch.equal(rs.deltas(edits, "alphaedit")[0], torch.outer(edits[0][0], edits[0][1]))


def test_checkpoint_reads_the_layer_and_extra_fields(monkeypatch):
    def run_condition(runner, batches, records, base, state, change, fields):
        assert list(change) == [rs.param_name(3)]
        return [dict(fields), {"layer": 4, "base_passes": True, "keeps": True},
                {"layer": 3, "base_passes": True, "keeps": True}]  # fmt: skip

    monkeypatch.setattr(rs, "run_condition", run_condition)
    monkeypatch.setattr(rs, "changed", lambda model, change: contextlib.nullcontext())
    runner = type("R", (), {"model": _Model(), "tokenizer": _Tokenizer()})()
    env = {"runner": runner, "batches": [torch.zeros(1, 2, dtype=torch.long)], "records": [],
           "base": None, "state": None, "weight": torch.ones(2, 2), "layer": 3,
           "fields": {"editor": "alphaedit", "order_seed": 7}}  # fmt: skip
    row, *_ = rs.checkpoint(env, "alphaedit", 0, torch.zeros(2, 2), [])
    assert (row["edit_layer"], row["order_seed"], row["keeps_above"], row["keeps_below"]) == (
        3,
        7,
        1,
        1,
    )


def test_rows_round_trip_and_done_checkpoints(tmp_path):
    path = tmp_path / "r.jsonl"
    assert rs.read_rows(path) == []
    rows = [{"table": "checkpoint", "condition": "random", "edits": 5}]
    rs.write_rows(path, rows)
    assert rs.read_rows(path) == rows and rs.done_checkpoints(rows) == {("random", 5)}
    assert not (tmp_path / "r.jsonl.tmp").exists()


def _run(editor, layer, order, keeps_by_n, poles=4):
    """The rows of one run: checkpoints and poles for the editor and the random null."""
    rows = []
    for kind in (editor, "random"):
        for n, keeps in keeps_by_n.items():
            rows.append({"table": "checkpoint", "condition": kind, "edits": n, "edit_layer": layer,
                         "order_seed": order, "keeps_above": keeps, "poles_above": poles,
                         "distance": float(n), "loss": 3.0 + n, "keeps_below": 1,
                         "retention": 0.5, "latest": 1.0})  # fmt: skip
            rows += [{**_pole(kind, n, f"p{i}", i < keeps, layer=layer + 1)} for i in range(poles)]
    return rows


def test_sequences_and_the_interval_over_orders():
    runs = [_run("rome", 3, seed, {0: 4, 1: k, 2: 1}) for seed, k in ((1, 2), (2, 3), (3, 2))]
    seqs = st.sequences(runs)
    assert len(seqs) == 6 and {s["kind"] for s in seqs} == {"edits", "random"}
    rows = st.across(seqs)
    edits = next(r for r in rows if r["kind"] == "edits")
    assert edits["n"] == 3 and edits["ci95"][0] < edits["mean"] < edits["ci95"][1]


def test_cross_paired_counts_poles_on_each_side():
    a = _run("alphaedit", 2, 1, {0: 4, 1: 3})
    b = _run("rome", 2, 1, {0: 4, 1: 1})
    rows = st.cross_paired(a, b)
    assert rows[1]["first_only"] == 2 and rows[1]["second_only"] == 0
    assert rows[1]["first_keeps"] == 3 and rows[1]["second_keeps"] == 1


def test_main_prints_one_run_and_many(tmp_path):
    from click.testing import CliRunner

    paths = []
    for seed in (1, 2):
        path = tmp_path / f"r{seed}.jsonl"
        rows = _run("rome", 2, seed, {0: 20, 1: 15, 2: 10}, 20)
        path.write_text("".join(f"{st.json.dumps(r)}\n" for r in rows))
        paths.append(str(path))
    one = CliRunner().invoke(st.main, [paths[0]])
    assert one.exit_code == 0 and '"table": "paired"' in one.output
    many = CliRunner().invoke(st.main, [*paths, "--versus", paths[1]])
    assert many.exit_code == 0 and '"table": "across"' in many.output
    assert '"table": "cross"' in many.output


def test_fact_rows_give_the_norm_and_the_written_share():
    facts = [("Paris", " is located in the country of", " Spain")]
    edits = [(torch.tensor([3.0, 4.0]), torch.tensor([0.5, 0.0]), torch.tensor([1.5, 2.0]))]
    rome, alpha = rs.fact_rows(facts, edits, "rome")[0], rs.fact_rows(facts, edits, "alphaedit")[0]
    assert (rome["object"], rome["edit_norm"], rome["written"]) == ("Spain", 2.5, 1.0)
    assert alpha["written"] == 0.75


def test_run_checkpoints_skips_done_rows_writes_and_stops_at_the_deadline(monkeypatch, tmp_path):
    seen = []

    def checkpoint(env, kind, n, delta, facts):
        seen.append((kind, n, float(delta.sum())))
        return [{"table": "checkpoint", "condition": kind, "edits": n, "keeps_above": 1,
                 "keeps_below": 2, "distance": 0.0, "retention": 0.0, "loss": 3.0}]  # fmt: skip

    monkeypatch.setattr(rs, "checkpoint", checkpoint)
    edits = [(torch.tensor([1.0]), torch.tensor([2.0]), torch.zeros(1))] * 2
    env = {"weight": torch.zeros(1, 1), "fields": {"editor": "rome", "null_seed": 1}}
    out = tmp_path / "r.jsonl"
    lines = [{"table": "checkpoint", "condition": "rome", "edits": 0}]
    assert not rs.run_checkpoints(env, edits, [], lines, out, [0, 1, 2], deadline=0.0)
    assert seen == [] and not out.exists()
    assert rs.run_checkpoints(env, edits, [], lines, out, [0, 1, 2], deadline=None)
    assert [(k, n) for k, n, _ in seen] == [("rome", 1), ("rome", 2), ("random", 0),
                                           ("random", 1), ("random", 2)]  # fmt: skip
    assert seen[1][2] == 4.0 and seen[2][2] == 0.0  # two ROME edits of 2, and no change at 0
    assert len(rs.read_rows(out)) == 6


def test_encode_once_keeps_single_texts_alone():
    calls = []

    class Runner:
        def encode(self, inputs):
            calls.append(inputs)
            return {"input_ids": len(calls)}

    runner = Runner()
    rs.encode_once(runner)
    assert runner.encode("a") is runner.encode("a")
    assert runner.encode("b") == {"input_ids": 2}
    assert runner.encode(["a"]) is runner.encode("a")  # a list of one is the same text
    assert runner.encode(["a", "b"]) != runner.encode(["a", "b"])  # a batch is not kept
    assert calls == ["a", "b", ["a", "b"], ["a", "b"]]
