"""Exact tests for openinterpretability.builder.registry.tree."""

from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime

import pytest

from openinterpretability.builder.archive.wiki import experiment_id
from openinterpretability.builder.hrefs import layer_href, model_href, unit_href
from openinterpretability.builder.registry import tree
from openinterpretability.builder.registry.experiment import Experiment
from openinterpretability.builder.registry.significance import Significance
from openinterpretability.builder.registry.standing import Standing
from openinterpretability.builder.registry.stopped import StoppedNeuron
from openinterpretability.core.errata import Edit, Erratum, record_ref
from openinterpretability.core.identifiers import (
    FeatureIdentifier,
    HeadIdentifier,
    NeuronIdentifier,
    SuperpositionIdentifier,
)
from openinterpretability.core.profiles import (
    DictionaryProfile,
    HeadProfile,
    SuperpositionMember,
    SuperpositionProfile,
)
from openinterpretability.core.schemas import (
    AdversarialTestResult,
    AuditRecord,
    CounterfactualPair,
    ExperimentProvenance,
    LookaheadProfile,
    NeuronAuditSubmission,
    VerificationVerdict,
)
from openinterpretability.core.stats import EffectiveCounts


def _sig(p_useful: float = 0.9, conclusiveness: float = 0.8) -> Significance:
    counts = EffectiveCounts(raw=1, clusters=1, passed=1.0)
    return Significance(
        p_useful=p_useful,
        conclusiveness=conclusiveness,
        direction="supports" if p_useful >= 0.5 else "refutes",
        negatives=counts,
        holdouts=counts,
    )


def _record(
    *,
    ident=None,
    ts: datetime | None = None,
    status: str = "VERIFIED",
    reviewed: bool = True,
    model_num_layers: int | None = 12,
    model_mlp_width: int | None = 100,
    contributor: str | None = None,
    supersedes: str | None = None,
    hypothesis: str = "fires on digits",
    probes: list[AdversarialTestResult] | None = None,
    harness_version: str = "1.0.0",
) -> AuditRecord:
    if ident is None:
        ident = NeuronIdentifier(model_name="org/m", layer=2, neuron_idx=7, pole="positive")
    extra: dict = {}
    if ident.kind == "attn_head":
        extra["head_profile"] = HeadProfile(
            mean_output=[0.1, 0.2],
            mean_tokens=10,
            previous_token_score=0.1,
            duplicate_token_score=0.1,
            induction_score=0.1,
            pattern_sequences=2,
            pattern_length=4,
            pattern_seed=0,
        )
    elif ident.kind == "dictionary_feature":
        extra["dictionary_profile"] = DictionaryProfile(
            kind="transcoder",
            repo="org/dict",
            path="layer.safetensors",
            input_site="mlp_in",
            activation="relu",
            n_features=64,
            density=0.05,
            tokens=100,
        )
    elif ident.kind == "superposition":
        extra["superposition_profile"] = SuperpositionProfile(
            members=[
                SuperpositionMember(neuron_idx=1, weight=0.6),
                SuperpositionMember(neuron_idx=2, weight=0.8),
            ],
            method="pca",
            source="scan",
        )
    submission = NeuronAuditSubmission(
        identifier=ident,
        natural_language_explanation=hypothesis,
        activating_tokens=["1"],
        counterfactuals=[
            CounterfactualPair(base_prompt="a", counterfactual_prompt="1", expected_delta=0.5)
        ],
        lookahead=LookaheadProfile(is_lookahead=False, kl_divergence=0.0),
        submitting_agent_model="agent-a",
        model_num_layers=model_num_layers,
        model_mlp_width=model_mlp_width,
        contributor=contributor,
        supersedes=supersedes,
        provenance=ExperimentProvenance(
            selection="random",
            dtype="float32",
            corpus="demo",
            n_snippets=10,
            tokens_scanned=100,
            harness_version=harness_version,
        ),
        **extra,
    )
    verdict = None
    if reviewed:
        verdict = VerificationVerdict(
            status=status,
            confidence_score=0.9 if status == "VERIFIED" else 0.1,
            reviewer_agent_model="agent-b",
            timestamp=ts or datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
            adversarial_test_results=probes or [],
        )
    return AuditRecord(submission=submission, verdict=verdict)


def _exp(
    rec: AuditRecord | None = None,
    *,
    p_useful: float = 0.9,
    conclusiveness: float = 0.8,
    eid: str = "e1",
    is_latest: bool = True,
    reuses: str | None = None,
) -> Experiment:
    return Experiment(
        rec or _record(),
        _sig(p_useful=p_useful, conclusiveness=conclusiveness),
        eid,
        is_latest,
        reuses=reuses,
    )


def test_unit_node_defaults_and_properties() -> None:
    n = tree.UnitNode(model="org/m", layer=1, idx=0, href="u.html")
    assert n.kind == "mlp_neuron_pole"
    assert n.experiments == []
    assert n.dictionary is None
    assert n.standings == {}
    assert n.superposition_id is None
    assert n.members == []
    assert n.member_count == 0
    assert n.profile is None
    assert n.part_of == []

    # part_of is excluded from repr and equality
    n2 = tree.UnitNode(model="org/m", layer=1, idx=0, href="u.html", part_of=["S1"])
    assert n == n2
    assert "part_of" not in repr(n2)

    assert (n.is_neuron, n.is_head, n.is_feature, n.is_superposition, n.is_native) == (
        True,
        False,
        False,
        False,
        True,
    )
    assert n.sides == ("positive", "negative")
    assert n.noun == "neuron"
    assert n.label == "N0"
    assert n.neuronpedia is None
    assert n.verified is False

    h = tree.UnitNode(model="org/m", layer=2, idx=3, href="h.html", kind="attn_head")
    assert (h.is_neuron, h.is_head, h.is_feature, h.is_superposition, h.is_native) == (
        False,
        True,
        False,
        False,
        True,
    )
    assert h.sides == ("head",)
    assert h.noun == "head"
    assert h.label == "H3"
    assert h.neuronpedia is None

    f = tree.UnitNode(
        model="openai-community/gpt2",
        layer=8,
        idx=5,
        href="f.html",
        kind="dictionary_feature",
        dictionary="gpt2-small-transcoders",
    )
    assert (f.is_neuron, f.is_head, f.is_feature, f.is_superposition, f.is_native) == (
        False,
        False,
        True,
        False,
        False,
    )
    assert f.sides == ("feature",)
    assert f.noun == "feature"
    assert f.label == "F5"
    assert f.neuronpedia == "https://www.neuronpedia.org/gpt2-small/8-tres-dc/5"

    f_no_dict = tree.UnitNode(
        model="openai-community/gpt2", layer=8, idx=5, href="f.html", kind="dictionary_feature"
    )
    assert f_no_dict.neuronpedia is None

    s = tree.UnitNode(
        model="org/m",
        layer=4,
        idx=9,
        href="s.html",
        kind="superposition",
        superposition_id="0123456789ab",
    )
    assert (s.is_neuron, s.is_head, s.is_feature, s.is_superposition, s.is_native) == (
        False,
        False,
        False,
        True,
        False,
    )
    assert s.sides == ("superposition",)
    assert s.noun == "superposition"
    assert s.label == "S0123456789ab"

    e1, e2 = _exp(eid="first"), _exp(eid="second")
    n.experiments = [e1, e2]
    assert n.top is e1
    n.standings = {"positive": Standing("REJECTED", [e1])}
    assert n.verified is False
    n.standings["negative"] = Standing("VERIFIED", [e2])
    assert n.verified is True


def test_layer_and_model_node_counts_and_shares() -> None:
    ver = Standing("VERIFIED", [_exp()])
    rej = Standing("REJECTED", [_exp()])

    n_ver = tree.UnitNode(
        "m", 0, 1, "n1", experiments=[_exp(), _exp()], standings={"positive": ver}
    )
    n_rej = tree.UnitNode("m", 0, 2, "n2", experiments=[_exp()], standings={"positive": rej})
    h_ver = tree.UnitNode(
        "m", 0, 0, "h0", kind="attn_head", experiments=[_exp()], standings={"head": ver}
    )
    h_rej = tree.UnitNode(
        "m", 0, 1, "h1", kind="attn_head", experiments=[], standings={"head": rej}
    )
    f_ver = tree.UnitNode(
        "m", 0, 3, "f3", kind="dictionary_feature", experiments=[_exp()], standings={"feature": ver}
    )
    f_rej = tree.UnitNode(
        "m", 0, 4, "f4", kind="dictionary_feature", experiments=[], standings={"feature": rej}
    )
    s_ver = tree.UnitNode(
        "m",
        0,
        0,
        "s0",
        kind="superposition",
        superposition_id="aaaaaaaaaaaa",
        experiments=[_exp()],
        standings={"superposition": ver},
    )
    s_rej = tree.UnitNode(
        "m",
        0,
        1,
        "s1",
        kind="superposition",
        superposition_id="bbbbbbbbbbbb",
        experiments=[],
        standings={"superposition": rej},
    )
    m_overlap = tree.UnitNode("m", 0, 10, "m10")
    m_only = tree.UnitNode("m", 0, 11, "m11")

    layer0 = tree.LayerNode(
        model="m",
        layer=0,
        href="l0.html",
        units=[n_ver, n_rej, h_ver, h_rej, f_ver, f_rej, s_ver, s_rej],
        stopped=[StoppedNeuron(layer=0, idx=10), StoppedNeuron(layer=0, idx=12)],
        members=[m_overlap, m_only],
    )
    layer2 = tree.LayerNode(
        model="m",
        layer=2,
        href="l2.html",
        units=[
            tree.UnitNode("m", 2, 0, "n20", experiments=[_exp()], standings={"positive": ver}),
            tree.UnitNode(
                "m", 2, 0, "h20", kind="attn_head", experiments=[_exp()], standings={"head": ver}
            ),
        ],
        stopped=[StoppedNeuron(layer=2, idx=5)],
        members=[tree.UnitNode("m", 2, 6, "m26"), tree.UnitNode("m", 2, 7, "m27")],
    )
    empty_layer = tree.LayerNode(model="m", layer=3, href="l3.html")
    assert empty_layer.units == []
    assert empty_layer.stopped == []
    assert empty_layer.members == []

    assert layer0.neurons == [n_ver, n_rej]
    assert layer0.heads == [h_ver, h_rej]
    assert layer0.features == [f_ver, f_rej]
    assert layer0.superpositions == [s_ver, s_rej]
    assert layer0.pages == [
        n_ver,
        n_rej,
        h_ver,
        h_rej,
        f_ver,
        f_rej,
        s_ver,
        s_rej,
        m_overlap,
        m_only,
    ]
    assert layer0.studied == 4  # 2 neurons + 2 stopped
    assert layer0.member_only == 1  # m_only (11), since m_overlap (10) is stopped
    assert layer0.neurons_studied == 5
    assert layer0.experiments == 6
    assert layer0.verified == 1
    assert layer0.verified_heads == 1
    assert layer0.verified_features == 1
    assert layer0.verified_superpositions == 1

    model = tree.ModelNode(
        name="m", slug="m", n_layers=4, href="m.html", mlp_width=10, layers=[layer0, layer2]
    )
    assert model.neurons == 6  # 4 + 2
    assert model.heads == 3
    assert model.verified_heads == 2
    assert model.features == 2
    assert model.verified_features == 1
    assert model.superpositions == 2
    assert model.verified_superpositions == 1
    assert model.member_only == 3  # 1 + 2
    assert model.neurons_studied == 9
    assert model.experiments == 8
    assert model.verified == 2
    assert model.total_neurons == 40
    assert model.coverage == pytest.approx(6 / 40)
    assert model.verified_share == pytest.approx(2 / 40)
    assert model.layer_counts() == [4, 0, 2, 0]

    no_width = tree.ModelNode(name="m", slug="m", n_layers=4, href="m.html")
    assert no_width.mlp_width is None
    assert no_width.layers == []
    assert no_width.total_neurons is None
    assert no_width.coverage is None
    assert no_width.verified_share is None

    zero_layers = tree.ModelNode(name="m", slug="m", n_layers=0, href="m.html", mlp_width=10)
    assert zero_layers.total_neurons == 0
    assert zero_layers.coverage is None
    assert zero_layers.verified_share is None


def test_mlp_widths_and_claim_of() -> None:
    assert tree.KNOWN_MLP_WIDTHS == {
        "Qwen/Qwen2.5-0.5B": 4864,
        "Qwen/Qwen2.5-1.5B": 8960,
    }
    r_none = _record(
        ident=NeuronIdentifier(
            model_name="Qwen/Qwen2.5-0.5B", layer=0, neuron_idx=0, pole="positive"
        ),
        model_mlp_width=None,
    )
    r_override = _record(
        ident=NeuronIdentifier(
            model_name="Qwen/Qwen2.5-1.5B", layer=0, neuron_idx=0, pole="positive"
        ),
        model_mlp_width=1234,
    )
    r_new = _record(
        ident=NeuronIdentifier(model_name="org/custom", layer=0, neuron_idx=0, pole="positive"),
        model_mlp_width=512,
    )
    widths = tree.mlp_widths([r_none, r_override, r_new])
    assert widths == {
        "Qwen/Qwen2.5-0.5B": 4864,
        "Qwen/Qwen2.5-1.5B": 1234,
        "org/custom": 512,
    }
    assert tree.KNOWN_MLP_WIDTHS["Qwen/Qwen2.5-1.5B"] == 8960

    r_a = _record(hypothesis="h1", harness_version="1.0.0")
    r_b = _record(hypothesis="h1", harness_version="2.0.0")
    r_c = _record(hypothesis="h2", harness_version="1.0.0")
    expected = hashlib.sha256(
        r_a.submission.model_dump_json(exclude={"provenance"}).encode()
    ).hexdigest()
    assert tree.claim_of(r_a) == expected
    assert tree.claim_of(r_a) == tree.claim_of(r_b)
    assert tree.claim_of(r_a) != tree.claim_of(r_c)


def test_experiment_order_tiebreakers() -> None:
    t1 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 1, 11, 0, tzinfo=UTC)
    pos_t1 = _record(
        ident=NeuronIdentifier(model_name="org/m", layer=0, neuron_idx=0, pole="positive"), ts=t1
    )
    neg_t1 = _record(
        ident=NeuronIdentifier(model_name="org/m", layer=0, neuron_idx=0, pole="negative"), ts=t1
    )
    neg_t2 = _record(
        ident=NeuronIdentifier(model_name="org/m", layer=0, neuron_idx=0, pole="negative"), ts=t2
    )

    e_hi = _exp(pos_t1, conclusiveness=0.9, eid="z")
    e_ind_new = _exp(neg_t2, conclusiveness=0.5, eid="z")
    e_ind_old_neg_a = _exp(neg_t1, conclusiveness=0.5, eid="a")
    e_ind_old_neg_b = _exp(neg_t1, conclusiveness=0.5, eid="b")
    e_ind_old_pos = _exp(pos_t1, conclusiveness=0.5, eid="a")
    e_reuse = _exp(neg_t2, conclusiveness=0.5, eid="a", reuses="e0")

    ordered = sorted(
        [e_reuse, e_ind_old_pos, e_ind_old_neg_b, e_ind_old_neg_a, e_ind_new, e_hi],
        key=tree.experiment_order,
    )
    assert ordered == [
        e_hi,
        e_ind_new,
        e_ind_old_neg_a,
        e_ind_old_neg_b,
        e_ind_old_pos,
        e_reuse,
    ]
    assert tree.experiment_order(e_hi) == (
        -0.9,
        False,
        -t1.timestamp(),
        "positive",
        "z",
    )
    assert tree.experiment_order(e_reuse)[1] is True


def test_mark_reuse_and_link_revisions() -> None:
    t1 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 1, 11, 0, tzinfo=UTC)
    t3 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    p_hn = AdversarialTestResult(
        prompt="x", expected_active=False, kind="hard_negative", passed=True
    )
    p_ph = AdversarialTestResult(
        prompt="y", expected_active=True, kind="positive_holdout", passed=True
    )
    p_ph_flip = AdversarialTestResult(
        prompt="y", expected_active=False, kind="positive_holdout", passed=True
    )
    p_other = AdversarialTestResult(
        prompt="z", expected_active=True, kind="counterfactual", passed=True
    )

    ident_pos = NeuronIdentifier(model_name="org/m", layer=0, neuron_idx=0, pole="positive")
    ident_neg = NeuronIdentifier(model_name="org/m", layer=0, neuron_idx=0, pole="negative")

    # Pass out of timestamp order to verify sorting
    e1 = _exp(_record(ident=ident_pos, ts=t1, probes=[p_hn, p_ph]), eid="e1")
    e2 = _exp(_record(ident=ident_pos, ts=t2, probes=[p_hn, p_ph, p_other]), eid="e2")
    e3 = _exp(_record(ident=ident_pos, ts=t3, probes=[p_hn, p_ph]), eid="e3")
    e_flip = _exp(_record(ident=ident_pos, ts=t2, probes=[p_hn, p_ph_flip]), eid="e_flip")
    e_neg = _exp(_record(ident=ident_neg, ts=t2, probes=[p_hn, p_ph]), eid="e_neg")
    e_empty1 = _exp(_record(ident=ident_pos, ts=t1, probes=[p_other]), eid="e_empty1")
    e_empty2 = _exp(_record(ident=ident_pos, ts=t2, probes=[]), eid="e_empty2")

    tree._mark_reuse([e3, e_empty2, e_neg, e_flip, e2, e1, e_empty1])
    assert e1.reuses is None
    assert e2.reuses == "e1"
    assert e3.reuses == "e1"
    assert e_flip.reuses is None
    assert e_neg.reuses is None
    assert e_empty1.reuses is None
    assert e_empty2.reuses is None

    # Revision linking: chronological revised_by, side-scoped, unknown target ignored
    base_id = "20260601T100000Z"
    miss_id = "20260601T090000Z"
    r_base = _exp(_record(ident=ident_pos, ts=t1), eid=base_id)
    r_rev1 = _exp(_record(ident=ident_pos, ts=t2, supersedes=base_id), eid="20260601T110000Z")
    r_rev2 = _exp(_record(ident=ident_pos, ts=t3, supersedes=base_id), eid="20260601T120000Z")
    r_other_side = _exp(_record(ident=ident_neg, ts=t2, supersedes=base_id), eid="20260601T110001Z")
    r_missing = _exp(_record(ident=ident_pos, ts=t2, supersedes=miss_id), eid="20260601T110002Z")

    tree._link_revisions([r_rev2, r_other_side, r_missing, r_rev1, r_base])
    assert r_base.revises is None
    assert r_base.revised_by == [r_rev1, r_rev2]
    assert r_rev1.revises is r_base
    assert r_rev2.revises is r_base
    assert r_other_side.revises is None
    assert r_missing.revises is None


def test_build_tree_and_add_experiment_full_behavior() -> None:
    t1 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 1, 11, 0, tzinfo=UTC)

    n_ident = NeuronIdentifier(model_name="b/model", layer=2, neuron_idx=5, pole="positive")
    h_ident = HeadIdentifier(model_name="b/model", layer=2, head_idx=1)
    f_ident_b = FeatureIdentifier(model_name="b/model", layer=2, feature_idx=4, dictionary="dict-b")
    f_ident_a = FeatureIdentifier(model_name="b/model", layer=2, feature_idx=9, dictionary="dict-a")
    s_ident_b = SuperpositionIdentifier(
        model_name="b/model", layer=2, superposition_id="0123456789ab"
    )
    s_ident_a = SuperpositionIdentifier(
        model_name="b/model", layer=2, superposition_id="0123456789aa"
    )
    a_ident = NeuronIdentifier(model_name="a/model", layer=3, neuron_idx=0, pole="positive")

    unreviewed = _record(ident=n_ident, reviewed=False)
    r_old = _record(
        ident=n_ident,
        ts=t1,
        model_num_layers=None,
        model_mlp_width=None,
        contributor=None,
        hypothesis="old hyp",
    )
    r_same_ts = _record(
        ident=n_ident,
        ts=t2,
        model_num_layers=4,
        model_mlp_width=64,
        contributor="alice",
        hypothesis="new hyp",
    )
    r_same_ts_tie = _record(
        ident=n_ident,
        ts=t2,
        model_num_layers=6,
        model_mlp_width=64,
        contributor=None,
        hypothesis="tie hyp",
    )
    r_head = _record(ident=h_ident, ts=t1, model_num_layers=None, model_mlp_width=None)
    r_fb = _record(ident=f_ident_b, ts=t1, model_num_layers=None, model_mlp_width=None)
    r_fa = _record(ident=f_ident_a, ts=t1, model_num_layers=None, model_mlp_width=None)
    r_sup_b = _record(ident=s_ident_b, ts=t1, model_num_layers=None, model_mlp_width=None)
    r_sup_a = _record(ident=s_ident_a, ts=t1, model_num_layers=None, model_mlp_width=None)
    r_a = _record(ident=a_ident, ts=t1, model_num_layers=None, model_mlp_width=None)

    erratum = Erratum(
        id="fix-1",
        date=date(2026, 6, 2),
        title="Fix hypothesis",
        bug="wrong text",
        fixed_in="1234567",
        edits=[Edit(path="submission.natural_language_explanation", value="edited hyp")],
        records=[record_ref(r_old)],
    )
    users = {
        record_ref(r_old): "from-users",
        record_ref(r_same_ts): "ignored-users",
        record_ref(r_same_ts_tie): "tie-user",
    }
    claims = {
        id(r_old): "stale-claim-must-not-be-used",
        id(r_same_ts): "cached-claim",
        id(r_head): "",  # empty string is not None, must be preserved
    }

    models = tree.build_tree(
        [r_same_ts, r_same_ts_tie, r_old, unreviewed, r_sup_b, r_sup_a, r_fb, r_fa, r_head, r_a],
        errata=[erratum],
        users=users,
        claims=claims,
    )
    assert [m.name for m in models] == ["a/model", "b/model"]

    ma, mb = models
    assert ma.slug == "a--model"
    assert ma.href == model_href("a--model")
    assert ma.n_layers == 4  # layer 3 + 1 since model_num_layers is None
    assert ma.mlp_width is None
    assert len(ma.layers) == 1
    assert ma.layers[0].layer == 3
    assert ma.layers[0].href == layer_href("a--model", 3)

    assert mb.slug == "b--model"
    assert mb.href == model_href("b--model")
    assert mb.n_layers == 6  # max(0, 6, 4, 2+1)
    assert mb.mlp_width == 64
    assert len(mb.layers) == 1
    layer2 = mb.layers[0]
    assert layer2.model == "b/model"
    assert layer2.layer == 2
    assert layer2.href == layer_href("b--model", 2)

    # Order within layer: neuron, head, dict-a feature, dict-b feature, superpositions by id
    assert [(u.model, u.kind, u.dictionary, u.superposition_id, u.idx) for u in layer2.units] == [
        ("b/model", "mlp_neuron_pole", None, None, 5),
        ("b/model", "attn_head", None, None, 1),
        ("b/model", "dictionary_feature", "dict-a", None, 9),
        ("b/model", "dictionary_feature", "dict-b", None, 4),
        ("b/model", "superposition", None, "0123456789aa", 0),
        ("b/model", "superposition", None, "0123456789ab", 0),
    ]
    assert layer2.units[0].href == unit_href(n_ident)
    assert layer2.units[1].href == unit_href(h_ident)
    assert layer2.units[2].href == unit_href(f_ident_a)
    assert layer2.units[4].href == unit_href(s_ident_a)
    assert layer2.units[5].href == unit_href(s_ident_b)

    # Neuron unit has only positive standing (negative has no experiments)
    neuron_unit = layer2.units[0]
    assert list(neuron_unit.standings) == ["positive"]
    assert neuron_unit.standings["positive"].status == "VERIFIED"
    by_loaded = {e.loaded: e for e in neuron_unit.experiments}
    assert set(by_loaded) == {id(r_old), id(r_same_ts), id(r_same_ts_tie)}

    e_old = by_loaded[id(r_old)]
    e_new = by_loaded[id(r_same_ts)]
    e_tie = by_loaded[id(r_same_ts_tie)]
    assert e_old.is_latest is False
    assert e_new.is_latest is True  # first with max timestamp wins (> not >=)
    assert e_tie.is_latest is False
    assert e_old.errata == [erratum]
    assert len(e_old.edits) == 1
    assert e_old.record.submission.natural_language_explanation == "edited hyp"
    assert e_old.claim == tree.claim_of(e_old.record)
    assert e_old.user == "from-users"
    assert e_new.claim == "cached-claim"
    assert e_new.user == "alice"
    assert e_tie.user == "tie-user"
    assert e_tie.claim == tree.claim_of(r_same_ts_tie)
    assert e_old.id == experiment_id(e_old.record)

    # Empty string claim preserved when claim is not None
    head_exp = layer2.units[1].experiments[0]
    assert head_exp.claim == ""
    assert head_exp.user is None

    # Default users=None and claims=None work cleanly
    models_default = tree.build_tree([r_a], errata=[])
    assert models_default[0].layers[0].units[0].experiments[0].user is None
    assert models_default[0].layers[0].units[0].experiments[0].claim == tree.claim_of(r_a)


def test_false_discovery_rounding_and_filtering() -> None:
    assert tree.false_discovery([]) == {"claims": 0, "expected_false": 0.0, "rate": None}

    # Two native verified claims (one with 2 readings to verify min p_useful),
    # plus rejected native, verified feature, and verified superposition (all ignored).
    u_neuron = tree.UnitNode(
        "m",
        0,
        0,
        "n0",
        standings={
            "positive": Standing("VERIFIED", [_exp(p_useful=0.95), _exp(p_useful=0.81234)]),
            "negative": Standing("REJECTED", [_exp(p_useful=0.1)]),
        },
    )
    u_head = tree.UnitNode(
        "m",
        0,
        0,
        "h0",
        kind="attn_head",
        standings={"head": Standing("VERIFIED", [_exp(p_useful=0.87654)])},
    )
    u_feat = tree.UnitNode(
        "m",
        0,
        0,
        "f0",
        kind="dictionary_feature",
        standings={"feature": Standing("VERIFIED", [_exp(p_useful=0.5)])},
    )
    u_sup = tree.UnitNode(
        "m",
        0,
        0,
        "s0",
        kind="superposition",
        superposition_id="aaaaaaaaaaaa",
        standings={"superposition": Standing("VERIFIED", [_exp(p_useful=0.5)])},
    )
    model = tree.ModelNode(
        "m",
        "m",
        1,
        "m.html",
        layers=[tree.LayerNode("m", 0, "l0", units=[u_neuron, u_head, u_feat, u_sup])],
    )
    # expected_false = (1 - 0.81234) + (1 - 0.87654) = 0.31112 -> round(2) = 0.31
    # rate = 0.31112 / 2 = 0.15556 -> round(4) = 0.1556
    assert tree.false_discovery([model]) == {
        "claims": 2,
        "expected_false": 0.31,
        "rate": 0.1556,
    }
