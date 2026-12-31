"""A build's slim records are smaller than the records in the disk cache (#4805).

They hold no edge to a unit with no page, share corpus sources, and hold no field that the
build does not read.
"""

import pytest

from openinterpretability.builder.archive import wiki
from openinterpretability.builder.archive.build_archive import UNREAD, BuildArchive, archived_units
from openinterpretability.builder.archive.slim import SlimArchive, full_record, hand_over
from openinterpretability.builder.archive.slim_cache import SLIM_CACHE_ENV
from openinterpretability.builder.compiler import compile_site
from openinterpretability.builder.registry.circuits import circuit_edges
from openinterpretability.builder.registry.probe_facts import probe_facts
from openinterpretability.builder.registry.tree import build_tree
from openinterpretability.core.analysis.claim_tests import AdversarialTestResult
from openinterpretability.core.corpora import CorpusSource
from openinterpretability.core.identifiers import NeuronIdentifier
from openinterpretability.core.schemas import (
    CONFIRMATION_PROTOCOL,
    UNCONFIRMED,
    ExperimentProvenance,
    ReviewPolicy,
    SelfCheck,
)
from openinterpretability.core.wiring import Wiring, WiringEdge
from openinterpretability.planning.planner_states import states_of
from tests.test_builder_slim_exact import editing


def _edge(kind, layer, index):
    return WiringEdge(kind=kind, layer=layer, index=index, weight=0.5, channels={"in": -0.5})


def _wiring(method="weights", **kwargs):
    """A reading with edges to N8 (studied), N9 and H3 (not studied)."""
    edges = [_edge("mlp_neuron", 1, 8), _edge("mlp_neuron", 1, 9)]
    return Wiring(method=method, upstream_neurons=list(edges), downstream_neurons=list(edges),
                  downstream_heads=[_edge("attn_head", 1, 3)], **kwargs)  # fmt: skip


def _provenance(source):
    """The provenance of a scan whose corpus came from ``source``."""
    return ExperimentProvenance(
        dtype="float32", corpus="c", n_snippets=1, tokens_scanned=1,
        selection="manual", harness_version="0", corpus_source=source,
    )  # fmt: skip


def _self_check():
    """A self-check of one text."""
    return SelfCheck.model_validate(
        {"scale": 1.0, "activation_threshold": 0.25,
         "readings": [{"text": "a b", "predicted_active": True}]}
    )  # fmt: skip


def _record(record, idx, layer, model="org/m"):
    """``record`` for neuron ``idx``, with wiring in both places and its own corpus source."""
    ident = NeuronIdentifier(model_name=model, layer=layer, neuron_idx=idx, pole="positive")
    part = CorpusSource(dataset="d", files="*", documents=1, seed=0, max_chars=9, sha256="a" * 64)
    source = part.model_copy(update={"components": [part]})  # a blend, which is not hashable
    provenance = _provenance(source)
    sub = record.submission.model_copy(
        update={"identifier": ident, "wiring": _wiring(), "provenance": provenance,
                "self_check": _self_check(), "manifold": None}
    )  # fmt: skip
    verdict = record.verdict.model_copy(update={"wiring": _wiring("activations")})
    return record.model_copy(update={"submission": sub, "verdict": verdict})


@pytest.fixture
def wiki_dir(record, tmp_path, monkeypatch):
    """A registry of N7 in layer 0 and N8 in layer 1, with an empty slim cache."""
    monkeypatch.setenv(SLIM_CACHE_ENV, str(tmp_path / "slim.sqlite"))
    root = tmp_path / "wiki"
    for r in (_record(record, 7, 0), _record(record, 8, 1)):
        path = wiki.archive_path(root, r)
        path.parent.mkdir(parents=True)
        path.write_text(r.model_dump_json())
    return root


def _load(wiki_dir, archive):
    return [r for _, r in wiki.load_archive_paths(wiki_dir, keep=archive)]


def _edges(wiki_dir, archive):
    """The circuit edges of a build that loads the registry with ``archive``."""
    records = _load(wiki_dir, archive)
    [model] = build_tree(records, [], None, archive.claims)
    experiments = [e for la in model.layers for u in la.units for e in u.experiments]
    hand_over(records, experiments, archive.paths)
    for e in experiments:
        e.circuit_wiring = getattr(archive, "wiring", {}).get(e.loaded, ())
    found = [
        (
            c.source.href,
            c.target.href,
            [(r.method, r.weight, r.channels, r.backfilled) for r in c.readings],
        )
        for c in circuit_edges(model, {})
    ]
    return found, experiments


def test_a_build_keeps_the_same_circuit_edges(wiki_dir):
    plain, _ = _edges(wiki_dir, SlimArchive([]))
    trimmed, experiments = _edges(wiki_dir, BuildArchive([], archived_units(wiki_dir)))
    assert trimmed == plain and plain
    full = full_record(experiments[0])  # a unit's page shows every edge
    assert [e.index for e in full.submission.wiring.upstream_neurons] == [8, 9]


def test_only_edges_to_archived_units_stay_in_every_list(wiki_dir):
    units = archived_units(wiki_dir)
    assert units == {("org--m", "mlp_neuron", 0, 7), ("org--m", "mlp_neuron", 1, 8)}
    for _ in range(2):  # parsed from the file, then read from the disk cache
        archive = BuildArchive([], units)
        for r in _load(wiki_dir, archive):
            assert r.submission.wiring is None and r.verdict.wiring is None
            assert len(archive.wiring[id(r)]) == 2
            for w in map(Wiring.model_validate_json, archive.wiring[id(r)]):
                assert [e.index for e in w.upstream_neurons] == [8]
                assert [e.index for e in w.downstream_neurons] == [8]
                assert w.downstream_heads == []
                assert w.upstream_heads is None  # still "not supported", not "no edges"


def test_an_edge_must_match_its_model_kind_layer_and_index(wiki_dir):
    units = {("org--m", "attn_head", 1, 8), ("org--m", "mlp_neuron", 0, 8),
             ("org--x", "mlp_neuron", 1, 8), ("org--m", "attn_head", 1, 3)}  # fmt: skip
    archive = BuildArchive([], units)
    for r in _load(wiki_dir, archive):
        w = Wiring.model_validate_json(archive.wiring[id(r)][0])
        assert w.upstream_neurons == []
        assert [e.index for e in w.downstream_heads] == [3]


def test_the_disk_cache_keeps_every_edge(wiki_dir):
    _load(wiki_dir, BuildArchive([], set()))  # this load fills the cache
    for r in _load(wiki_dir, SlimArchive([])):
        assert len(r.submission.wiring.upstream_neurons) == 2
        assert len(r.verdict.wiring.downstream_heads) == 1


def test_equal_corpus_sources_are_one_object(wiki_dir):
    one, two = _load(wiki_dir, BuildArchive([], set()))
    assert one.submission.provenance.corpus_source is two.submission.provenance.corpus_source
    assert one.submission.provenance.corpus_source.dataset == "d"
    one, two = _load(wiki_dir, SlimArchive([]))
    assert one.submission.provenance.corpus_source is not two.submission.provenance.corpus_source


def test_different_corpus_sources_stay_apart(record, tmp_path):
    archive = BuildArchive([], set())
    held = []
    for idx, seed in ((7, 0), (8, 1)):
        r = _record(record, idx, 0)
        source = r.submission.provenance.corpus_source.model_copy(update={"seed": seed})
        provenance = r.submission.provenance.model_copy(update={"corpus_source": source})
        r = r.model_copy(update={"submission": r.submission.model_copy(
            update={"provenance": provenance})})  # fmt: skip
        one = archive(tmp_path / f"{idx}.json", r)
        archive.settle(one)
        held.append(one.submission.provenance.corpus_source)
    assert [s.seed for s in held] == [0, 1] and len(archive.sources) == 2


def test_a_record_held_in_full_keeps_every_edge(wiki_dir, record):
    archive = BuildArchive([editing(_record(record, 7, 0))], set())
    records = _load(wiki_dir, archive)
    assert len(records) == 2 and archive.paths == {}
    assert all(len(r.submission.wiring.upstream_neurons) == 2 for r in records)


def test_the_unread_fields_are_dropped_but_kept_in_the_cache_and_in_full(wiki_dir):
    assert UNREAD == ("self_check", "manifold")
    for _ in range(2):  # parsed from the file, then read from the disk cache
        for r in _load(wiki_dir, BuildArchive([], set())):
            assert r.submission.self_check is None and r.submission.manifold is None
    records = _load(wiki_dir, SlimArchive([]))  # what the cache keeps
    assert all(r.submission.self_check == _self_check() for r in records)
    records = _load(wiki_dir, archive := BuildArchive([], set()))
    [model] = build_tree(records, [], None, archive.claims)
    experiments = [e for la in model.layers for u in la.units for e in u.experiments]
    hand_over(records, experiments, archive.paths)
    assert full_record(experiments[0]).submission.self_check == _self_check()  # a unit's page


def test_a_record_held_in_full_keeps_the_unread_fields(wiki_dir, record):
    archive = BuildArchive([editing(_record(record, 7, 0))], set())
    held = [r for r in _load(wiki_dir, archive) if r.submission.identifier.neuron_idx == 7]
    assert held[0].submission.self_check == _self_check()


def test_a_record_with_no_wiring_and_no_source_is_not_changed(record, tmp_path):
    sub = record.submission.model_copy(update={"wiring": None, "self_check": None})
    for provenance in (None, _provenance(None)):
        bare = record.model_copy(
            update={"submission": sub.model_copy(update={"provenance": provenance}),
                    "verdict": record.verdict.model_copy(update={"wiring": None})}
        )  # fmt: skip
        archive = BuildArchive([], set())
        held = archive(tmp_path / "r.json", bare)
        before = held.model_dump(exclude={"verdict": {"adversarial_test_results"}})
        archive.settle(held)
        after = held.model_dump(exclude={"verdict": {"adversarial_test_results"}})
        assert after == before and archive.sources == {}


def test_the_probe_results_leave_a_slim_record_and_their_facts_stay(wiki_dir):
    full = _load(wiki_dir, None)
    assert all(r.verdict.adversarial_test_results for r in full)
    for _ in range(2):  # parsed from the file, then read from the disk cache
        archive = BuildArchive([], set())
        records = _load(wiki_dir, archive)
        assert all(r.verdict.adversarial_test_results == [] for r in records)
        assert [archive.facts[id(r)] for r in records] == [probe_facts(r) for r in full]
    records = _load(wiki_dir, SlimArchive([]))  # what the cache keeps
    assert [r.verdict.adversarial_test_results for r in records] == [
        r.verdict.adversarial_test_results for r in full
    ]


def test_a_unit_page_loads_the_probe_results_in_full(wiki_dir):
    records = _load(wiki_dir, archive := BuildArchive([], set()))
    [model] = build_tree(records, [], None, archive.claims, archive.facts)
    experiments = [e for la in model.layers for u in la.units for e in u.experiments]
    hand_over(records, experiments, archive.paths)
    assert all(e.record.verdict.adversarial_test_results == [] for e in experiments)
    assert all(full_record(e).verdict.adversarial_test_results for e in experiments)


def test_a_record_held_in_full_keeps_its_probe_results(wiki_dir, record):
    archive = BuildArchive([editing(_record(record, 7, 0))], set())
    held = [r for r in _load(wiki_dir, archive) if r.submission.identifier.neuron_idx == 7]
    assert held[0].verdict.adversarial_test_results and id(held[0]) not in archive.facts


def _tree(records, archive=None):
    """Each experiment's id, significance and reuse link in a tree of ``records``."""
    facts = archive.facts if archive else None
    return [
        (e.id, e.sig, e.reuses)
        for m in build_tree(records, [], None, None, facts)
        for la in m.layers for u in la.units for e in u.experiments
    ]  # fmt: skip


def test_the_tree_and_the_planner_read_the_facts_as_the_probes(record, tmp_path, monkeypatch):
    """A slim record without probes gives the same tree and standings as the full record."""
    monkeypatch.setenv(SLIM_CACHE_ENV, str(tmp_path / "slim.sqlite"))
    root = tmp_path / "wiki"
    probes = [
        AdversarialTestResult(kind="hard_negative", prompt=f"n{i}", passed=i % 3 > 0,
                              expected_active=False)
        for i in range(8)
    ] + [
        AdversarialTestResult(kind="positive_holdout", prompt=f"p{i}", passed=True,
                              expected_active=True)
        for i in range(6)
    ]  # fmt: skip
    base = _record(record, 7, 0)
    # Under the confirmation protocol, a re-review of the same probes confirms nothing.
    policy = ReviewPolicy(protocol_version=CONFIRMATION_PROTOCOL)
    for hours in (0, 1):  # a re-review of the same probes, an hour later
        verdict = base.verdict.model_copy(update={
            "adversarial_test_results": probes, "status": "VERIFIED", "policy": policy,
            "timestamp": base.verdict.timestamp.replace(hour=hours + 1),
        })  # fmt: skip
        r = base.model_copy(update={"verdict": verdict})
        path = wiki.archive_path(root, r)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(r.model_dump_json())
    full_pairs = list(wiki.load_archive_paths(root))
    archive = BuildArchive([], set())
    slim_pairs = list(wiki.load_archive_paths(root, keep=archive))
    plain = _tree([r for _, r in full_pairs])
    assert plain == _tree([r for _, r in slim_pairs], archive)
    assert plain[1][2] == plain[0][0]  # the later one reuses the earlier probe set
    assert plain[0][1].negatives.raw == 8
    expected = states_of(full_pairs, [])
    found = states_of(slim_pairs, [], facts=archive.facts)

    def view(states):
        return {k: (s.standing[0], s.standing[1].verdict.timestamp, s.contested)
                for k, s in states.items()}  # fmt: skip

    assert view(found) == view(expected)
    assert [status for status, *_ in view(found).values()] == [UNCONFIRMED]


def test_packed_wiring_keeps_the_same_circuit_pages(wiki_dir, tmp_path):
    pages = []
    for folder, archive in (
        ("plain", SlimArchive([])),
        ("packed", BuildArchive([], archived_units(wiki_dir))),
    ):
        out = tmp_path / folder
        compile_site(_load(wiki_dir, archive), out, archive=archive)
        pages.append(
            {
                p.relative_to(out): p.read_bytes()
                for p in out.rglob("*.html")
                if "circuit" in str(p.relative_to(out))
            }
        )
    assert pages[0] and pages[0] == pages[1]


@pytest.mark.parametrize("warm", [False, True])
def test_compact_records_keep_the_tree_and_archive_keys(wiki_dir, warm):
    from openinterpretability.builder.archive.packed_record import PackedRecord
    from openinterpretability.builder.tracked import digest

    units = archived_units(wiki_dir)
    archive = BuildArchive([], units)
    archive.compact = True
    if warm:
        _load(wiki_dir, SlimArchive([]))
    records = _load(wiki_dir, archive)
    plain = BuildArchive([], units)
    expected = _load(wiki_dir, plain)
    assert len(records) == 2
    for index in (archive.paths, archive.claims, archive.wiring, archive.facts):
        assert set(index) == {id(r) for r in records}
    for packed, original in zip(records, expected, strict=True):
        assert isinstance(packed, PackedRecord)
        assert packed.unpack() == original
        assert packed.submission.identifier == original.submission.identifier
        assert digest(packed) == digest(original)
        for name in ("paths", "claims", "wiring", "facts"):
            assert getattr(archive, name)[id(packed)] == getattr(plain, name)[id(original)]
    assert _tree(records, archive) == _tree(expected, plain)


def test_compact_archive_keeps_edited_records_in_full(wiki_dir, record):
    archive = BuildArchive([editing(_record(record, 7, 0))], set())
    archive.compact = True
    records = _load(wiki_dir, archive)
    assert archive.paths == archive.facts == archive.wiring == archive.claims == {}
    assert all(r.verdict.adversarial_test_results for r in records)


def test_compact_scrub_replaces_personal_data_without_changing_source(record):
    from openinterpretability.builder.archive.packed_record import PackedRecord
    from openinterpretability.builder.archive.registry_pii import scrub_record
    from tests.test_builder_slim_exact import EMAIL

    sub = record.submission.model_copy(update={"natural_language_explanation": EMAIL})
    original = record.model_copy(update={"submission": sub})
    packed = PackedRecord.pack(original)
    clean = scrub_record(packed)
    assert isinstance(clean, PackedRecord)
    assert clean.unpack() == scrub_record(original)
    assert EMAIL not in clean.submission.natural_language_explanation
    assert packed.submission.natural_language_explanation == EMAIL


def test_compact_cache_evicts_old_readings(record):
    from openinterpretability.builder.archive.packed_record import PackedRecord

    first = PackedRecord.pack(record)
    decoded = first.unpack()
    assert first.unpack() is decoded
    for i in range(64):
        verdict = record.verdict.model_copy(update={"notes": str(i)})
        PackedRecord.pack(record.model_copy(update={"verdict": verdict})).unpack()
    assert first.unpack() == decoded and first.unpack() is not decoded


def test_redaction_can_collapse_two_prompts(record):
    from openinterpretability.builder.archive.packed_record import PackedRecord
    from openinterpretability.builder.archive.registry_pii import scrub_record

    pair = record.submission.counterfactuals[0].model_copy(
        update={
            "base_prompt": "Call jane.doe@somemail.org",
            "counterfactual_prompt": "Call john.doe@somemail.org",
        }
    )
    sub = record.submission.model_copy(update={"counterfactuals": [pair]})
    original = record.model_copy(update={"submission": sub})
    clean = scrub_record(PackedRecord.pack(original))
    assert not isinstance(clean, PackedRecord)
    shown = clean.submission.counterfactuals[0]
    assert shown.base_prompt == shown.counterfactual_prompt
    assert "somemail" not in shown.base_prompt
    assert clean == scrub_record(original)


def test_no_redaction_keeps_the_packed_record(record, monkeypatch):
    from openinterpretability.builder.archive import registry_pii
    from openinterpretability.builder.archive.packed_record import PackedRecord

    packed = PackedRecord.pack(record)
    monkeypatch.setattr(registry_pii, "scrub", lambda value: value)
    assert registry_pii.scrub_record(packed) is packed
