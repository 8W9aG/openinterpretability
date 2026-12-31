"""Clusters of a head's top (query, key) pairs in Q, K and O (harness/head_clusters.py, #8936)."""

import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, Qwen2Config, Qwen2ForCausalLM

from openinterpretability.agents.proposer_profiles import format_head_clusters, format_head_profile
from openinterpretability.core.profiles import ClusterPair, ClusterScore, HeadCluster, HeadClusters
from openinterpretability.core.schemas import ActivatingExample, HeadProfile
from openinterpretability.harness import head_clusters as hc
from openinterpretability.harness.heads import scan_head
from openinterpretability.harness.hooks import NeuronHookRunner
from tests.conftest import FakeTokenizer
from tests.test_head_audit import HEAD

TEXTS = [
    "abcabc defdef",
    "hello hello world",
    "zyxw vuts",
    "quoted 'text' here",
    "mixed Case 123",
    "aaaa bbbb cccc",
    "the cat sat on",
    "one two three",
    "x = y + z",
    "a, b; c.",
]


@pytest.fixture
def runner(tiny_gpt2):
    tiny_gpt2.set_attn_implementation("eager")
    return NeuronHookRunner(tiny_gpt2, FakeTokenizer())


def neox() -> NeuronHookRunner:
    torch.manual_seed(0)
    config = GPTNeoXConfig(
        vocab_size=300, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=64, attn_implementation="eager",
    )  # fmt: skip
    return NeuronHookRunner(GPTNeoXForCausalLM(config).eval(), FakeTokenizer())


def qwen() -> NeuronHookRunner:
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=300, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        attn_implementation="eager",
    )  # fmt: skip
    return NeuronHookRunner(Qwen2ForCausalLM(config).eval(), FakeTokenizer())


def example(text: str, peak: int) -> ActivatingExample:
    tokens = FakeTokenizer().encode(text)
    acts = [0.0] * len(tokens)
    acts[peak] = 1.0
    return ActivatingExample(
        text=text, tokens=[str(t) for t in tokens], activations=acts, max_activation=1.0,
        max_token_index=peak,
    )  # fmt: skip


def examples() -> list[ActivatingExample]:
    return [example(t, len(t) - 1) for t in TEXTS]


def blobs(centres, n=12, spread=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.cat(
        [torch.tensor(c) + spread * torch.randn(n, len(c), generator=g) for c in centres]
    )


# -- the projections -----------------------------------------------------------------


def _captured(module, run):
    out = []
    handle = module.register_forward_hook(lambda _m, _a, o: out.append(o.detach()))
    try:
        run()
    finally:
        handle.remove()
    return out[-1][0]


def test_gpt2_projections_match_the_fused_projection(runner, tiny_gpt2):
    block = tiny_gpt2.transformer.h[1]
    norm = _captured(block.ln_1, lambda: runner.forward(runner.encode("hello world")))
    qkv = _captured(block.attn.c_attn, lambda: runner.forward(runner.encode("hello world")))
    proj = hc.head_projections(runner, 1, 1)
    d = 16
    for i, c in enumerate(("q", "k", "v")):
        expected = qkv[:, i * 32 + d : i * 32 + 2 * d]
        assert torch.allclose(hc._apply(proj[c], norm), expected, atol=1e-5)


def test_neox_projections_take_each_heads_interleaved_rows():
    run = neox()
    block = run.layers[1]
    text = "hello world"
    norm = _captured(block.input_layernorm, lambda: run.forward(run.encode(text)))
    qkv = _captured(block.attention.query_key_value, lambda: run.forward(run.encode(text)))
    qkv = qkv.view(qkv.shape[0], 4, 3, 8)
    proj = hc.head_projections(run, 1, 2)
    for i, c in enumerate(("q", "k", "v")):
        assert torch.allclose(hc._apply(proj[c], norm), qkv[:, 2, i], atol=1e-5)


def test_grouped_query_heads_share_their_key_and_value_rows():
    run = qwen()
    block = run.layers[1]
    text = "hello world"
    norm = _captured(block.input_layernorm, lambda: run.forward(run.encode(text)))
    k = _captured(block.self_attn.k_proj, lambda: run.forward(run.encode(text)))
    q = _captured(block.self_attn.q_proj, lambda: run.forward(run.encode(text)))
    for head in (2, 3):  # both read key head 1
        proj = hc.head_projections(run, 1, head)
        assert torch.allclose(hc._apply(proj["k"], norm), k[:, 8:16], atol=1e-5)
        assert torch.allclose(
            hc._apply(proj["q"], norm), q[:, head * 8 : (head + 1) * 8], atol=1e-5
        )
    assert hc.head_projections(run, 1, 0)["q"][1] is not None  # Qwen2 has q/k/v biases


def test_a_projection_without_a_bias_adds_none(runner, monkeypatch):
    attn = runner.layers[1].attn.c_attn
    monkeypatch.setattr(attn, "bias", None)
    assert all(b is None for _, b in hc.head_projections(runner, 1, 0).values())
    weight = torch.ones(1, 2)
    assert torch.equal(hc._apply((weight, None), torch.ones(3, 2)), torch.full((3, 1), 2.0))


def test_an_unknown_attention_has_no_projections(runner, monkeypatch):

    monkeypatch.setattr(hc, "_qkv_modules", lambda block, n: None)
    assert hc.head_projections(runner, 1, 0) is None
    monkeypatch.undo()
    from openinterpretability.core.exceptions import ArchitectureNotSupportedError

    def unsupported(layer):
        raise ArchitectureNotSupportedError("no")

    monkeypatch.setattr(runner, "head_dim", unsupported)
    assert hc.head_projections(runner, 1, 0) is None


# -- the pairs -----------------------------------------------------------------------


def test_the_os_of_all_keys_sum_to_the_heads_write_at_the_query(runner):
    ex = example("hello there world", 10)
    vectors, pairs = hc.pair_vectors(runner, 1, 1, [ex], keys_per_example=11)
    z = runner.head_outputs(ex.text, 1)[0, 10, 1]
    write = runner.head_output_weights(1, 1).float() @ z.float()
    assert torch.allclose(vectors["o"].sum(0), write, atol=1e-4)
    assert len(pairs["k"]) == len(pairs["o"]) == 11 and len(pairs["q"]) == 1
    assert vectors["q"].shape == (1, 16) and vectors["k"].shape == (11, 16)


def test_the_keys_are_those_with_the_highest_weighted_write(runner):
    ex = example("hello there world", 10)
    vectors, pairs = hc.pair_vectors(runner, 1, 1, [ex], keys_per_example=3)
    every, _ = hc.pair_vectors(runner, 1, 1, [ex], keys_per_example=11)
    top = every["o"].norm(dim=1).topk(3).values
    assert torch.allclose(vectors["o"].norm(dim=1), top, atol=1e-6)
    assert pairs["q"][0] == pairs["k"][0]  # a query's pair is its top key's
    assert len({p.query for p in pairs["k"]}) == 1 and pairs["k"][0].context.endswith(
        pairs["k"][0].query
    )


def test_a_long_context_is_cut_to_its_end(runner):
    pair = hc._pair(runner, [8] * 100, 99, 0)
    assert pair.context == "…" + "h" * hc.CONTEXT_CHARS
    assert hc._pair(runner, [8, 9], 1, 0) == ClusterPair(query="i", key="h", context="hi")
    exact = hc._pair(runner, [8] * hc.CONTEXT_CHARS, hc.CONTEXT_CHARS - 1, 0)
    assert exact.context == "h" * hc.CONTEXT_CHARS  # at the limit, nothing is cut


def test_an_unsupported_head_or_norm_gives_no_pairs(runner, monkeypatch):
    monkeypatch.setattr(hc, "head_projections", lambda *a: None)
    assert hc.pair_vectors(runner, 1, 1, examples()) is None
    assert hc.head_clusters(runner, 1, 1, examples()) is None
    monkeypatch.undo()
    monkeypatch.setattr(hc, "_norm", lambda *a: None)
    assert hc.pair_vectors(runner, 1, 1, examples()) is None


# -- the scores ----------------------------------------------------------------------


def test_pca_keeps_the_top_components_centred():
    x = blobs([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]).double()
    out = hc.pca(x, 2)
    assert out.shape == (24, 2)
    assert torch.allclose(out.mean(0), torch.zeros(2, dtype=out.dtype), atol=1e-9)
    assert out[:, 0].abs().min() > 2  # the first component is the split
    assert hc.pca(x, 9).shape == (24, 3)


def test_kmeans_separates_three_blobs():
    x = blobs([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]]).double()
    labels = hc.kmeans(x, 3, torch.Generator().manual_seed(0))
    assert all(len(labels[i * 12 : (i + 1) * 12].unique()) == 1 for i in range(3))
    assert len(labels.unique()) == 3


def test_kmeans_picks_the_best_start(monkeypatch):
    x = torch.tensor([[0.0], [0.1], [10.0], [10.1]]).double()
    starts = iter([torch.tensor([[0.0], [0.1]]).double(), torch.tensor([[0.0], [10.0]]).double()])
    monkeypatch.setattr(hc, "_plus_plus", lambda x, k, g: next(starts))
    monkeypatch.setattr(hc, "KMEANS_STARTS", 2)
    monkeypatch.setattr(hc, "KMEANS_STEPS", 0)  # each start's labels are its own
    assert hc.kmeans(x, 2, torch.Generator()).tolist() == [0, 0, 1, 1]


def test_kmeans_keeps_the_centre_of_an_empty_cluster(monkeypatch):
    x = torch.tensor([[0.0], [1.0]]).double()
    monkeypatch.setattr(
        hc, "_plus_plus", lambda x, k, g: torch.tensor([[0.0], [1.0], [9.0]]).double()
    )
    assert sorted(hc.kmeans(x, 3, torch.Generator()).tolist()) == [0, 1]


def test_plus_plus_draws_distinct_centres_and_survives_identical_points():
    x = blobs([[0.0], [9.0]], n=5).double()
    centres = hc._plus_plus(x, 2, torch.Generator().manual_seed(1))
    assert abs(float(centres[0] - centres[1])) > 5
    same = torch.zeros(4, 2).double()
    assert hc._plus_plus(same, 3, torch.Generator()).shape == (3, 2)


def test_the_starts_come_from_the_generator_alone():
    x = torch.arange(100.0).double()[:, None]
    torch.manual_seed(1)
    first = hc._plus_plus(x, 2, torch.Generator().manual_seed(0))
    torch.manual_seed(2)
    assert torch.equal(hc._plus_plus(x, 2, torch.Generator().manual_seed(0)), first)


def test_the_null_passes_its_generator_to_k_means(monkeypatch):
    seen = []
    monkeypatch.setattr(hc, "cluster_score", lambda x, g: seen.append(g) or (0.0, 2, None))
    generator = torch.Generator().manual_seed(0)
    hc.elliptical_null(blobs([[0.0, 0.0]], n=10).double(), 2, generator)
    assert seen == [generator, generator]


def test_silhouette_edge_cases():
    x = torch.tensor([[0.0], [0.0], [3.0]]).double()
    assert hc.silhouette(x, torch.tensor([0, 0, 1])) == pytest.approx(2 / 3)  # a singleton is 0
    assert hc.silhouette(x, torch.tensor([0, 0, 0])) == -1.0
    assert hc.silhouette(torch.zeros(4, 1).double(), torch.tensor([0, 0, 1, 1])) == 0.0
    y = torch.tensor([[0.0], [1.0], [3.0], [6.0]]).double()  # a = 1, b = 4.5 for the first
    s = hc.silhouette(y, torch.tensor([0, 0, 1, 1]))
    assert s == pytest.approx(
        ((1 - 1 / 4.5) + (1 - 1 / 3.5) + (2.5 - 3) / 3 + (1 - 3 / 5.5)) / 4, abs=1e-6
    )


def test_cluster_score_finds_the_number_of_blobs():
    x = blobs([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]]).double()
    score, k, labels = hc.cluster_score(x, torch.Generator().manual_seed(0))
    assert k == 3 and score > 0.9 and len(labels.unique()) == 3


def test_a_split_with_a_tiny_cluster_does_not_count():
    x = torch.cat([blobs([[0.0, 0.0]], n=30), torch.tensor([[50.0, 50.0]])]).double()
    score, k, labels = hc.cluster_score(x, torch.Generator().manual_seed(0))
    assert int(torch.bincount(labels).min()) >= hc.smallest_cluster(31) or score == -1.0
    assert score < 0.9  # the outlier alone would give a silhouette near 1
    assert hc.cluster_score(torch.zeros(5, 2).double(), torch.Generator())[0] == -1.0


def test_the_smallest_cluster_is_a_share_with_a_floor():
    assert [hc.smallest_cluster(n) for n in (10, 30, 31, 60, 61)] == [3, 3, 4, 6, 7]


def test_a_heavy_tailed_cloud_does_not_beat_the_elliptical_null():
    g = torch.Generator().manual_seed(5)
    direction = torch.randn(60, 3, generator=g).double()
    radius = torch.distributions.Exponential(0.3).sample((60, 1)).double() ** 2
    x = direction / direction.norm(dim=1, keepdim=True) * radius
    assert hc.cluster_score(x, g)[0] <= hc.elliptical_null(x, 30, g)


def test_cluster_score_keeps_the_first_k_on_a_tie(monkeypatch):
    monkeypatch.setattr(hc, "silhouette", lambda x, labels: 0.5)
    _, k, _ = hc.cluster_score(blobs([[0.0], [5.0]]).double(), torch.Generator())
    assert k == 2


def test_blobs_beat_the_elliptical_null_and_a_gaussian_does_not():
    g = torch.Generator().manual_seed(0)
    x = blobs([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], n=15).double()
    assert hc.cluster_score(x, g)[0] > hc.elliptical_null(x, 20, g)
    noise = torch.randn(30, 3, generator=torch.Generator().manual_seed(3)).double()
    assert hc.cluster_score(noise, g)[0] <= hc.elliptical_null(noise, 20, g)


def test_the_null_is_the_95th_percentile(monkeypatch):
    scores = iter([float(i) / 100 for i in range(1, 21)])
    monkeypatch.setattr(hc, "cluster_score", lambda x, g: (next(scores), 2, None))
    null = hc.elliptical_null(torch.randn(10, 2).double(), 20, torch.Generator())
    assert null == pytest.approx(
        torch.tensor([i / 100 for i in range(1, 21)]).quantile(0.95).item()
    )


# -- the clusters --------------------------------------------------------------------


def test_too_few_examples_give_no_clusters(runner):
    assert hc.head_clusters(runner, 1, 1, examples()[: hc.MIN_QUERIES - 1]) is None


def _fixed_scores(monkeypatch, scores: dict[str, float], null: float):
    calls = iter(["q", "k", "o"])

    def score(x, g):
        labels = torch.zeros(len(x), dtype=torch.long)
        labels[: len(x) // 3] = 1
        return scores[next(calls)], 2, labels

    monkeypatch.setattr(hc, "cluster_score", score)
    monkeypatch.setattr(hc, "elliptical_null", lambda x, draws, g: null)


def test_the_clusters_come_from_the_set_furthest_above_its_null(runner, monkeypatch):
    _fixed_scores(monkeypatch, {"q": 0.5, "k": 0.8, "o": 0.6}, 0.4)
    found = hc.head_clusters(runner, 1, 1, examples(), null_draws=7, seed=3)
    assert found.clustered == "k" and found.pairs == 30 and found.null_draws == 7
    assert [s.vectors for s in found.scores] == ["q", "k", "o"]
    assert [c.size for c in found.clusters] == [20, 10]  # largest first
    assert all(len(c.examples) == hc.SHOWN for c in found.clusters)


def test_no_set_above_its_null_gives_no_clusters(runner, monkeypatch):
    _fixed_scores(monkeypatch, {"q": 0.5, "k": 0.4, "o": 0.3}, 0.5)
    found = hc.head_clusters(runner, 1, 1, examples())
    assert found.clustered is None and found.clusters == []
    assert not any(s.above_null for s in found.scores)


def test_a_cluster_shows_the_pairs_nearest_its_centre():
    x = torch.tensor([[0.0], [0.1], [0.2], [3.0], [10.0]]).double()
    pairs = [ClusterPair(query=str(i), key="k", context="c") for i in range(5)]
    out = hc._clusters(x, torch.tensor([0, 0, 0, 0, 1]), pairs)
    assert [c.size for c in out] == [4, 1]
    assert [p.query for p in out[0].examples] == ["2", "1", "0"]  # the centre is 0.825
    y = torch.tensor([[0.0, 10.0], [3.0, 10.0], [-3.0, 10.0], [0.0, 14.0]]).double()
    out = hc._clusters(y, torch.zeros(4, dtype=torch.long), pairs[:4])
    assert [p.query for p in out[0].examples] == ["0", "3", "1"]  # the centre is (0, 11)


def test_each_query_gets_the_keys_asked_for(runner):
    found = hc.head_clusters(runner, 1, 1, examples(), keys_per_example=1, null_draws=2)
    assert found.pairs == len(TEXTS) and found.keys_per_example == 1


def test_a_scan_needs_a_tokenizer(runner, monkeypatch):
    monkeypatch.setattr(runner, "tokenizer", None)
    with pytest.raises(ValueError, match="^scan_head requires a tokenizer$"):
        scan_head(runner, TEXTS, HEAD)


def test_a_scan_has_its_documented_defaults(runner):
    scan = scan_head(runner, TEXTS, HEAD, k=2)
    profile = scan.profile
    assert (profile.pattern_sequences, profile.pattern_length, profile.pattern_seed) == (16, 32, 0)


def test_a_scan_cuts_each_text_into_windows(runner):
    whole = scan_head(runner, TEXTS, HEAD, k=2, pattern_sequences=2, pattern_length=6)
    cut = scan_head(
        runner, TEXTS, HEAD, k=2, window_tokens=4, pattern_sequences=2, pattern_length=6
    )
    assert whole.windows == len(TEXTS) < cut.windows


def test_a_scan_fills_the_profile_and_the_proposer_sees_it(runner):
    scan = scan_head(runner, TEXTS, HEAD, k=10, pattern_sequences=2, pattern_length=6)
    assert len(scan.examples) == 10 and scan.windows == len(TEXTS)
    found = scan.profile.clusters
    assert found is not None and 10 <= found.pairs <= 30 and len(found.scores) == 3
    note = format_head_profile(scan.profile)
    assert f"Clusters of the top {found.pairs} (query, key) pairs" in note


# -- the proposer's note ---------------------------------------------------------------


def _profile(clusters):
    return HeadProfile(
        mean_output=[0.0], mean_tokens=1, previous_token_score=0.1, duplicate_token_score=0.2,
        induction_score=0.3, pattern_sequences=1, pattern_length=2, pattern_seed=0,
        clusters=clusters,
    )  # fmt: skip


def _clusters(clustered):
    pair = ClusterPair(query=" be", key=" not", context="may not be")
    return HeadClusters(
        pairs=30, keys_per_example=3, components=3, null_draws=50, seed=0,
        scores=[ClusterScore(vectors="q", score=0.6, null=0.4, k=2),
                ClusterScore(vectors="o", score=0.3, null=0.4, k=3)],
        clustered=clustered,
        clusters=[HeadCluster(size=20, examples=[pair]), HeadCluster(size=10, examples=[pair])]
        if clustered else [],
    )  # fmt: skip


def test_the_note_lists_each_cluster_when_a_set_splits():
    assert format_head_clusters(_profile(None)) == ""
    plain = format_head_clusters(_profile(_clusters(None)))
    assert plain == (
        "Clusters of the top 30 (query, key) pairs (best k-means silhouette in the top 3 "
        "principal components, against the 95th percentile of a one-cloud null): Q 0.60 "
        "(null 0.40), O 0.30 (null 0.40). No set splits above its null.\n"
    )
    split = format_head_clusters(_profile(_clusters("q"))).splitlines()
    assert split[0].endswith(
        "Q splits into 2 clusters. Most heads split this way, so this is a hint to check, "
        "not a finding: if the clusters differ in kind, the claim should cover each one or "
        "name the one it covers. The pairs nearest each cluster's centre (query <- key in "
        "context):"
    )
    assert split[1] == "  cluster 1 (20 pairs): ' be' <- ' not' in 'may not be'"
    assert split[2].startswith("  cluster 2 (10 pairs)") and len(split) == 3


def test_a_score_is_above_its_null_only_when_higher():
    assert ClusterScore(vectors="q", score=0.5, null=0.4, k=2).above_null
    assert not ClusterScore(vectors="q", score=0.4, null=0.4, k=2).above_null


# -- the wiki page ---------------------------------------------------------------------


@pytest.mark.parametrize("clustered", ["q", None])
def test_the_experiment_page_reports_the_scores(tmp_path, clustered):
    from openinterpretability.builder.archive.wiki import experiment_page_text
    from openinterpretability.core.schemas import HeadIdentifier
    from tests.test_builder_wiki_exact import _record

    record = _record(ident=HeadIdentifier(model_name="org/m", layer=4, head_idx=2))
    profile = record.submission.head_profile.model_copy(update={"clusters": _clusters(clustered)})
    submission = record.submission.model_copy(update={"head_profile": profile})
    text = experiment_page_text(record.model_copy(update={"submission": submission}), tmp_path)
    line = next(x for x in text.splitlines() if x.startswith("- **Top-pair clusters**"))
    assert "(30 top (query, key) pairs;" in line
    assert "Q 0.60 (null 0.40), O 0.30 (null 0.40). " in line
    tail = (
        "Q splits into 2 clusters of 20, 10 pairs" if clustered else "No set splits above its null"
    )
    assert line.endswith(tail)


def test_a_page_without_clusters_has_no_line(tmp_path):
    from openinterpretability.builder.archive.wiki import experiment_page_text
    from openinterpretability.core.schemas import HeadIdentifier
    from tests.test_builder_wiki_exact import _record

    record = _record(ident=HeadIdentifier(model_name="org/m", layer=4, head_idx=2))
    assert "Top-pair clusters" not in experiment_page_text(record, tmp_path)
