"""Detection, fuzzing and embedding scores on held-out windows (Delphi-style)."""

import json
import random
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability.agents.judge import (
    DetectionAnswer,
    ExplanationJudge,
    FuzzingAnswer,
    ScoringTask,
    TaskWindow,
    answered,
)
from openinterpretability.cli import cli
from openinterpretability.core.analysis.explanation import ExplanationScores, ScoredWindow
from openinterpretability.core.schemas import AuditRecord, NeuronIdentifier
from openinterpretability.harness.explanation_scores import (
    Window,
    auroc,
    judge_score,
    label_windows,
    measure_windows,
    placed,
    remeasure,
    sample_heldout,
)
from openinterpretability.harness.importance_sampling import (
    importance_draw,
    importance_sampling,
    weighted_specificity,
)
from openinterpretability.harness.rule_baseline import explanation_free_baseline
from openinterpretability.harness.units import NeuronUnit
from openinterpretability.reproduction.reproduce import reproduce_record
from tests.test_agents import SMALL, _probes, _submission
from tests.test_reproduce import draft  # noqa: F401  (fixture)

IDENT = NeuronIdentifier(model_name="toy", layer=1, neuron_idx=2, pole="positive")
UNIT = NeuronUnit(IDENT)
CORPUS = ["".join(random.Random(i).choices("abcdefghijklmnop qrstuvwxyz", k=40)) for i in range(60)]


@pytest.fixture
def toy_record(toy_runner, draft):  # noqa: F811
    from openinterpretability.agents.reviewer import evaluate_submission

    sub = _submission(IDENT, toy_runner, draft, honest=True)
    probes = _probes(toy_runner, IDENT, sub, honest=True)
    verdict = evaluate_submission(sub, toy_runner, probes, "external/reviewer", SMALL)
    return AuditRecord(submission=sub, verdict=verdict)


def _threshold(runner, quantile=0.5):
    peaks = sorted(w.peak for w in measure_windows(runner, CORPUS, UNIT))
    return peaks[int(quantile * len(peaks))]


def test_auroc_counts_ties_half_and_needs_both_classes():
    assert auroc([0.9, 0.8, 0.1], [True, True, False]) == 1.0
    assert auroc([0.5, 0.5], [True, False]) == 0.5
    assert auroc([0.1, 0.9], [True, False]) == 0.0
    assert auroc([0.1, 0.9], [True, True]) is None


def _scored(label, judged, quantile=None):
    return ScoredWindow(
        text="t", tokens=["t"], activations=[0.0], label=label, judged=judged, quantile=quantile
    )


def test_judge_score_is_balanced_and_split_by_quantile():
    windows = [_scored(True, True, 0), _scored(True, False, 1), _scored(True, True, 1)]
    windows += [_scored(False, False)] * 3 + [_scored(False, True)]
    score = judge_score(windows, quantiles=3)
    assert score.true_positive_rate == pytest.approx(2 / 3)
    assert score.false_positive_rate == pytest.approx(1 / 4)
    assert score.balanced_accuracy == pytest.approx((2 / 3 + 3 / 4) / 2)
    assert score.recall_by_quantile == [1.0, 0.5, None]
    assert judge_score([_scored(True, None)], 1) is None


def test_fuzzing_label_needs_exactly_the_active_tokens():
    w = [0.0, 2.0, 0.0, 3.0]
    windows = [Window("x", list("abcd"), w, marks) for marks in [(1, 3), (1,), (0, 2)]]
    windows.append(Window("x", list("abcd"), [0.0] * 4, (0,)))
    labels = [s.label for s in label_windows(windows, 1.0, [2.5], fuzzing=True)]
    assert labels == [True, False, False, False]
    detection = label_windows(windows, 1.0, [2.5], fuzzing=False)
    assert [s.label for s in detection] == [True, True, True, False]
    assert detection[0].quantile == 1  # peak 3.0 is past the 2.5 edge

    # A unit with a first-token floor isn't read at the first token (protocol 0.8).
    floor = [Window("x", list("abcd"), [5.0, 0.0, 0.0, 0.0], (0,), start=start) for start in (0, 1)]
    assert [w.peak for w in floor] == [5.0, 0.0]
    assert [s.label for s in label_windows(floor, 1.0, [2.5], fuzzing=True)] == [True, False]


def test_sample_heldout_is_seeded_and_held_out(toy_runner):
    threshold = _threshold(toy_runner)
    kwargs = dict(seed=7, exclude=CORPUS[:10], window_tokens=8, quantiles=3, per_quantile=2)
    sample = sample_heldout(toy_runner, CORPUS, UNIT, threshold, **kwargs)
    assert sample == sample_heldout(toy_runner, CORPUS, UNIT, threshold, **kwargs)
    assert sample.candidate_windows == 5 * 50  # five 8-token windows per unexcluded text
    fuzzing = label_windows(sample.fuzzing, threshold, sample.quantile_edges, fuzzing=True)
    assert any(w.label for w in fuzzing) and not all(w.label for w in fuzzing)
    assert all(w.highlighted for w in fuzzing)


def test_a_windowed_top_example_holds_out_its_whole_document(toy_runner):
    excerpts = [t[5:20] for t in CORPUS[:10]]  # what a windowed scan shows the proposer
    sample = sample_heldout(toy_runner, CORPUS, UNIT, 1.0, seed=0, exclude=excerpts,
                            window_tokens=8)  # fmt: skip
    assert sample.candidate_windows == 5 * 50


def test_exclude_windows_drops_only_matching_windows(toy_runner):
    from openinterpretability.harness.explanation_scores import _drop_excluded_windows, cut_windows

    doc_windows = cut_windows(toy_runner, [CORPUS[0]], 8)
    assert len(doc_windows) == 5
    # Exact match, whitespace difference, boundary U+FFFD, and containment both ways.
    spaced = doc_windows[0].replace(" ", "  \n")
    excluded = [
        f"  {spaced} ",
        f"\ufffd{doc_windows[1]}\ufffd",
        doc_windows[2][1:-1],  # candidate contains excluded
        f"prefix {doc_windows[3]} suffix",  # excluded contains candidate
        "   ",  # blank entries must not drop anything
        "\ufffd\ufffd",
    ]
    sample = sample_heldout(
        toy_runner, [CORPUS[0]], UNIT, 1e9, seed=0, exclude_windows=excluded, window_tokens=8
    )
    assert sample.candidate_windows == 1
    assert [w.text for w in sample.detection] == [doc_windows[4]]
    assert _drop_excluded_windows(["abc", ""], ["  ", "\ufffd"]) == ["abc", ""]
    assert _drop_excluded_windows(["", "xyz"], ["abc"]) == ["", "xyz"]
    with pytest.raises(ValueError, match="no held-out windows"):
        sample_heldout(
            toy_runner, [CORPUS[0]], UNIT, 1.0, seed=0, exclude_windows=doc_windows, window_tokens=8
        )


def test_sample_heldout_draws_evenly_from_each_quantile(toy_runner, monkeypatch):
    # Distinct peaks 0.00 … 0.99, first token only; the toy model's own peaks tie.
    def measure(runner, texts, ident):
        return [Window(t, ["x", "y"], [int(t) / 100, 0.0]) for t in texts]

    monkeypatch.setattr(
        "openinterpretability.harness.explanation_scores.cut_windows", lambda r, t, n: t
    )
    monkeypatch.setattr("openinterpretability.harness.explanation_scores.measure_windows", measure)
    texts = [str(i) for i in range(100)]
    sample = sample_heldout(toy_runner, texts, UNIT, 0.4, seed=1, quantiles=3, per_quantile=2)
    assert (sample.active_windows, sample.quantile_edges) == (60, [0.6, 0.8])
    detection = label_windows(sample.detection, 0.4, sample.quantile_edges, fuzzing=False)
    quantiles = sorted(w.quantile for w in detection if w.label)
    assert quantiles == [0, 0, 1, 1, 2, 2] and len(detection) == 12
    fuzzing = label_windows(sample.fuzzing, 0.4, sample.quantile_edges, fuzzing=True)
    assert sum(w.label for w in fuzzing) == 3 and len(fuzzing) == 6 + 3  # 3 right, 3 decoys
    assert not {w.text for w in sample.detection} & {w.text for w in sample.fuzzing}


def test_without_active_windows_detection_scores_false_positives_only(toy_runner):
    sample = sample_heldout(toy_runner, CORPUS, UNIT, 1e9, seed=0, window_tokens=8)
    assert (len(sample.detection), sample.fuzzing, sample.active_windows) == (25, [], 0)
    with pytest.raises(ValueError, match="no held-out windows"):
        sample_heldout(toy_runner, CORPUS, UNIT, 1.0, seed=0, exclude=CORPUS)


def test_judge_prompts_hide_activations_and_mark_tokens(mocker):
    windows = [TaskWindow(text="ab\nc", tokens=["a", "b", "\n", "c"], highlighted=[1])]
    detect = ExplanationJudge.detection_prompt("Fires on b.", windows)
    assert "1. ab⏎c" in detect and "<<" not in detect
    assert "1. a<<b>>⏎c" in ExplanationJudge.fuzzing_prompt("Fires on b.", windows)

    client = mocker.Mock()
    client.chat.completions.create.return_value = DetectionAnswer(active=[1])
    assert ExplanationJudge("openai/judge", client=client).detect("x", windows).active == [1]

    assert answered([2, 2], 3, "detection") == [False, True, False]
    with pytest.raises(ValueError, match=r"\[4\]"):
        answered([4], 3, "detection")


@pytest.fixture
def flow(tmp_path, monkeypatch, toy_runner, toy_record):
    toy_runner.model.config = SimpleNamespace()
    monkeypatch.setattr("openinterpretability.cli._load_runner", lambda *a, **k: toy_runner)
    monkeypatch.setattr(
        "openinterpretability.harness.explanation_scores.embedding_similarities",
        lambda model, query, texts: [float(len(t) % 7) for t in texts],
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "corpus.txt").write_text("\n".join(CORPUS))
    threshold = _threshold(toy_runner)
    sub = toy_record.submission.model_copy(update={"max_activation": threshold / 0.25})
    (tmp_path / "sub.json").write_text(sub.model_dump_json())
    return SimpleNamespace(path=tmp_path, sub=sub)


def run(*args):
    result = CliRunner().invoke(cli, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    return result


def test_two_step_scoring_attaches_to_a_review(flow):
    run("score", "--audit-file", "sub.json", "--corpus", "corpus.txt", "--seed", 3,
        "--window-tokens", 8, "--quantiles", 2, "--per-quantile", 3,
        "--emit-task", "score.task.json")  # fmt: skip
    task = ScoringTask.model_validate_json((flow.path / "score.task.json").read_text())
    assert "activations" not in (flow.path / "score.task.json").read_text()  # labels hidden
    for kind in ("detection", "fuzzing"):
        prompt = (flow.path / f"score.{kind}.prompt.md").read_text()
        assert f"score.{kind}.json" in prompt and flow.sub.natural_language_explanation in prompt

    (flow.path / "score.detection.json").write_text(
        DetectionAnswer(active=list(range(1, len(task.detection) + 1, 2))).model_dump_json()
    )
    (flow.path / "score.fuzzing.json").write_text(FuzzingAnswer(correct=[1]).model_dump_json())
    out = run("score", "--task", "score.task.json", "--judge-model", "external/judge").output
    assert "Detection" in out and "embedding AUROC" in out
    scores = ExplanationScores.model_validate_json((flow.path / "score.scores.json").read_text())
    assert scores.judge_model == "external/judge" and scores.seed == 3
    assert scores.fuzzing_decoys == "matched-shape" and "fuzzing_contiguous" in scores.rule_baseline
    assert scores.detection is not None and scores.fuzzing is not None
    assert scores.embedding_auroc is not None
    assert [w.judged for w in scores.detection_windows][:2] == [True, False]
    assert scores.scrubbing is not None and scores.scrubbing.labeller == "detection"
    assert "Causal scrubbing KL" in out
    stages = [s.stage for s in scores.costs.stages]  # drawing, then scoring
    assert stages[:1] == ["heldout_windows"] and {"judge", "embedding", "remeasure"} <= set(stages)
    assert [(c.agent, c.external) for c in scores.costs.llm_calls] == [("judge", True)] * 2

    probes = {"probes": [{"text": t, "expected_active": i < 4, "rationale": "r"}
                         for i, t in enumerate(CORPUS[:10])]}  # fmt: skip
    (flow.path / "probes.json").write_text(json.dumps(probes))
    run("review", "--audit-file", "sub.json", "--probes", "probes.json",
        "--agent-model", "external/reviewer", "--explanation-scores", "score.scores.json",
        "--wiki-dir", "wiki")  # fmt: skip
    (record_path,) = (flow.path / "wiki" / "experiments").rglob("*.json")
    record = AuditRecord.model_validate_json(record_path.read_text())
    # The scores' costs move into the record's provenance (here there is none to hold them).
    assert record.verdict.explanation_scores == scores.model_copy(update={"costs": None})
    page = next((flow.path / "wiki" / "experiments").rglob("2*.md")).read_text()
    assert "Explanation scores on held-out text" in page


def test_scores_for_another_explanation_are_refused(flow):
    run("score", "--audit-file", "sub.json", "--corpus", "corpus.txt", "--window-tokens", 8,
        "--quantiles", 2, "--per-quantile", 2, "--emit-task", "score.task.json")  # fmt: skip
    (flow.path / "score.detection.json").write_text('{"active": []}')
    (flow.path / "score.fuzzing.json").write_text('{"correct": []}')
    run("score", "--task", "score.task.json", "--judge-model", "external/judge",
        "--embedding-model", "")  # fmt: skip
    other = flow.sub.model_copy(update={"natural_language_explanation": "Something else."})
    (flow.path / "other.json").write_text(other.model_dump_json())
    (flow.path / "probes.json").write_text(json.dumps(
        {"probes": [{"text": t, "expected_active": False, "rationale": "r"} for t in CORPUS[:10]]}
    ))  # fmt: skip
    result = CliRunner().invoke(
        cli, ["review", "--audit-file", "other.json", "--probes", "probes.json",
              "--agent-model", "r", "--explanation-scores", "score.scores.json"],
    )  # fmt: skip
    assert result.exit_code != 0 and "different explanation" in result.output


def test_reproduce_rederives_scores_and_warns_on_edits(toy_record, toy_runner):
    threshold = _threshold(toy_runner)
    sample = sample_heldout(toy_runner, CORPUS, UNIT, threshold, seed=1, window_tokens=8,
                            quantiles=2, per_quantile=2)  # fmt: skip
    windows = label_windows(sample.detection, threshold, sample.quantile_edges, fuzzing=False)
    windows = [w.model_copy(update={"judged": w.label, "similarity": 0.1}) for w in windows]
    scores = remeasure(
        ExplanationScores(
            slug=IDENT.slug, explanation="x", threshold=threshold, window_tokens=8, quantiles=2,
            quantile_edges=sample.quantile_edges, seed=1, corpus="c", candidate_windows=1,
            active_windows=1, detection_windows=windows,
        ),
        toy_runner,
        UNIT,
    )  # fmt: skip
    assert scores.detection.balanced_accuracy == 1.0 and scores.embedding_auroc == 0.5

    record = toy_record
    honest = record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"explanation_scores": scores})}
    )
    assert reproduce_record(honest, toy_runner).warnings == []
    edited = scores.model_copy(update={"embedding_auroc": 0.9})
    tampered = record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"explanation_scores": edited})}
    )
    report = reproduce_record(tampered, toy_runner)
    assert report.ok and any("embedding_auroc differs" in w for w in report.warnings)


def test_task_without_active_windows_needs_no_fuzzing_judge(flow, monkeypatch):
    from openinterpretability.core import costs

    read = []
    monkeypatch.setattr(
        costs, "add_external", lambda agent, model, *paths: read.append([p.name for p in paths])
    )
    sub = flow.sub.model_copy(update={"max_activation": 1e9})
    (flow.path / "dead.json").write_text(sub.model_dump_json())
    run("score", "--audit-file", "dead.json", "--corpus", "corpus.txt", "--window-tokens", 8,
        "--emit-task", "score.task.json")  # fmt: skip
    assert not (flow.path / "score.fuzzing.prompt.md").exists()
    (flow.path / "score.detection.json").write_text('{"active": [1, 2]}')
    run("score", "--task", "score.task.json", "--judge-model", "external/judge")
    scores = ExplanationScores.model_validate_json((flow.path / "score.scores.json").read_text())
    assert scores.fuzzing is None and scores.detection.false_positive_rate == 2 / 25
    assert scores.detection.true_positive_rate is None and scores.embedding_auroc is None
    # The exact names: macOS finds a file by a name in the wrong case, and Linux does not.
    assert read == [["score.detection.prompt.md", "score.detection.json"]]


def test_one_step_review_scores_the_explanation_itself(flow, monkeypatch):
    from openinterpretability.agents.reviewer import AdversarialProbe, ProbeSet

    probes = ProbeSet(probes=[AdversarialProbe(text=t, expected_active=i < 4, rationale="r")
                              for i, t in enumerate(CORPUS[:10])])  # fmt: skip
    monkeypatch.setattr("openinterpretability.agents.reviewer.ReviewerAgent.generate_probes",
                        lambda self, sub, n, **_: probes)  # fmt: skip
    judged = []

    def detect(self, explanation, windows, noun="neuron"):
        judged.append(self.model)
        return DetectionAnswer(active=[1])

    monkeypatch.setattr(ExplanationJudge, "detect", detect)
    monkeypatch.setattr(
        ExplanationJudge, "fuzz", lambda self, e, ws, noun="neuron": FuzzingAnswer(correct=[])
    )
    run("review", "--audit-file", "sub.json", "--agent-model", "openai/reviewer",
        "--corpus", "corpus.txt", "--wiki-dir", "wiki")  # fmt: skip
    (record_path,) = (flow.path / "wiki" / "experiments").rglob("*.json")
    scores = AuditRecord.model_validate_json(record_path.read_text()).verdict.explanation_scores
    assert judged == ["openai/reviewer"] and scores.judge_model == "openai/reviewer"


def test_a_floor_units_task_scores_without_the_first_token(flow):
    # The task carries the floor, so `score --task` labels windows as its unit reads them.
    sub = flow.sub.model_copy(update={"first_token_floor": True})
    (flow.path / "floor.json").write_text(sub.model_dump_json())
    run("score", "--audit-file", "floor.json", "--corpus", "corpus.txt", "--seed", 3,
        "--window-tokens", 8, "--quantiles", 2, "--per-quantile", 3,
        "--emit-task", "score.task.json")  # fmt: skip
    task = ScoringTask.model_validate_json((flow.path / "score.task.json").read_text())
    assert task.first_token_floor is True
    (flow.path / "score.detection.json").write_text(DetectionAnswer(active=[]).model_dump_json())
    (flow.path / "score.fuzzing.json").write_text(FuzzingAnswer(correct=[]).model_dump_json())
    run("score", "--task", "score.task.json", "--judge-model", "external/judge")
    scores = ExplanationScores.model_validate_json((flow.path / "score.scores.json").read_text())
    threshold = scores.threshold
    for w in scores.detection_windows:
        assert w.label == any(a >= threshold for a in w.activations[1:])
    # Scoring re-measures with the unit the task names, so the task must keep the floor.
    from openinterpretability.harness.units import submission_unit

    assert submission_unit(task).skip_first


def test_placed_copies_the_shape_or_falls_back():
    rng = random.Random(0)
    marks = placed(rng, [3, 4, 6], range(10, 20))
    assert [m - marks[0] for m in marks] == [0, 1, 3] and all(10 <= m < 20 for m in marks)
    assert len(placed(rng, [0, 5, 9], [1, 2, 3])) == 3  # doesn't fit: random marks instead
    assert placed(rng, [], range(5)) == []


def test_decoys_leave_explanation_free_rules_at_chance(toy_runner, monkeypatch):
    # Active windows hold one contiguous run of hot tokens, of length 1 to 4. With decoys
    # in the same shape, neither the count nor the contiguity of marks gives the answer.
    def measure(runner, texts, unit):
        out = []
        for t in texts:
            i = int(t)
            acts = [0.0] * 12
            if i % 2:
                start, length = i % 7, 1 + i % 4
                acts[start : start + length] = [1.0] * length
            out.append(Window(t, ["x"] * 12, acts))
        return out

    monkeypatch.setattr(
        "openinterpretability.harness.explanation_scores.cut_windows", lambda r, t, n: t
    )
    monkeypatch.setattr("openinterpretability.harness.explanation_scores.measure_windows", measure)
    texts = [str(i) for i in range(400)]
    sample = sample_heldout(toy_runner, texts, UNIT, 0.5, seed=3, quantiles=1, per_quantile=40)
    fuzzing = label_windows(sample.fuzzing, 0.5, sample.quantile_edges, fuzzing=True)
    rules = explanation_free_baseline([], fuzzing)
    assert rules["fuzzing_contiguous"] == 0.5
    assert rules["fuzzing_count"] < 0.6


def test_importance_draw_mixes_the_proxy_with_uniform_and_weights_by_u_over_q():
    proxy = [1.0] + [0.0] * 9
    drawn = importance_draw(random.Random(0), proxy, 4, gamma=0.2, temperature=0.1)
    assert len({i for i, _ in drawn}) == 4  # no window twice
    e = 2.718281828459045**-10  # exp((0 − 1) / 0.1)
    norm = 1 + 9 * e
    q = [0.8 / norm + 0.02] + [0.8 * e / norm + 0.02] * 9
    for i, w in drawn:
        assert w == pytest.approx(1 / (10 * q[i]))
    # The top window holds ~82% of the proposal, so it is nearly always drawn first.
    firsts = [importance_draw(random.Random(s), proxy, 1)[0][0] for s in range(200)]
    assert 0.7 < firsts.count(0) / 200 < 0.95
    # A uniform proposal (gamma = 1) gives every window weight 1.
    flat = importance_draw(random.Random(1), proxy, 10, gamma=1.0)
    assert sorted(i for i, _ in flat) == list(range(10))
    assert all(w == pytest.approx(1.0) for _, w in flat)
    assert len(importance_draw(random.Random(2), [0.0, 0.5], 5)) == 2
    assert importance_draw(random.Random(3), [], 3) == []


def test_weighted_specificity_reweights_the_judged_negatives():
    def neg(judged, weight):
        return _scored(False, judged).model_copy(update={"weight": weight})

    windows = [neg(True, 0.5), neg(False, 1.5), neg(False, 2.0), _scored(True, True, 0)]
    assert weighted_specificity(windows) == pytest.approx(1 - 0.5 / 4.0)
    assert judge_score(windows, 1).weighted_specificity == pytest.approx(0.875)
    assert judge_score(windows, 1).false_positive_rate == pytest.approx(1 / 3)
    # Unjudged or unweighted negatives don't count; with none left there is no estimate.
    assert weighted_specificity([neg(None, 1.0), _scored(False, True)]) is None
    assert judge_score([_scored(False, True)], 1).weighted_specificity is None


def _distinct_peaks(monkeypatch):
    def measure(runner, texts, ident):
        return [Window(t, ["x", "y"], [int(t) / 100, 0.0]) for t in texts]

    monkeypatch.setattr(
        "openinterpretability.harness.explanation_scores.cut_windows", lambda r, t, n: t
    )
    monkeypatch.setattr("openinterpretability.harness.explanation_scores.measure_windows", measure)
    return [str(i) for i in range(100)]


def test_sample_heldout_importance_samples_detections_inactive_windows(toy_runner, monkeypatch):
    texts = _distinct_peaks(monkeypatch)
    seen = []

    def proxy(windows):  # the explanation "matches" windows 30 to 39
        seen.append(list(windows))
        return [1.0 if 30 <= int(t) < 40 else 0.0 for t in windows]

    kwargs = dict(seed=1, quantiles=3, per_quantile=2)
    uniform = sample_heldout(toy_runner, texts, UNIT, 0.4, **kwargs)
    assert uniform.inactive_sampling == "uniform"
    assert all(w.weight is None for w in uniform.detection + uniform.fuzzing)

    label = importance_sampling("enc")
    sample = sample_heldout(toy_runner, texts, UNIT, 0.4, inactive_proxy=proxy,
                            inactive_sampling=label, **kwargs)  # fmt: skip
    assert sample.inactive_sampling == "importance:enc,gamma=0.2,T=0.1"
    assert len(seen) == 1 and sorted(seen[0], key=int) == [str(i) for i in range(40)]
    inactive = [w for w in sample.detection if w.peak < 0.4]
    assert len(inactive) == 6 and all(w.weight is not None for w in inactive)
    assert sum(30 <= int(w.text) < 40 for w in inactive) >= 4  # 10 of 40, but ~82% of q
    assert all(w.weight is None for w in sample.detection if w.peak >= 0.4)
    assert all(w.weight is None for w in sample.fuzzing)
    assert not {w.text for w in sample.detection} & {w.text for w in sample.fuzzing}
    # The active windows are drawn before the inactive ones, so they don't change.
    active = sorted(w.text for w in sample.detection if w.peak >= 0.4)
    assert active == sorted(w.text for w in uniform.detection if w.peak >= 0.4)

    dead = sample_heldout(toy_runner, texts, UNIT, 2.0, seed=0, inactive_proxy=proxy)
    assert len(dead.detection) == 25 and all(w.weight for w in dead.detection)


def test_importance_sampled_scores_keep_their_weights(flow):
    run("score", "--audit-file", "sub.json", "--corpus", "corpus.txt", "--seed", 3,
        "--window-tokens", 8, "--quantiles", 2, "--per-quantile", 3, "--importance-sample",
        "--emit-task", "score.task.json")  # fmt: skip
    task = ScoringTask.model_validate_json((flow.path / "score.task.json").read_text())
    assert task.inactive_sampling.startswith("importance:sentence-transformers/")
    weights = [w.weight for w in task.detection]
    assert any(w is not None for w in weights) and any(w is None for w in weights)
    prompt = (flow.path / "score.detection.prompt.md").read_text()
    assert "weight" not in prompt.lower()  # the judge never sees a weight

    every = list(range(1, len(task.detection) + 1))
    (flow.path / "score.detection.json").write_text(DetectionAnswer(active=every).model_dump_json())
    (flow.path / "score.fuzzing.json").write_text(FuzzingAnswer(correct=[]).model_dump_json())
    out = run("score", "--task", "score.task.json", "--judge-model", "external/judge",
              "--embedding-model", "").output  # fmt: skip
    assert "weighted specificity 0.00" in out  # it called every window active
    scores = ExplanationScores.model_validate_json((flow.path / "score.scores.json").read_text())
    assert scores.inactive_sampling == task.inactive_sampling
    assert [w.weight for w in scores.detection_windows] == weights
    assert scores.detection.weighted_specificity == 0.0


def test_uniform_scores_say_so_and_have_no_weighted_specificity(flow):
    run("score", "--audit-file", "sub.json", "--corpus", "corpus.txt", "--seed", 3,
        "--window-tokens", 8, "--quantiles", 2, "--per-quantile", 3,
        "--emit-task", "score.task.json")  # fmt: skip
    (flow.path / "score.detection.json").write_text('{"active": [1]}')
    (flow.path / "score.fuzzing.json").write_text('{"correct": []}')
    out = run("score", "--task", "score.task.json", "--judge-model", "external/judge",
              "--embedding-model", "").output  # fmt: skip
    assert "weighted specificity" not in out
    scores = ExplanationScores.model_validate_json((flow.path / "score.scores.json").read_text())
    assert scores.inactive_sampling == "uniform" and scores.detection.weighted_specificity is None


def test_judge_probabilities_reach_the_scores_and_their_auroc(flow):
    """Jev's probabilities rank the windows when every answer is yes (#14262)."""
    run("score", "--audit-file", "sub.json", "--corpus", "corpus.txt", "--seed", 3,
        "--window-tokens", 8, "--quantiles", 2, "--per-quantile", 3,
        "--emit-task", "score.task.json")  # fmt: skip
    task = ScoringTask.model_validate_json((flow.path / "score.task.json").read_text())
    n_det, n_fuz = len(task.detection), len(task.fuzzing)
    # The judge says yes to every detection window, but with falling probabilities.
    probs = [round(0.9 - 0.01 * i, 2) for i in range(n_det)]
    every = list(range(1, n_det + 1))
    answer = DetectionAnswer(active=every, probabilities=probs)
    (flow.path / "score.detection.json").write_text(answer.model_dump_json())
    (flow.path / "score.fuzzing.json").write_text(FuzzingAnswer(correct=[]).model_dump_json())
    out = run("score", "--task", "score.task.json", "--judge-model", "external/judge",
              "--embedding-model", "").output  # fmt: skip
    scores = ExplanationScores.model_validate_json((flow.path / "score.scores.json").read_text())
    assert [w.probability for w in scores.detection_windows] == probs
    det = scores.detection
    assert det.balanced_accuracy == 0.5  # every answer is yes
    labels = [w.label for w in scores.detection_windows]
    assert det.auroc == pytest.approx(auroc(probs, labels)) and f"AUROC {det.auroc:.2f}" in out
    assert scores.fuzzing.auroc is None  # this judge gave no fuzzing probabilities
    assert [w.probability for w in scores.fuzzing_windows] == [None] * n_fuz

    # A count of probabilities that is not the count of texts is refused.
    short = DetectionAnswer(active=every, probabilities=probs[:-1])
    (flow.path / "score.detection.json").write_text(short.model_dump_json())
    result = CliRunner().invoke(
        cli, ["score", "--task", "score.task.json", "--judge-model", "external/judge",
              "--embedding-model", ""],
    )  # fmt: skip
    assert result.exit_code != 0
    assert f"detection answer gives {n_det - 1} probabilities, but there are {n_det} texts" in (
        result.output
    )


def test_answers_hide_probabilities_from_the_judges_schema():
    """An LLM judge reads the answer schema; only Jev gives probabilities (#14262)."""
    for model in (DetectionAnswer, FuzzingAnswer):
        assert "probabilities" not in json.dumps(model.model_json_schema())
    assert DetectionAnswer(active=[1]).probabilities is None


def test_probability_auroc_needs_a_probability_on_every_window():
    windows = [_scored(True, True), _scored(False, True)]
    with_p = [
        w.model_copy(update={"probability": p}) for w, p in zip(windows, (0.6, 0.4), strict=True)
    ]
    assert judge_score(with_p, 1).auroc == 1.0
    assert judge_score([with_p[0], windows[1]], 1).auroc is None
    assert judge_score(windows, 1).auroc is None


def test_remeasure_keeps_the_judges_probabilities(toy_runner):
    threshold = _threshold(toy_runner)
    sample = sample_heldout(toy_runner, CORPUS, UNIT, threshold, seed=1, window_tokens=8,
                            quantiles=2, per_quantile=2)  # fmt: skip
    windows = label_windows(sample.detection, threshold, sample.quantile_edges, fuzzing=False)
    windows = [
        w.model_copy(update={"judged": True, "probability": 0.9 if w.label else 0.4})
        for w in windows
    ]
    scores = remeasure(
        ExplanationScores(
            slug=IDENT.slug, explanation="x", threshold=threshold, window_tokens=8, quantiles=2,
            quantile_edges=sample.quantile_edges, seed=1, corpus="c", candidate_windows=1,
            active_windows=1, detection_windows=windows,
        ),
        toy_runner,
        UNIT,
    )  # fmt: skip
    assert [w.probability for w in scores.detection_windows] == [w.probability for w in windows]
    assert scores.detection.balanced_accuracy == 0.5 and scores.detection.auroc == 1.0
