import json

import pytest
from click.testing import CliRunner

from openinterpretability.agents.steering_judge import EffectAnswer, SteeringJudge
from openinterpretability.cli import cli
from openinterpretability.core.analysis.steering import (
    SteeringConceptRate,
    SteeringSample,
    SteeringSamples,
)
from openinterpretability.core.fence import fence
from openinterpretability.scans.steering_effect import concept_rate, effect_task, judge_texts
from tests.site_pages import unit_pages

EFFECT = "Pushes the text toward cats."


def samples(prompted=True, control=True):
    """Two prompts, multiples ×1 and ×4. Prompt "A" shares one text across conditions."""

    def sample(prompt, base, clamped, ctl, pr):
        return SteeringSample(
            prompt=prompt,
            baseline=base,
            ablated=base,  # equal to the baseline: judged once
            clamped=clamped,
            control=ctl if control else None,
            prompted=pr if prompted else None,
        )

    return SteeringSamples(
        clamp_unit=1.0,
        multiples=[1.0, 4.0],
        max_new_tokens=4,
        samples=[
            sample("A", " dog", [" dog", " cat cat"], [" dog", " owl"], " a cat"),
            sample("B", " sun", [" cat", " cats"], [" rain", " sun"], " cat!"),
        ],
    )


def rate(**kw):
    ok = {
        "judge_model": "m",
        "seed": 0,
        "texts": 3,
        "baseline": 0.0,
        "ablated": None,
        "clamped": [0.5, 1.0],
        "control": [0.0, None],
        "prompted": 1.0,
    }
    return SteeringConceptRate(**(ok | kw))


def test_a_concept_rate_is_a_fraction_with_one_value_per_multiple():
    assert rate().prompted == 1.0
    assert SteeringConceptRate(**rate().model_dump(exclude={"prompted"})).prompted is None
    for field, value in [
        ("baseline", 1.5),
        ("ablated", -0.1),
        ("clamped", [0.5, 1.01]),
        ("control", [-0.5, 0.0]),
        ("prompted", 2.0),
    ]:
        with pytest.raises(ValueError, match="a concept rate is a fraction from 0 to 1"):
            rate(**{field: value})
    rate(baseline=1.0, ablated=0.0)  # both ends are allowed
    s = samples()
    assert s.concept_rate is None  # no judge yet
    ok = s.model_copy(update={"concept_rate": rate()})
    assert SteeringSamples.model_validate(ok.model_dump()).concept_rate == rate()
    with pytest.raises(ValueError, match="1 clamped concept rates for 2 multiples"):
        SteeringSamples.model_validate(ok.model_dump() | {"concept_rate": rate(clamped=[0.5])})
    with pytest.raises(ValueError, match="3 control concept rates for 2 multiples"):
        SteeringSamples.model_validate(
            ok.model_dump() | {"concept_rate": rate(control=[0.0, 0.0, 0.0])}
        )


def test_the_task_holds_each_distinct_text_once_and_hides_the_conditions():
    task = effect_task("u", EFFECT, samples(), seed=0)
    assert (task.slug, task.output_effect, task.seed) == ("u", EFFECT, 0)
    assert task.multiples == [1.0, 4.0] and task.prompts == ["A", "B"]
    by_text = {(t.prompt, t.continuation): t.conditions for t in task.texts}
    assert by_text == {
        ("A", " dog"): ["baseline", "ablated", "clamped:0", "control:0"],
        ("A", " cat cat"): ["clamped:1"],
        ("A", " owl"): ["control:1"],
        ("A", " a cat"): ["prompted"],
        ("B", " sun"): ["baseline", "ablated", "control:1"],
        ("B", " cat"): ["clamped:0"],
        ("B", " cats"): ["clamped:1"],
        ("B", " rain"): ["control:0"],
        ("B", " cat!"): ["prompted"],
    }
    assert judge_texts(task) == [(t.prompt, t.continuation) for t in task.texts]
    prompt = SteeringJudge.prompt(EFFECT, judge_texts(task))
    for word in ("baseline", "ablated", "clamped", "control", "prompted"):
        assert word not in prompt.lower()
    assert fence(EFFECT) in prompt
    assert (
        f"{fence(EFFECT)}\n\nAny number of the texts below, possibly none or all, show this "
        "effect. List the numbers of the texts whose continuation shows it.\n\n<data-"
    ) in prompt
    first, second = judge_texts(task)[:2]
    assert f"\n1. {first[0]} →{first[1]}\n2. {second[0]} →{second[1]}\n" in prompt


def test_the_seed_sets_the_order():
    orders = {tuple(judge_texts(effect_task("u", EFFECT, samples(), seed))) for seed in range(6)}
    assert len(orders) > 1
    assert effect_task("u", EFFECT, samples(), 3) == effect_task("u", EFFECT, samples(), 3)


def numbers(task, texts):
    return EffectAnswer(shown=[n for n, t in enumerate(judge_texts(task), 1) if t[1] in texts])


def test_the_rate_is_the_fraction_of_prompts_whose_text_was_named():
    task = effect_task("u", EFFECT, samples(), seed=1)
    named = {" cat cat", " cat", " cats", " a cat", " cat!", " owl"}
    got = concept_rate(task, numbers(task, named), "external/judge")
    assert got == SteeringConceptRate(
        judge_model="external/judge",
        seed=1,
        texts=9,
        baseline=0.0,
        ablated=0.0,
        clamped=[0.5, 1.0],
        control=[0.0, 0.5],
        prompted=1.0,
    )


def test_a_condition_with_no_texts_has_no_rate():
    task = effect_task("u", EFFECT, samples(prompted=False, control=False), seed=0)
    got = concept_rate(task, EffectAnswer(shown=[]), "m")
    assert got.prompted is None and got.control == [None, None]
    assert got.baseline == 0.0 and got.clamped == [0.0, 0.0]


def test_an_answer_that_names_a_missing_text_is_refused():
    task = effect_task("u", EFFECT, samples(), seed=0)
    with pytest.raises(ValueError, match=r"steering-effect answer names texts \[0, 10\]"):
        concept_rate(task, EffectAnswer(shown=[0, 1, 10]), "m")


def test_the_judge_asks_for_an_effect_answer(monkeypatch):
    seen = {}

    def structured(self, model, prompt):
        seen.update(model=model, prompt=prompt)
        return EffectAnswer(shown=[1])

    monkeypatch.setattr(SteeringJudge, "structured", structured)
    answer = SteeringJudge("m").judge(EFFECT, [("The", " cat\nsat")])
    assert answer == EffectAnswer(shown=[1])
    assert seen["model"] is EffectAnswer and "1. The → cat⏎sat" in seen["prompt"]
    assert "Judge only the continuation" in SteeringJudge.system_prompt


@pytest.fixture
def sub_file(tmp_path, submission):
    path = tmp_path / "sub.json"
    sub = submission.model_copy(update={"steering": samples(), "output_effect": EFFECT})
    path.write_text(sub.model_dump_json())
    return path


def concept(path):
    return json.loads(path.read_text())["steering"]["concept_rate"]


def test_two_steps_emit_a_blind_prompt_then_read_the_answer(tmp_path, sub_file):
    task_file = tmp_path / "x" / "y" / "steering.task.json"
    run = CliRunner().invoke(
        cli, ["steering-effect", "--audit-file", str(sub_file), "--emit-task", str(task_file)]
    )
    assert run.exit_code == 0, run.output
    assert "(9 texts)" in run.output
    prompt = (tmp_path / "x" / "y" / "steering.prompt.md").read_text()
    assert "steering.json" in prompt and "clamped" not in prompt.split("# Prompt")[1]
    assert "A → cat cat" in prompt and "Claimed effect on what the model writes" in prompt
    assert task_file.read_text().startswith('{\n  "slug"')  # indented for a reader
    assert concept(sub_file) is None  # emitting writes nothing into the submission

    from openinterpretability.scans.steering_effect import SteeringEffectTask

    task = SteeringEffectTask.model_validate_json(task_file.read_text())
    answer = numbers(task, {" cat cat", " cats", " cat"})
    (tmp_path / "x" / "y" / "steering.json").write_text(answer.model_dump_json())
    args = ["steering-effect", "--audit-file", str(sub_file), "--task", str(task_file)]
    run = CliRunner().invoke(cli, args)
    assert run.exit_code != 0 and "--judge-model is required with --task" in run.output
    run = CliRunner().invoke(cli, [*args, "--judge-model", "external/claude-haiku-5-5"])
    assert run.exit_code == 0, run.output
    assert "Concept rate: baseline 0%, clamped 50%, 100%, prompted 0%" in run.output
    got = concept(sub_file)
    assert got["judge_model"] == "external/claude-haiku-5-5" and got["clamped"] == [0.5, 1.0]
    assert sub_file.read_text().startswith("{\n  ")  # the submission stays indented


def test_a_task_from_another_submission_is_refused(tmp_path, sub_file, submission):
    task_file = tmp_path / "steering.task.json"
    CliRunner().invoke(
        cli, ["steering-effect", "--audit-file", str(sub_file), "--emit-task", str(task_file)]
    )
    other = tmp_path / "other.json"
    changed = submission.model_copy(update={"steering": samples(), "output_effect": "Dogs."})
    other.write_text(changed.model_dump_json())
    run = CliRunner().invoke(
        cli,
        ["steering-effect", "--audit-file", str(other), "--task", str(task_file),
         "--judge-model", "external/j"],
    )  # fmt: skip
    assert run.exit_code != 0 and "was not written from" in run.output


def test_one_step_asks_the_judge_and_writes_the_rate(sub_file, monkeypatch):
    def judge(self, effect, texts):
        assert effect == EFFECT and len(texts) == 9
        return EffectAnswer(shown=[n for n, (_, c) in enumerate(texts, 1) if "cat" in c])

    monkeypatch.setattr(SteeringJudge, "judge", judge)
    run = CliRunner().invoke(
        cli, ["steering-effect", "--audit-file", str(sub_file), "--judge-model", "openai/x"]
    )
    assert run.exit_code == 0, run.output
    got = concept(sub_file)
    assert got["judge_model"] == "openai/x" and got["prompted"] == 1.0 and got["seed"] == 0


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"steering": None}, "has no steering samples to judge"),
        ({"output_effect": " "}, "states no output effect"),
        ({"output_effect": None}, "states no output effect"),
    ],
)
def test_refuses_a_submission_with_nothing_to_judge(tmp_path, submission, update, message):
    path = tmp_path / "sub.json"
    sub = submission.model_copy(update={"steering": samples(), "output_effect": EFFECT} | update)
    path.write_text(sub.model_dump_json())
    run = CliRunner().invoke(
        cli, ["steering-effect", "--audit-file", str(path), "--judge-model", "m"]
    )
    assert run.exit_code != 0 and message in run.output


def test_refuses_no_samples_and_both_modes(tmp_path, sub_file, submission):
    empty = samples().model_copy(update={"samples": []})
    path = tmp_path / "empty.json"
    path.write_text(
        submission.model_copy(update={"steering": empty, "output_effect": EFFECT}).model_dump_json()
    )
    run = CliRunner().invoke(cli, ["steering-effect", "--audit-file", str(path)])
    assert run.exit_code != 0 and "has no steering samples" in run.output
    task = tmp_path / "t.json"
    task.write_text("{}")
    run = CliRunner().invoke(
        cli,
        ["steering-effect", "--audit-file", str(sub_file), "--emit-task", str(task),
         "--task", str(task)],
    )  # fmt: skip
    assert run.exit_code != 0 and "Give --emit-task or --task, not both" in run.output


def test_concept_rate_rendered_on_both_pages(tmp_path, record):
    from openinterpretability.builder.archive.wiki import write_experiment_page
    from openinterpretability.builder.compiler import compile_site

    steering = samples().model_copy(update={"concept_rate": rate(texts=9, seed=4)})
    sub = record.submission.model_copy(update={"steering": steering})
    rec = record.model_copy(update={"submission": sub})
    md = write_experiment_page(rec, tmp_path / "wiki").read_text()
    assert (
        "as m read the 9 distinct texts in one shuffled list, blind to the condition (seed 4): "
        "baseline 0.00, ablated —; ×1 clamped 0.50, control 0.00; ×4 clamped 1.00, control —; "
        "prompted 1.00."
    ) in md
    no_prompt = steering.model_copy(update={"concept_rate": rate(prompted=None)})
    md2 = write_experiment_page(
        rec.model_copy(update={"submission": sub.model_copy(update={"steering": no_prompt})}),
        tmp_path / "np",
    ).read_text()
    assert "control —." in md2
    assert "**Concept rate.**" not in write_experiment_page(record, tmp_path / "old").read_text()

    compile_site([rec], tmp_path / "site")
    (page,) = (tmp_path / "site" / "models").rglob("N117.html")
    html = unit_pages(page)
    assert "show the claimed effect): baseline 0.00, ablated —, prompted 1.00</caption>" in html
    assert ">0.50<" in html and ">1.00<" in html


def test_one_step_prints_a_dash_for_a_condition_with_no_texts(tmp_path, submission, monkeypatch):
    path = tmp_path / "sub.json"
    steering = samples(prompted=False)
    path.write_text(
        submission.model_copy(
            update={"steering": steering, "output_effect": EFFECT}
        ).model_dump_json()
    )
    monkeypatch.setattr(SteeringJudge, "judge", lambda self, effect, texts: EffectAnswer(shown=[]))
    run = CliRunner().invoke(
        cli, ["steering-effect", "--audit-file", str(path), "--judge-model", "m"]
    )
    assert run.exit_code == 0, run.output
    assert "Concept rate: baseline 0%, clamped 0%, 0%, prompted – (7 texts, m)" in run.output


@pytest.mark.parametrize(
    "update", [{"steering": None}, {"output_effect": None}], ids=["no samples", "no effect"]
)
@pytest.mark.parametrize("mode", [["--judge-model", "m"], ["--emit-task", "t.json"]])
def test_skip_if_none_judges_nothing_and_exits_zero(tmp_path, submission, update, mode):
    """The loop's step goes on past a head or a sister study (#10513)."""
    from openinterpretability.core.analysis.steering import NO_CONCEPT_RATE

    path = tmp_path / "sub.json"
    sub = submission.model_copy(update={"steering": samples(), "output_effect": EFFECT} | update)
    path.write_text(sub.model_dump_json())
    before = path.read_text()
    opts = [str(tmp_path / m) if m.endswith(".json") else m for m in mode]
    run = CliRunner().invoke(
        cli, ["steering-effect", "--audit-file", str(path), "--skip-if-none", *opts]
    )
    assert run.exit_code == 0, run.output
    assert run.output.startswith(f"{NO_CONCEPT_RATE}: {path} ")
    assert path.read_text() == before and not (tmp_path / "t.json").exists()


def test_skip_if_none_still_judges_a_submission_with_samples(sub_file, monkeypatch):
    monkeypatch.setattr(SteeringJudge, "judge", lambda self, effect, texts: EffectAnswer(shown=[]))
    run = CliRunner().invoke(
        cli,
        ["steering-effect", "--audit-file", str(sub_file), "--skip-if-none", "--judge-model", "m"],
    )
    assert run.exit_code == 0, run.output
    assert "Concept rate: baseline 0%" in run.output
    assert concept(sub_file)["judge_model"] == "m"


def test_one_step_with_typesafe_jev_routes_through_systemone(sub_file, monkeypatch):
    from openinterpretability.agents import jev

    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    seen = []

    def fake_post(payload, key):
        seen.append((payload, key))
        lines = payload["state"].splitlines()
        answers = {}
        for line in lines:
            if ". " in line and " →" in line:
                num, rest = line.split(". ", 1)
                if num.isdigit():
                    _, cont = rest.split(" →", 1)
                    answers[f"t{num}"] = {"noul": 0.9 if "cat" in cont else 0.1}
        return {"answers": answers}

    monkeypatch.setattr(jev, "_post_systemone", fake_post)
    run = CliRunner().invoke(
        cli,
        [
            "steering-effect",
            "--audit-file",
            str(sub_file),
            "--skip-if-none",
            "--judge-model",
            "typesafe/jev-latest",
        ],
    )
    assert run.exit_code == 0, run.output
    assert len(seen) == 1 and seen[0][0]["model"] == "jev-latest" and seen[0][1] == "test-key"
    got = concept(sub_file)
    assert got["judge_model"] == "typesafe/jev-latest"
    assert got["baseline"] == 0.0 and got["clamped"] == [0.5, 1.0] and got["prompted"] == 1.0
