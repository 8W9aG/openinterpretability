"""The follow-up commands of ``planner_helpers._commands`` (#4551)."""

from pathlib import Path
from types import SimpleNamespace as NS

from openinterpretability.planning.planner_helpers import _commands

PATH = "wiki/experiments/m/L1/N5-positive/20261001T120000Z.json"


def _state(kind: str, **identifier):
    ident = NS(model_name="m", layer=1, pole="positive", kind=kind, **identifier)
    submission = NS(
        identifier=ident, provenance=NS(snippet_tokens=128), submitting_agent_model="x/y"
    )
    return NS(record=NS(submission=submission), record_path=Path(PATH))


def test_neuron_revise_scans_without_supersedes_then_submits_with_it():
    revise = _commands(_state("neuron", neuron_idx=5)).revise
    assert revise == [
        "open-interpretability audit --model m --layer 1 --neuron 5 --window-tokens 128"
        " --pole positive",
        "open-interpretability audit --evidence <evidence> --hypothesis <hypothesis>"
        f" --agent-model <proposer model> --supersedes {PATH}",
    ]


def test_head_revise_names_the_head_and_no_pole_flag_in_the_submit():
    scan, submit = _commands(_state("attn_head", head_idx=2)).revise
    assert scan.startswith("open-interpretability audit --model m --layer 1 --head 2")
    assert "--supersedes" not in scan
    assert "--pole" not in submit


def test_dictionary_feature_target_and_review_command():
    c = _commands(_state("dictionary_feature", dictionary="d", feature_idx=9))
    assert c.target == "--model m --layer 1 --dictionary d --feature 9 --window-tokens 128"
    assert c.path == PATH
    assert c.review == (
        f"open-interpretability verify --audit-file {PATH} --corpus <scan corpus>"
        " --agent-model <model other than x/y>"
    )


def test_superposition_writes_its_definition_first():
    c = _commands(_state("superposition", slug="s1", superposition_id="sid"))
    show, scan, _ = c.revise
    assert show == (
        "open-interpretability superpositions show sid --model m"
        " --out exchange/s1/superposition.json"
    )
    assert c.target.startswith("--superposition exchange/s1/superposition.json")
    assert scan.startswith("open-interpretability audit --superposition ")


def test_no_provenance_and_no_pole_leave_those_flags_out():
    state = _state("neuron", neuron_idx=5)
    state.record.submission.provenance = None
    state.record.submission.identifier.pole = None
    c = _commands(state)
    assert c.target == "--model m --layer 1 --neuron 5"
    assert c.revise[0] == "open-interpretability audit --model m --layer 1 --neuron 5"
