"""A new explanation record must agree with the registry (explanation_registry.py, #5173)."""

from types import SimpleNamespace

import pytest

from openinterpretability.checking.explanation_registry import registry_mismatches
from openinterpretability.reproduction.reproduce_explanation import check_path
from tests.test_reproduce_explanation import recorded  # noqa: F401  (fixture)


def _wiki(path):
    return path.resolve().parents[3]


def test_an_honest_record_agrees_with_the_registry(recorded):  # noqa: F811
    path, record, _ = recorded
    assert registry_mismatches(record, _wiki(path), groups=[]) == []


def test_a_record_cannot_call_an_unstudied_unit_explained(recorded):  # noqa: F811
    path, record, _ = recorded
    other = next(u.unit for u in record.units if u.status != "VERIFIED")
    forged = record.model_copy(update={"inputs": record.inputs.model_copy(
        update={"explained": [*record.inputs.explained, other]})})  # fmt: skip
    wrong = registry_mismatches(forged, _wiki(path), groups=[])
    assert any(other in w and "explained set" in w for w in wrong)


def test_a_record_cannot_block_an_unstudied_unit(recorded):  # noqa: F811
    path, record, _ = recorded
    other = next(u.unit for u in record.units if u.status != "VERIFIED")
    forged = record.model_copy(update={"inputs": record.inputs.model_copy(
        update={"blocked": [other]})})  # fmt: skip
    assert any("blocked set" in w for w in registry_mismatches(forged, _wiki(path), groups=[]))


def test_a_record_cannot_change_a_units_status_or_text(recorded):  # noqa: F811
    path, record, _ = recorded
    i = next(i for i, u in enumerate(record.units) if u.status != "VERIFIED")
    lie = record.units[i].model_copy(update={"status": "VERIFIED", "explanation": "anything"})
    forged = record.model_copy(update={"units": [*record.units[:i], lie, *record.units[i + 1 :]]})
    assert any("registry says" in w for w in registry_mismatches(forged, _wiki(path), groups=[]))


def test_reproduce_fails_a_new_forged_record_before_it_loads_a_model(recorded):  # noqa: F811
    path, record, _ = recorded
    other = next(u.unit for u in record.units if u.status != "VERIFIED")
    forged = record.model_copy(update={"inputs": record.inputs.model_copy(
        update={"explained": [*record.inputs.explained, other]})})  # fmt: skip
    path.write_text(forged.model_dump_json(), encoding="utf-8")

    def refuse(*a, **k):
        raise AssertionError("loaded a model")

    reproducer = SimpleNamespace(
        new={path.resolve()}, base_ref="HEAD", load=refuse, model_refusal=refuse
    )
    status, wrong, _ = check_path(reproducer, path)
    assert status == "FAILED" and any("explained set" in w for w in wrong)


def _group_record(explained, units):
    inputs = SimpleNamespace(explained=explained, blocked=[])
    return SimpleNamespace(model_name="toy", inputs=inputs, units=units)


def _unit(kind, unit, status, explanation=None):
    return SimpleNamespace(kind=kind, unit=unit, status=status, explanation=explanation)


def _groups_registry(monkeypatch, superposition_status):
    from openinterpretability import explain as ex
    from openinterpretability.explain import explain_groups
    from openinterpretability.explain.explain_groups import GroupDef

    labels = {
        ex._slug("toy", (0, 1, "positive")): ("VERIFIED", "fires on a", 1.0),
        "toy-superposition": (superposition_status, "counts nouns", 1.0),
    }
    monkeypatch.setattr(ex, "registry_labels", lambda *a, **k: labels)
    monkeypatch.setattr(explain_groups, "circuit_labels", lambda *a: {"c4": ("REJECTED", None)})
    return [
        GroupDef("superposition", "L1/Sabc", "toy-superposition", ((1, 2, 1.0),)),
        GroupDef("circuit", "C4", "c4", ((2, 3, 1.0),)),
    ]


def test_group_units_are_checked_against_the_registry(tmp_path, monkeypatch):
    groups = _groups_registry(monkeypatch, "VERIFIED")
    record = _group_record(
        ["L0/N1+", "L1/N2+", "nonsense"],
        [
            _unit("pole", "L0/N1+", "VERIFIED", "fires on a"),
            _unit("superposition", "L1/Sabc", "VERIFIED", "counts nouns"),
            _unit("circuit", "C4", "REJECTED"),
            _unit("circuit", "C9", "VERIFIED", "made up"),
            _unit("pole", "garbage", "VERIFIED", "made up"),
        ],
    )
    # L1/N2+ is a member of a VERIFIED superposition, so it may be in the explained set.
    assert registry_mismatches(record, tmp_path, groups=groups) == [
        "nonsense: not a unit label, in the explained set",
        "C9: no such circuit in the repository",
        "garbage: the record says VERIFIED, the registry says unknown",
    ]


def test_a_member_of_an_unverified_superposition_is_not_explained(tmp_path, monkeypatch):
    groups = _groups_registry(monkeypatch, "REJECTED")
    record = _group_record(["L1/N2+"], [_unit("superposition", "L1/Sabc", "REJECTED")])
    assert registry_mismatches(record, tmp_path, groups=groups) == [
        "L1/N2+ is in the explained set, but the registry has it unstudied"
    ]


def test_registry_mismatches_passes_model_and_checks_heads_and_unstudied_superpositions(
    tmp_path, monkeypatch
):
    from openinterpretability import explain as ex
    from openinterpretability.explain import explain_groups
    from openinterpretability.explain.explain_groups import GroupDef
    from openinterpretability.planning import planner

    seen = {}
    sentinel = {"sentinel": True}

    def fake_load_states(wiki_dir, model=None):
        seen["load_states"] = (wiki_dir, model)
        return sentinel

    def fake_registry_labels(wiki_dir, model, states=None):
        seen["registry_labels"] = (wiki_dir, model, states)
        return {ex._slug("toy", (0, 2, "head")): ("VERIFIED", "copies previous token", 1.0)}

    monkeypatch.setattr(planner, "load_states", fake_load_states)
    monkeypatch.setattr(ex, "registry_labels", fake_registry_labels)
    monkeypatch.setattr(explain_groups, "circuit_labels", lambda *a: {})
    unstudied_sup = GroupDef("superposition", "L1/Snew", "toy-unstudied", ((1, 0, 1.0),))
    unstudied_circ = GroupDef("circuit", "C5", "c5", ((2, 0, 1.0),))
    record = _group_record(
        ["L0/H2"],
        [
            _unit("head", "L0/H2", "VERIFIED", "copies previous token"),
            _unit("superposition", "L1/Snew", "unstudied"),
            _unit("circuit", "C5", "unstudied"),
        ],
    )
    assert registry_mismatches(record, tmp_path, groups=[unstudied_sup, unstudied_circ]) == []
    assert seen["load_states"] == (tmp_path, "toy")
    assert seen["registry_labels"] == (tmp_path, "toy", sentinel)


# The registry pin (#13678). The checkout's registry can change after a record is written.
# Then the record is checked against the registry at the commit it was written at.

PIN_LABELS = "experiments/toy/labels.json"  # the fake registry's labels, in the wiki


def _git(root, *args):
    import subprocess

    command = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t",
               "-c", "commit.gpgsign=false", *args]  # fmt: skip
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo, labels: dict, groups: str) -> str:
    """Write the fake registry's labels and the group definitions, and commit them."""
    import json

    (repo / "wiki" / PIN_LABELS).parent.mkdir(parents=True, exist_ok=True)
    (repo / "wiki" / PIN_LABELS).write_text(json.dumps(labels))
    for kind, marker in (("circuits", "C1"), ("superpositions", "S1")):
        (repo / "data" / kind).mkdir(parents=True, exist_ok=True)
        (repo / "data" / kind / "toy.jsonl").write_text(marker if marker in groups else "")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "registry")
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def drift(tmp_path, monkeypatch):
    """A registry repository whose second commit makes L0/N2+ VERIFIED: (wiki, first pin).

    The fake ``registry_labels`` reads the labels from the wiki. The fake ``circuits``
    gives circuit C1, which covers L1/N3+, when its definition file holds ``"C1"``. The
    fake ``superpositions`` gives a superposition that covers L1/N4+ when its file holds
    ``"S1"``. The first commit has both, and the second has neither.
    """
    import json

    from openinterpretability import explain as ex
    from openinterpretability.explain import explain_groups
    from openinterpretability.explain.explain_groups import GroupDef
    from openinterpretability.planning import planner

    def labels(wiki_dir, model, states=None):
        raw = json.loads((wiki_dir / PIN_LABELS).read_text())
        return {k: tuple(v) for k, v in raw.items()}

    def fake(kind, marker, group):
        def read(model, folder=None):
            path = (folder or tmp_path / "repo" / "data" / kind) / "toy.jsonl"
            return [group] if path.exists() and marker in path.read_text() else []

        return read

    monkeypatch.setattr(ex, "registry_labels", labels)
    monkeypatch.setattr(planner, "load_states", lambda *a, **k: {})
    monkeypatch.setattr(explain_groups, "circuit_labels", lambda *a: {"c1": ("VERIFIED", "x")})
    circuit = GroupDef("circuit", "C1", "c1", ((1, 3, 1.0),))
    superposition = GroupDef("superposition", "L1/S1", "toy-s1", ((1, 4, 1.0),))
    monkeypatch.setattr(explain_groups, "circuits", fake("circuits", "C1", circuit))
    monkeypatch.setattr(
        explain_groups, "superpositions", fake("superpositions", "S1", superposition)
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    verified = ("VERIFIED", "fires on a", 1.0)
    labels = {"toy/L0/N1-positive": verified, "toy-s1": verified}
    pin = _commit(repo, labels, "C1 S1")
    _commit(repo, labels | {"toy/L0/N2-positive": verified}, "")
    return repo / "wiki", pin


def _pinned(pin, explained=("L0/N1+", "L1/N3+", "L1/N4+")):
    """A record written at ``pin``: L0/N1+ is VERIFIED and L0/N2+ unstudied.

    L1/N3+ and L1/N4+ are members of the groups at ``pin``.
    """
    inputs = SimpleNamespace(explained=list(explained), blocked=[], registry_commit=pin)
    units = [
        _unit("pole", "L0/N1+", "VERIFIED", "fires on a"),
        _unit("pole", "L0/N2+", "unstudied"),
    ]
    return SimpleNamespace(model_name="toy", inputs=inputs, units=units)


def test_registry_commit_is_the_checked_out_commit(drift):
    from openinterpretability.checking.explanation_registry import registry_commit

    wiki, _ = drift
    assert registry_commit(wiki) == _git(wiki.parent, "rev-parse", "HEAD")


def test_a_record_written_before_a_unit_became_verified_still_passes(drift):
    from openinterpretability.checking.explanation_registry import check, registry_mismatches

    wiki, pin = drift
    record = _pinned(pin)
    assert registry_mismatches(record, wiki) != []  # the checkout's registry moved on
    assert check(record, wiki) == ([], [])


def test_a_record_that_matches_the_checkout_is_not_checked_at_its_pin(drift):
    from openinterpretability.checking.explanation_registry import check

    wiki, _ = drift
    record = _pinned("0" * 40, explained=["L0/N1+"])
    record.units[1].status, record.units[1].explanation = "VERIFIED", "fires on a"
    assert check(record, wiki) == ([], [])


def test_a_record_with_no_pin_is_reported_and_still_checked(drift):
    from openinterpretability.checking.explanation_registry import NO_PIN, check

    wiki, _ = drift
    wrong, warnings = check(_pinned(None), wiki)
    assert (
        wrong
        == [
            "L1/N3+ is in the explained set, but the registry has it unstudied",
            "L1/N4+ is in the explained set, but the registry has it unstudied",
            "L0/N2+: the record says unstudied, the registry says VERIFIED",
            NO_PIN,
        ]
        and warnings == []
    )
    honest = _pinned(None, explained=["L0/N1+"])
    honest.units[1].status, honest.units[1].explanation = "VERIFIED", "fires on a"
    assert check(honest, wiki) == ([], [NO_PIN])


def test_a_pin_outside_the_history_fails(drift):
    from openinterpretability.checking.explanation_registry import check

    wiki, _ = drift
    wrong, _ = check(_pinned("f" * 40), wiki)
    assert (
        wrong[-1] == f"at the pinned registry ffffffffffff: its registry pin {'f' * 40} "
        "is not a commit in the history of HEAD"
    )


def test_a_pin_only_the_branch_has_fails_against_the_base_ref(drift):
    """A PR's own commit is an ancestor of its merge commit, but not of the base branch."""
    from openinterpretability.checking.explanation_registry import check

    wiki, pin = drift
    repo = wiki.parent
    _git(repo, "branch", "base", pin)
    branch_only = _git(repo, "rev-parse", "HEAD")
    record = _pinned(branch_only)
    wrong, _ = check(record, wiki, "base")
    assert wrong[-1] == (
        f"at the pinned registry {branch_only[:12]}: its registry pin {branch_only} "
        "is not a commit in the history of base"
    )
    assert check(_pinned(pin), wiki, "base") == ([], [])


@pytest.mark.parametrize("pin", ["HEAD", "abc1234", "--all", "F" * 40, "a" * 41])
def test_a_pin_that_is_not_a_full_commit_id_fails(drift, pin):
    from openinterpretability.checking.explanation_registry import pinned_mismatches

    wiki, _ = drift
    assert pinned_mismatches(_pinned(pin), wiki, pin) == [
        f"its registry pin {pin!r} is not a full commit id"
    ]


def test_a_record_that_disagrees_at_its_pin_too_fails_with_both(drift, monkeypatch):
    from openinterpretability.checking.explanation_registry import check
    from openinterpretability.planning import planner_states

    forgotten = []
    monkeypatch.setattr(planner_states, "forget_reads", forgotten.append)
    wiki, pin = drift
    record = _pinned(pin, explained=["L0/N1+", "L1/N3+", "L1/N4+", "L0/N2+"])
    wrong, warnings = check(record, wiki)
    assert (
        wrong
        == [
            "L1/N3+ is in the explained set, but the registry has it unstudied",
            "L1/N4+ is in the explained set, but the registry has it unstudied",
            "L0/N2+: the record says unstudied, the registry says VERIFIED",
            f"at the pinned registry {pin[:12]}: "
            "L0/N2+ is in the explained set, but the registry has it unstudied",
        ]
        and warnings == []
    )
    assert [p.name for p in forgotten] == ["wiki"] and not forgotten[0].exists()


def test_a_pin_with_none_of_the_registry_paths_reads_an_empty_registry(drift, monkeypatch):
    from openinterpretability.checking import explanation_registry

    wiki, pin = drift
    monkeypatch.setattr(explanation_registry, "_registry_paths",
                        lambda wiki, model: [wiki / "nothing", wiki / "s", wiki / "c"])  # fmt: skip

    def found(record, wiki_dir, groups=None):
        return [str(wiki_dir.exists()), *groups]

    monkeypatch.setattr(explanation_registry, "registry_mismatches", found)
    assert explanation_registry.pinned_mismatches(_pinned(pin), wiki, pin) == ["False"]


def test_a_pin_copies_only_the_registry_paths_of_the_record_model(drift, monkeypatch):
    from openinterpretability.checking import explanation_registry
    from openinterpretability.explain import explain_groups

    wiki, _ = drift
    repo = wiki.parent
    (repo / "elsewhere.txt").write_text("not part of the registry")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "other file")
    pin = _git(repo, "rev-parse", "HEAD")
    models = []
    monkeypatch.setattr(explain_groups, "superpositions", lambda m, d: models.append(m) or [])
    monkeypatch.setattr(explain_groups, "circuits", lambda m, d: models.append(m) or [])

    def found(record, wiki_dir, groups=None):
        return sorted(p.name for p in wiki_dir.parent.iterdir())

    monkeypatch.setattr(explanation_registry, "registry_mismatches", found)
    copied = explanation_registry.pinned_mismatches(_pinned(pin), wiki, pin)
    assert "elsewhere.txt" not in copied and "wiki" in copied
    assert models == ["toy", "toy"]


def test_registry_commit_is_none_with_no_git(drift, monkeypatch):
    from openinterpretability.checking.explanation_registry import registry_commit

    monkeypatch.setenv("PATH", "")
    assert registry_commit(drift[0]) is None


def test_registry_commit_is_none_in_a_repository_with_no_commit(tmp_path):
    from openinterpretability.checking.explanation_registry import registry_commit

    _git(tmp_path, "init", "-q")
    assert registry_commit(tmp_path) is None


def test_reproduce_checks_a_new_record_against_its_wiki(recorded, monkeypatch):  # noqa: F811
    from openinterpretability.checking import explanation_registry

    path, _, _ = recorded
    seen = []

    def check(record, wiki_dir, base_ref):
        seen.append((wiki_dir, base_ref))
        return ["stop here"], []

    monkeypatch.setattr(explanation_registry, "check", check)
    reproducer = SimpleNamespace(new={path.resolve()}, base_ref="origin/main")
    assert check_path(reproducer, path) == ("FAILED", ["stop here"], [])
    assert seen == [(path.resolve().parents[3], "origin/main")] and seen[0][0].name == "wiki"
