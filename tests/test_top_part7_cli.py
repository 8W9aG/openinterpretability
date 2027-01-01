"""Unit tests for openinterpretability.cli (Part 7)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import click

from openinterpretability import cli as cli_mod
from openinterpretability.core.contributors import CONTRIBUTOR_ENV
from openinterpretability.core.paths import DEFAULT_WIKI_DIR


def test_cli_attach_ane_load_resolve_and_option_factories(monkeypatch, capsys):
    import huggingface_hub as hf_mod
    import transformers

    import openinterpretability.harness.ane.backend as ane_mod
    import openinterpretability.harness.hooks as hooks_mod
    import openinterpretability.harness.runtime.devices as dev_mod
    import openinterpretability.harness.runtime.memory as mem_mod
    import openinterpretability.harness.runtime.prepare as prep_mod

    # _attach_ane: check for_model args, exact error message when None, and take_lease("ane").
    for_model_calls, leases = [], []
    monkeypatch.setattr(
        ane_mod.AneScan,
        "for_model",
        classmethod(lambda _cls, m, name, rev: for_model_calls.append((m, name, rev)) or None),
    )
    runner = SimpleNamespace(
        model="M",
        model_name="org/m",
        model_revision="rev1",
        device=SimpleNamespace(type="mps"),
        scan_backend=None,
    )
    cli_mod._attach_ane(runner)
    err_msg = capsys.readouterr().err
    assert for_model_calls == [("M", "org/m", "rev1")]
    assert runner.scan_backend is None
    assert err_msg == (
        "Scans run on mps: the ANE needs coremltools (Apple-silicon "
        "Macs), and a model that passed scripts/ane_qualify.py "
        "(openinterpretability/harness/ane/qualified.py).\n"
    )

    monkeypatch.setattr(
        ane_mod.AneScan,
        "for_model",
        classmethod(lambda _cls, m, name, rev: "BACKEND"),
    )
    monkeypatch.setattr(dev_mod, "take_lease", leases.append)
    cli_mod._attach_ane(runner)
    assert runner.scan_backend == "BACKEND"
    assert leases == ["ane"]

    # _resolve_revision: check snapshot_download args and return value.
    snap_calls = []

    def spy_snap(model_name, revision=None, allow_patterns=None):
        snap_calls.append((model_name, revision, allow_patterns))
        return "/cache/snapshots/abc123"

    monkeypatch.setattr(hf_mod, "snapshot_download", spy_snap)
    assert cli_mod._resolve_revision("org/m", "main") == "abc123"
    assert snap_calls == [("org/m", "main", ["config.json"])]

    # _load: verify _resolve_revision, tokenizer, load_causal_lm, and hook runner.
    tok_calls, lm_calls, runner_calls = [], [], []
    monkeypatch.setattr(cli_mod, "_resolve_revision", lambda m, r: f"SHA:{m}:{r}")
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda m, revision=None: tok_calls.append((m, revision)) or "TOK"),
    )
    monkeypatch.setattr(
        mem_mod,
        "load_causal_lm",
        lambda m, dev, dt, rev, **kw: lm_calls.append((m, dev, dt, rev, kw)) or "MODEL",
    )
    monkeypatch.setattr(prep_mod, "prepare_model", lambda _m: None)

    class FakeRunner:
        def __init__(self, model, tokenizer=None):
            runner_calls.append((model, tokenizer))
            self.model = model
            self.tokenizer = tokenizer

    monkeypatch.setattr(hooks_mod, "NeuronHookRunner", FakeRunner)
    r1 = cli_mod._load("org/m", "cpu", "float32", "rev1", "eager")
    assert tok_calls[-1] == ("org/m", "SHA:org/m:rev1")
    assert lm_calls[-1] == (
        "org/m",
        "cpu",
        "float32",
        "SHA:org/m:rev1",
        {"attn_implementation": "eager"},
    )
    assert runner_calls[-1] == ("MODEL", "TOK")
    assert r1.model_name == "org/m"
    assert r1.model_revision == "SHA:org/m:rev1"

    cli_mod._load("org/m", "cpu", "float32", "rev1", None)
    assert lm_calls[-1][4] == {}

    # wiki_dir_option: defaults (exists=False) and explicit (exists=True, help="h").
    @click.command()
    @cli_mod.wiki_dir_option()
    def cmd_default(wiki_dir):
        return wiki_dir

    p_def = cmd_default.params[0]
    assert p_def.opts == ["--wiki-dir"]
    assert p_def.default == DEFAULT_WIKI_DIR
    assert p_def.show_default is True
    assert isinstance(p_def.type, click.Path)
    assert p_def.type.exists is False
    assert p_def.type.file_okay is False
    assert p_def.type.type is Path
    assert p_def.help is None

    @click.command()
    @cli_mod.wiki_dir_option("my help", exists=True)
    def cmd_exists(wiki_dir):
        return wiki_dir

    p_ex = cmd_exists.params[0]
    assert p_ex.type.exists is True
    assert p_ex.help == "my help"

    # contributor_option: opts, envvar, callback, help.
    @click.command()
    @cli_mod.contributor_option("proposer")
    def cmd_contrib(contributor):
        return contributor

    p_c = cmd_contrib.params[0]
    assert p_c.opts == ["--contributor"]
    assert p_c.envvar == CONTRIBUTOR_ENV
    assert p_c.callback is cli_mod._contributor
    assert "proposer's contributor" in p_c.help

    # with_model_options: attaches all model_options to the decorated function.
    @click.command()
    @cli_mod.with_model_options
    def cmd_model(device, dtype):
        return device, dtype

    names = [p.name for p in cmd_model.params]
    assert "device" in names and "dtype" in names
