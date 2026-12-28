"""Tests for scripts/dose_ladder.py (#15672)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from click.testing import CliRunner
from transformers import GPT2Config, GPT2LMHeadModel

from openinterpretability.core.schemas import NeuronIdentifier
from openinterpretability.harness.hook_helpers import replace_pole
from openinterpretability.harness.hooks import NeuronHookRunner
from scripts import dose_ladder as dl


def _write_record(
    wiki: Path,
    model_dir: str,
    layer: int,
    idx: int,
    pole: str,
    stamp: str,
    *,
    status: str = "VERIFIED",
    kind: str = "mlp_neuron_pole",
    pairs_scored: int = 3,
) -> Path:
    """Create a minimal experiment JSON under ``wiki/experiments/``."""
    path = wiki / "experiments" / model_dir / f"L{layer}" / f"N{idx}-{pole}" / f"{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "submission": {
            "identifier": {
                "model_name": model_dir.replace("--", "/"),
                "layer": layer,
                "kind": kind,
                "neuron_idx": idx,
                "pole": pole,
            }
        },
        "verdict": {
            "status": status,
            "causal_metrics": {"target": "next_token_kl", "pairs_scored": pairs_scored},
        },
    }
    path.write_text(json.dumps(data))
    return path


def test_draw_filters_and_deduplicates(tmp_path: Path) -> None:
    """Draw keeps only the latest VERIFIED non-final MLP pole with scored pairs."""
    _write_record(tmp_path, "openai-community--gpt2", 1, 10, "positive", "20261101T000000Z")
    latest = _write_record(
        tmp_path, "openai-community--gpt2", 1, 10, "positive", "20261102T000000Z", pairs_scored=5
    )
    # Excluded: final layer, non-VERIFIED, wrong kind, zero pairs_scored.
    _write_record(tmp_path, "openai-community--gpt2", 11, 20, "positive", "20261101T000000Z")
    _write_record(
        tmp_path,
        "openai-community--gpt2",
        2,
        30,
        "positive",
        "20261101T000000Z",
        status="FALSIFIED",
    )
    _write_record(
        tmp_path, "openai-community--gpt2", 3, 40, "positive", "20261101T000000Z", kind="attn_head"
    )
    _write_record(
        tmp_path, "openai-community--gpt2", 4, 50, "positive", "20261101T000000Z", pairs_scored=0
    )
    _write_record(tmp_path, "Qwen--Qwen2.5-0.5B", 5, 7, "negative", "20261101T000000Z")

    rows = dl.draw(tmp_path, seed=1)
    assert len(rows) == 2
    assert rows[0]["record"] == str(latest)
    assert rows[0]["pairs_scored"] == 5
    assert rows[1]["model"] == "Qwen--Qwen2.5-0.5B"
    assert rows[1]["pole"] == "negative"


def test_dosed_batch_injector_matches_replace_pole() -> None:
    """Dose 0 is identity, dose 1 equals replace_pole, and opposite pole stays intact."""
    act = torch.tensor([[[2.0, -3.0], [-1.0, 4.0]]] * 4)
    src = torch.tensor([[[6.0, -7.0], [5.0, 0.0]]])
    inject = dl._dosed_batch_injector(
        [(0, 0.0), (0, 0.5), (0, 1.0), (0, 2.0)], slice(None), src, "positive"
    )
    out = inject(act)

    assert torch.allclose(out[0], act[0])
    # Positive pole: token 0 moves 2 -> 6 (+4); token 1 moves 0 -> 5 (+5) on top of -1.
    assert torch.allclose(out[1, :, 0], torch.tensor([4.0, 1.5]))
    assert torch.allclose(out[2, :, 0], replace_pole(act[2, :, 0], src[0, :, 0], "positive"))
    assert torch.allclose(out[3, :, 0], torch.tensor([10.0, 9.0]))
    # Untouched neuron index 1 stays unchanged in every row.
    assert torch.allclose(out[:, :, 1], act[:, :, 1])


def test_curve_stats_linear_quadratic_and_flat() -> None:
    """curve_stats distinguishes linear, quadratic, and flat curves."""
    linear = [2.0 * d for d in dl.DOSES]
    s_lin = dl.curve_stats(linear)
    assert s_lin["slope"] == pytest.approx(2.0)
    assert s_lin["r2"] == pytest.approx(1.0)
    assert s_lin["sat_1_5"] == pytest.approx(1.0)
    assert s_lin["sat_2_0"] == pytest.approx(1.0)

    quad = [d * d for d in dl.DOSES]
    s_quad = dl.curve_stats(quad)
    assert s_quad["r2"] == pytest.approx(1.0 - 50.0 / 288.0, abs=1e-6)
    assert s_quad["sat_1_5"] > 1.0
    assert s_quad["sat_2_0"] > 1.0

    flat = [0.0 for _ in dl.DOSES]
    s_flat = dl.curve_stats(flat)
    assert s_flat["r2"] is None
    assert s_flat["sat_1_5"] is None
    assert s_flat["sat_2_0"] is None


def test_quantiles_empty_and_nonempty() -> None:
    """_quantiles handles empty lists and computes median, IQR, and negative share."""
    assert dl._quantiles([]) == {
        "n": 0,
        "median": None,
        "q25": None,
        "q75": None,
        "neg_share": None,
    }
    q = dl._quantiles([-2.0, -1.0, 1.0, 3.0, math.nan])
    assert q["n"] == 4
    assert q["median"] == 0.0
    assert q["neg_share"] == 0.5


def test_measure_pair_and_summarise_on_tiny_gpt2() -> None:
    """measure_pair runs all three modes and summarise aggregates pole and null stats."""
    torch.manual_seed(0)
    config = GPT2Config(n_layer=2, n_embd=8, n_head=2, n_inner=16, vocab_size=32)
    model = GPT2LMHeadModel(config).eval()

    class _FakeTokenizer:
        """Minimal whitespace tokenizer for the tiny GPT-2 test model.

        Fixed token IDs replace ``hash()``, which changes with ``PYTHONHASHSEED``
        and can map both prompts to colliding IDs (#16108).
        """

        pad_token = "<pad>"
        eos_token = "<eos>"
        _vocab: dict[str, int] = {
            "alpha": 1,
            "beta": 2,
            "gamma": 3,
            "delta": 4,
            "epsilon": 5,
            "zeta": 6,
        }

        def __call__(
            self, texts: list[str], return_tensors: str = "pt", padding: bool = True
        ) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.tensor([self.encode(t) for t in texts])}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [self._vocab[tok] for tok in text.split()]

    runner = NeuronHookRunner(model, tokenizer=_FakeTokenizer())
    probe_ident = NeuronIdentifier(model_name="tiny", layer=0, neuron_idx=0, pole="positive")
    # Find a neuron whose positive pole actually changes between the two prompts.
    _, _, change = dl._neuron_changes(runner, probe_ident, "alpha beta gamma", "delta epsilon zeta")
    active_idx = int(change.argmax())
    ident = NeuronIdentifier(model_name="tiny", layer=0, neuron_idx=active_idx, pole="positive")

    measured = dl.measure_pair(
        runner, ident, "alpha beta gamma", "delta epsilon zeta", 0, null_units=3, batch_size=4
    )
    assert measured is not None
    assert len(measured["nulls"]) == 3
    for mode, _, _ in dl.MODES:
        for metric in dl.METRICS:
            assert len(measured["pole"][mode][metric]) == len(dl.DOSES)
            assert measured["pole"][mode][metric][0] == 0.0

    # Identical base and counterfactual prompts produce zero change -> None.
    assert (
        dl.measure_pair(
            runner, ident, "alpha beta gamma", "alpha beta gamma", 1, null_units=3, batch_size=4
        )
        is None
    )

    summary = dl.summarise(
        [
            {
                "model": "tiny",
                "layer": 0,
                "neuron_idx": active_idx,
                "pole": "positive",
                "pairs": [measured],
            }
        ]
    )
    assert summary["n_poles"] == 1
    assert "tiny" in summary["by_model"]
    assert summary["all"]["pole"]["proj"]["direct"]["r2"]["n"] == 1


def test_cli_sample_and_report(tmp_path: Path) -> None:
    """CLI sample and report subcommands write valid JSONL and JSON outputs."""
    _write_record(tmp_path, "openai-community--gpt2", 2, 5, "positive", "20261101T000000Z")
    sample_out = tmp_path / "sample.jsonl"
    runner = CliRunner()
    res = runner.invoke(
        dl.cli, ["sample", "--wiki-dir", str(tmp_path), "--out", str(sample_out), "--seed", "7"]
    )
    assert res.exit_code == 0, res.output
    assert len(sample_out.read_text().splitlines()) == 1

    # Build a synthetic measured row and run report.
    unit = {
        "direct": {
            "kl": [0.01 * d * d for d in dl.DOSES],
            "sqrt_kl": [0.1 * d for d in dl.DOSES],
            "proj": [1.0 * d for d in dl.DOSES],
        },
        "frozen": {
            "kl": [0.01 * d * d for d in dl.DOSES],
            "sqrt_kl": [0.1 * d for d in dl.DOSES],
            "proj": [1.0 * d for d in dl.DOSES],
        },
        "unfrozen": {
            "kl": [0.0064 * d * d for d in dl.DOSES],
            "sqrt_kl": [0.08 * d for d in dl.DOSES],
            "proj": [0.8 * d for d in dl.DOSES],
        },
    }
    rows_path = tmp_path / "rows.jsonl"
    report_path = tmp_path / "report.json"
    rows_path.write_text(
        json.dumps(
            {
                "model": "openai-community--gpt2",
                "layer": 2,
                "neuron_idx": 5,
                "pole": "positive",
                "pairs": [{"pair_index": 0, "pole": unit, "nulls": [unit]}],
            }
        )
        + "\n"
    )
    res2 = runner.invoke(dl.cli, ["report", "--rows", str(rows_path), "--out", str(report_path)])
    assert res2.exit_code == 0, res2.output
    rep = json.loads(report_path.read_text())
    assert rep["all"]["pole"]["proj"]["gap"]["slope"]["median"] == pytest.approx(-0.2)
    assert rep["all"]["pole"]["proj"]["gap"]["rel_frozen"]["median"] == pytest.approx(-0.2)
    assert rep["all"]["pole"]["proj"]["gap"]["r2"]["median"] == pytest.approx(1.0)
