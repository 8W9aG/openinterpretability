"""The helpers of scripts/neuron_mixes.py (#8708)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import neuron_features as nf  # noqa: E402
import neuron_mixes as nm  # noqa: E402

from tests.test_neuron_features import (  # noqa: E402,F401  (preset and runner are fixtures)
    LATENTS,
    NAME,
    SPEC,
    dictionary,
    preset,
    runner,
)


def unit(v):
    """``v`` scaled to unit length along its last axis."""
    return v / v.norm(dim=-1, keepdim=True)


def brute_cone_fit(atoms: torch.Tensor, x: torch.Tensor) -> float:
    """The cone fit by projected gradient descent, for comparison."""
    coef = torch.zeros(atoms.shape[0], dtype=torch.float64)
    step = 1.0 / float(torch.linalg.matrix_norm(atoms @ atoms.T, ord=2))
    for _ in range(20000):
        coef = (coef - step * (atoms @ (atoms.T @ coef - x))).clamp_min(0)
    proj = atoms.T @ coef
    return 0.0 if proj.norm() == 0 else float(proj @ x / proj.norm())


@pytest.mark.parametrize("seed", range(6))
def test_cone_fit_matches_a_projected_gradient_solve(seed):
    g = torch.Generator().manual_seed(seed)
    atoms = unit(torch.randn(4, 6, generator=g, dtype=torch.float64))
    x = unit(torch.randn(6, generator=g, dtype=torch.float64))
    fit = nm.cone_fit(atoms @ atoms.T, atoms @ x)
    assert float(fit) == pytest.approx(brute_cone_fit(atoms, x), abs=1e-4)


def test_cone_fit_is_zero_when_every_atom_points_away():
    atoms = -torch.eye(2, dtype=torch.float64)
    x = unit(torch.tensor([1.0, 1.0], dtype=torch.float64))
    assert float(nm.cone_fit(atoms @ atoms.T, atoms @ x)) == 0.0


def test_cone_fit_is_one_for_a_positive_sum_of_atoms():
    atoms = torch.eye(3, dtype=torch.float64)[:2]
    x = unit(torch.tensor([2.0, 1.0, 0.0], dtype=torch.float64))
    assert float(nm.cone_fit(atoms @ atoms.T, atoms @ x)) == pytest.approx(1.0)


def gated(width=3, d=3):
    """Gate and up reads, and down writes, all the identity."""
    return {"gate": torch.eye(width, d), "up": torch.eye(width, d)}, torch.eye(width, d)


def test_pole_atoms_takes_the_best_channel_and_orients_the_write():
    n_in, n_out = gated()
    single, channel = nm.pole_atoms(torch.tensor([[0.0, 0.0, -1.0]]),
                                    torch.tensor([[0.0, 0.0, -1.0]]), n_in, n_out)  # fmt: skip
    # Neuron 2's negative pole (index width + 2) reads −up (channel 1) and writes −down.
    assert float(single[0, 5]) == pytest.approx(1.0)
    assert int(channel[0, 5]) == 1
    assert float(single[0, 2]) == pytest.approx(-1.0)


def test_greedy_at_k1_is_the_single_neuron_score(runner):  # noqa: F811
    d = dictionary(runner)
    reads, writes, n_in, n_out = nf.vectors(runner, SPEC, 1, d)
    with torch.no_grad():
        fits, picks = nm.greedy(reads, writes, n_in, n_out)
        best, neuron, pole, _ = nf.scores(reads, writes, n_in, n_out)
    assert fits[:, 0].tolist() == pytest.approx(best.clamp_min(0).tolist(), abs=1e-5)
    width = n_out.shape[0]
    assert picks[:, 0].tolist() == (pole * width + neuron).tolist()
    assert (fits[:, 1:] >= fits[:, :-1] - 1e-6).all()  # a larger set never fits worse


def test_greedy_finds_a_mix_of_two_poles():
    g = torch.Generator().manual_seed(0)
    d, width = 40, 30
    n_in = {"gate": unit(torch.randn(width, d, generator=g)),
            "up": unit(torch.randn(width, d, generator=g))}  # fmt: skip
    n_out = unit(torch.randn(width, d, generator=g))
    # Neuron 3's positive pole and neuron 7's negative pole, read by their gates.
    reads = unit(n_in["gate"][3] + n_in["gate"][7]).unsqueeze(0)
    writes = unit(n_out[3] - n_out[7]).unsqueeze(0)
    fits, picks = nm.greedy(reads, writes, n_in, n_out, max_k=3, pool=10)
    assert float(fits[0, 0]) < 0.8
    assert float(fits[0, 1]) == pytest.approx(1.0, abs=1e-4)
    assert set(picks[0, :2].tolist()) == {3, width + 7}
    assert picks.shape == (1, 3)


def test_greedy_never_takes_both_poles_of_one_neuron():
    n_in, n_out = gated(width=2, d=2)
    fits, picks = nm.greedy(torch.eye(2)[:1], torch.eye(2)[:1], n_in, n_out, max_k=2)
    assert len({int(p) % 2 for p in picks[0]}) == 2
    assert fits.shape == (1, 2)


def test_batched_and_null_run_in_chunks(monkeypatch):
    monkeypatch.setattr(nm, "CHUNK", 3)
    monkeypatch.setattr(nm, "NULL_DRAWS", 7)
    g = torch.Generator().manual_seed(1)
    n_in = {"in": unit(torch.randn(12, 16, generator=g))}
    n_out = unit(torch.randn(12, 16, generator=g))
    reads, writes = unit(torch.randn(5, 16, generator=g)), unit(torch.randn(5, 16, generator=g))
    fits, picks = nm.batched(reads, writes, n_in, n_out, "cpu")
    whole = nm.greedy(reads, writes, n_in, n_out)
    torch.testing.assert_close(fits, whole[0])
    assert picks.tolist() == whole[1].tolist()
    for centre in (True, False):
        assert nm.null(n_in, n_out, 16, centre, 0, "cpu").shape == (7, nm.MAX_K)


def test_layer_row_counts_shares_verified_sets_and_the_null():
    fits = torch.tensor([[0.5, 0.75], [0.8, 0.95]])
    picks = torch.tensor([[4, 9], [2, 4]])
    null_fits = torch.tensor([[0.1, 0.72], [0.2, 0.3]])
    row = nm.layer_row(3, fits, picks, null_fits, {9})
    assert (row["layer"], row["latents"]) == (3, 2)
    assert row["k1"]["share_0.7"] == 0.5 and row["k1"]["with_verified_0.7"] == 0
    assert row["k2"]["share_0.7"] == 1.0 and row["k2"]["share_0.9"] == 0.5
    assert row["k2"]["with_verified_0.7"] == 1  # latent 0's set holds pole 9 at k = 2
    assert row["k2"]["null_share_0.7"] == 0.5 and row["k1"]["null_share_0.7"] == 0.0


def test_main_writes_a_row_for_each_layer(preset, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setitem(nm.DICTIONARIES, NAME, SPEC)
    monkeypatch.setattr(nm, "load_spec", lambda _s, layer, _d: dictionary(preset, layer))
    monkeypatch.setattr(nm, "load_runner", lambda _name: preset)
    monkeypatch.setattr(nm, "NULL_DRAWS", 16)
    monkeypatch.setattr(nm, "studied", lambda _m: {
        (1, 0, "positive"): SimpleNamespace(verified=True),
        (1, 1, "negative"): SimpleNamespace(verified=False)})  # fmt: skip
    out = tmp_path / "rows.jsonl"
    result = CliRunner().invoke(nm.main, ["--out", str(out), "--dictionary", NAME])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["layer"] for r in rows] == [0, 1]
    assert all(r["latents"] == LATENTS for r in rows)
    # Latent 0 of layer 1 is neuron 0's positive pole, which is VERIFIED.
    assert rows[1]["k1"]["with_verified_0.7"] >= 1
    assert rows[0]["k1"]["with_verified_0.7"] == 0
