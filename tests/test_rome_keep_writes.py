"""The helpers of scripts/rome_keep_writes.py (#6949)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import rome_keep_writes as rw  # noqa: E402


def test_overlap_is_the_share_of_the_base_tokens_kept():
    assert rw.overlap(["a", "b", "c", "d"], ["b", "d", "x"]) == 0.5
    assert rw.overlap([1, 2], [2, 1]) == 1.0 and rw.overlap([], ["a"]) is None


def _reading(consistent=True, kl=0.5, ablation=("a", "b"), write=(1, 2)):
    return {"lookahead_consistent": consistent, "kl": kl, "ablation_tokens": list(ablation),
            "write_tokens": list(write)}  # fmt: skip


def test_compare_gives_the_flip_the_kl_ratio_and_both_overlaps():
    got = rw.compare(_reading(), _reading(False, 1.0, ("a", "z"), (3, 4)))
    assert got == {"lookahead_flipped": True, "kl_ratio": 2.0, "ablation_overlap": 0.5,
                   "write_overlap": 0.0}  # fmt: skip
    same = rw.compare(_reading(kl=0.0, ablation=()), _reading(kl=0.0, ablation=()))
    assert same == {"lookahead_flipped": False, "kl_ratio": None, "ablation_overlap": None,
                    "write_overlap": 1.0}  # fmt: skip


def test_percentile_ranks_abs_u_among_the_layer():
    u = torch.tensor([0.1, -5.0, 0.2, 3.0, 0.0])
    assert rw.percentile(u, 1) == 1.0 and rw.percentile(u, 4) == 0.0
    assert rw.percentile(u, 0) == 0.25


def test_write_reading_runs_the_review_test_and_the_projection(monkeypatch):
    from openinterpretability.core.schemas import LookaheadProfile

    seen = {}

    def profile(runner, prompts, ablation, k):
        seen.update(prompts=prompts, ablation=ablation, k=k)
        return LookaheadProfile(is_lookahead=True, target_upcoming_tokens=["x"], kl_divergence=0.25)

    monkeypatch.setattr(rw, "ablation_profile", profile)
    monkeypatch.setattr(rw, "output_token_projection",
                        lambda runner, layer, idx, pole, k: [(7, 2.0), (3, 1.0)][:k])  # fmt: skip
    monkeypatch.setattr(rw, "submission_unit",
                        lambda sub: SimpleNamespace(ablation=lambda runner: {"z": 1}))  # fmt: skip
    ident = SimpleNamespace(layer=2, neuron_idx=5, pole="positive")
    sub = SimpleNamespace(identifier=ident, lookahead=SimpleNamespace(is_lookahead=False),
                          counterfactuals=[SimpleNamespace(base_prompt="p1"),
                                           SimpleNamespace(base_prompt="p2")])  # fmt: skip
    got = rw.write_reading(object(), SimpleNamespace(submission=sub))
    assert got == {"measured_lookahead": True, "lookahead_consistent": False, "kl": 0.25,
                   "ablation_tokens": ["x"], "write_tokens": [7, 3]}  # fmt: skip
    assert seen == {"prompts": ["p1", "p2"], "ablation": {"z": 1}, "k": rw.TOP_TOKENS}
