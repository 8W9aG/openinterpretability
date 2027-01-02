"""Lightweight token-level pointer head architectures and corpus training (#16465)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

POINTER_RANK = 64
POINTER_MIN_POS = 4
TRAIN_EPOCHS = 30
TRAIN_BATCH_SIZE = 64
TRAIN_LR = 3e-3
TRAIN_WEIGHT_DECAY = 1e-2
PRIMARY_SEEDS = (16465, 16466, 16467)
CONTROL_SEEDS = (16501, 16502, 16503, 16504, 16505)
STRENGTH_GRID = (0.25, 0.50, 0.75, 1.00, 1.50, 2.00)

ARCH_SPECS: tuple[tuple[str, str, bool, str], ...] = (
    ("ptr_sentinel_prev", "prev", True, "mixture"),
    ("ptr_sentinel_curr", "curr", True, "mixture"),
    ("ptr_sentinel_dual", "dual", True, "mixture"),
    ("ptr_sentinel_nodist", "dual", False, "mixture"),
    ("ptr_logit_dual", "dual", True, "logit_bonus"),
)


@dataclass(frozen=True)
class WindowBatchData:
    """Frozen residual states and exact base next-token statistics for corpus windows."""

    h_seq: torch.Tensor
    ids: torch.Tensor
    p_base_target: torch.Tensor
    lse_out: torch.Tensor
    target_logit: torch.Tensor
    prefix_logits: torch.Tensor
    first_occ: torch.Tensor
    base_nll: float


@dataclass(frozen=True)
class TrainResult:
    """Trained pointer head and its corpus validation metrics."""

    head: PointerHead
    best_epoch: int
    base_val_nll: float
    best_val_nll: float
    val_nll_delta: float
    param_count: int
    learned_scale: float


def build_key_states(h_norm: torch.Tensor, key_mode: str) -> torch.Tensor:
    """Build per-position key features from standardised hidden states.

    Args:
        h_norm: Standardised residual states of shape ``[B, T, D]``.
        key_mode: Key source: ``"prev"``, ``"curr"``, or ``"dual"``.

    Returns:
        Key feature tensor of shape ``[B, T, D]`` or ``[B, T, 2D]``.
    """
    if key_mode == "curr":
        return h_norm
    prev = torch.cat([torch.zeros_like(h_norm[:, :1, :]), h_norm[:, :-1, :]], dim=1)
    if key_mode == "prev":
        return prev
    if key_mode == "dual":
        return torch.cat([prev, h_norm], dim=-1)
    raise ValueError(f"Unknown key_mode: {key_mode}")


class PointerHead(nn.Module):
    """Low-rank token-level pointer sentinel head over frozen residual states."""

    def __init__(
        self,
        d_model: int,
        mean: torch.Tensor,
        std: torch.Tensor,
        key_mode: str = "dual",
        use_dist: bool = True,
        head_mode: str = "mixture",
        rank: int = POINTER_RANK,
        init_scale: float = 0.6,
    ) -> None:
        """Initialise projections, sentinel scorer, and optional distance bias.

        Args:
            d_model: Frozen model residual dimension.
            mean: Corpus-train feature mean of shape ``[D]``.
            std: Corpus-train feature standard deviation of shape ``[D]``.
            key_mode: Key source: ``"prev"``, ``"curr"``, or ``"dual"``.
            use_dist: Whether to add the two-parameter relative-distance bias.
            head_mode: Either ``"mixture"`` or ``"logit_bonus"``.
            rank: Low-rank query/key projection dimension.
            init_scale: Initial positive logit-bonus scale for ``"logit_bonus"`` mode.
        """
        super().__init__()
        self.d_model = d_model
        self.key_mode = key_mode
        self.use_dist = use_dist
        self.head_mode = head_mode
        self.rank = rank
        self.register_buffer("feat_mean", mean.detach().float().clone())
        self.register_buffer("feat_std", std.detach().float().clamp(min=1e-5).clone())
        key_dim = 2 * d_model if key_mode == "dual" else d_model
        self.q_proj = nn.Linear(d_model, rank)
        self.k_proj = nn.Linear(key_dim, rank)
        self.sent_head = nn.Linear(d_model, 1)
        # Start near the base model (sentinel prob ~0.95 with log(n_keys) offset).
        nn.init.zeros_(self.sent_head.weight)
        nn.init.constant_(self.sent_head.bias, 3.0)
        if use_dist:
            self.dist_slope = nn.Parameter(torch.tensor(0.0))
            self.dist_recent = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_parameter("dist_slope", None)
            self.register_parameter("dist_recent", None)
        if head_mode == "logit_bonus":
            inv_sp = math.log(math.expm1(max(init_scale, 1e-3)))
            self.raw_scale = nn.Parameter(torch.tensor(inv_sp))
        else:
            self.register_parameter("raw_scale", None)

    def bonus_scale(self) -> torch.Tensor:
        """Return positive logit-bonus scale for ``logit_bonus`` mode.

        Returns:
            Positive scalar tensor, or 1.0 in ``mixture`` mode.
        """
        if self.raw_scale is None:
            return torch.tensor(1.0, device=self.feat_mean.device)
        return F.softplus(self.raw_scale)

    def param_count(self) -> int:
        """Count trainable scalar parameters in this head.

        Returns:
            Integer count of parameters with ``requires_grad=True``.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward_window(
        self,
        h_seq: torch.Tensor,
        sentinel_shift: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute causal prefix pointer weights and sentinel probabilities for a window.

        Args:
            h_seq: Post-final-norm residual states of shape ``[B, T, D]``.
            sentinel_shift: Additive shift on the sentinel logit.

        Returns:
            Tuple ``(alpha [B, T, T], sentinel_g [B, T])``.
        """
        bsz, seq_len, _ = h_seq.shape
        device = h_seq.device
        h_norm = (h_seq - self.feat_mean) / self.feat_std
        q = self.q_proj(h_norm)
        k = self.k_proj(build_key_states(h_norm, self.key_mode))
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(self.rank))
        pos = torch.arange(seq_len, device=device)
        delta = pos.unsqueeze(1) - pos.unsqueeze(0)
        if self.use_dist and self.dist_slope is not None and self.dist_recent is not None:
            log_dist = torch.log1p(delta.clamp(min=0).float())
            scores = scores + self.dist_slope * log_dist + self.dist_recent * (delta == 0).float()
        # Exclude key position 0 for prev/dual modes because no h_{-1} state exists.
        min_key = 0 if self.key_mode == "curr" else 1
        valid = (delta >= 0) & (pos.unsqueeze(0) >= min_key)
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        # Add log(n_keys) so sentinel probability is invariant to prefix length.
        n_keys = valid.sum(dim=-1, keepdim=True).clamp(min=1).float()
        sent = self.sent_head(h_norm) + torch.log(n_keys).unsqueeze(0) + sentinel_shift
        all_logits = torch.cat([scores, sent], dim=-1)
        probs = F.softmax(all_logits, dim=-1)
        return probs[:, :, :seq_len], probs[:, :, seq_len]

    def score_query(
        self,
        h_prefix: torch.Tensor,
        query_idx: int,
        key_perm: torch.Tensor | None = None,
        sentinel_shift: float = 0.0,
    ) -> tuple[torch.Tensor, float]:
        """Score one query position against its prefix residual states.

        Args:
            h_prefix: Residual states of shape ``[T_prefix, D]`` up to ``query_idx``.
            query_idx: Zero-based query index (typically ``T_prefix - 1``).
            key_perm: Optional permutation tensor over valid key indices for ablation.
            sentinel_shift: Additive shift on the sentinel logit.

        Returns:
            Tuple ``(alpha [T_prefix], sentinel_g)``.
        """
        h_norm = (h_prefix - self.feat_mean) / self.feat_std
        q = self.q_proj(h_norm[query_idx])
        k_all = self.k_proj(build_key_states(h_norm.unsqueeze(0), self.key_mode)[0])
        min_key = 0 if self.key_mode == "curr" else 1
        t_len = query_idx + 1
        if t_len <= min_key:
            return torch.zeros(t_len, device=h_prefix.device), 1.0
        k_valid = k_all[min_key:t_len]
        # Permute valid prefix keys when running the shuffled-key ablation control.
        if key_perm is not None:
            k_valid = k_valid[key_perm]
        scores = torch.matmul(k_valid, q) / math.sqrt(float(self.rank))
        if self.use_dist and self.dist_slope is not None and self.dist_recent is not None:
            dists = torch.arange(t_len - 1 - min_key, -1, -1, device=h_prefix.device)
            scores = (
                scores
                + self.dist_slope * torch.log1p(dists.float())
                + self.dist_recent * (dists == 0).float()
            )
        n_valid = max(t_len - min_key, 1)
        sent = (
            self.sent_head(h_norm[query_idx : query_idx + 1]).squeeze(0)
            + math.log(float(n_valid))
            + sentinel_shift
        )
        probs = F.softmax(torch.cat([scores, sent], dim=0), dim=0)
        alpha = torch.zeros(t_len, device=h_prefix.device)
        alpha[min_key:t_len] = probs[:-1]
        return alpha, float(probs[-1])


def mixture_window_loss(
    alpha: torch.Tensor,
    sentinel_g: torch.Tensor,
    ids: torch.Tensor,
    p_base_target: torch.Tensor,
    min_pos: int = POINTER_MIN_POS,
) -> torch.Tensor:
    """Compute exact pointer-sentinel mixture NLL across valid window positions.

    Args:
        alpha: Pointer probabilities ``[B, T, T]``.
        sentinel_g: Sentinel probabilities ``[B, T]``.
        ids: Token IDs ``[B, T]``.
        p_base_target: Base model target probabilities ``[B, T - 1]``.
        min_pos: First query position included in the loss.

    Returns:
        Scalar mean NLL tensor in nats.
    """
    seq_len = ids.shape[1]
    targets = ids[:, min_pos + 1 : seq_len]
    # Match target token ID y_t = ids[:, t+1] against every prefix token x_j = ids[:, j].
    matches = (ids[:, None, :] == targets[:, :, None]).float()
    ptr_target = (alpha[:, min_pos : seq_len - 1, :] * matches).sum(dim=-1)
    p_mix = sentinel_g[:, min_pos : seq_len - 1] * p_base_target[:, min_pos:] + ptr_target
    return -torch.log(p_mix.clamp(min=1e-12)).mean()


def logit_bonus_window_loss(
    alpha: torch.Tensor,
    ids: torch.Tensor,
    prefix_logits: torch.Tensor,
    first_occ: torch.Tensor,
    lse_out: torch.Tensor,
    target_logit: torch.Tensor,
    scale: torch.Tensor,
    min_pos: int = POINTER_MIN_POS,
) -> torch.Tensor:
    """Compute exact shifted next-token NLL for additive pointer logit bonuses.

    Args:
        alpha: Pointer probabilities ``[B, T, T]``.
        ids: Token IDs ``[B, T]``.
        prefix_logits: Base logits ``[B, T - 1, T - 1]`` for prefix positions.
        first_occ: Boolean mask ``[B, T - 1, T - 1]`` True at first occurrence of each token.
        lse_out: Log-sum-exp of non-prefix logits ``[B, T - 1]``.
        target_logit: Base target logits ``[B, T - 1]``.
        scale: Positive scalar bonus multiplier.
        min_pos: First query position included in the loss.

    Returns:
        Scalar mean shifted NLL tensor in nats.
    """
    seq_len = ids.shape[1]
    t_len = seq_len - 1
    p_ids = ids[:, :t_len]
    # Aggregate pointer mass across duplicate occurrences of each token onto its first index.
    same_tok = (p_ids[:, :, None] == p_ids[:, None, :]).float()
    a_sub = alpha[:, min_pos:t_len, :t_len]
    agg_w = torch.matmul(a_sub, same_tok)
    shifted = prefix_logits[:, min_pos:, :] + scale * agg_w
    shifted = shifted.masked_fill(~first_occ[:, min_pos:, :], float("-inf"))
    lse_in = torch.logsumexp(shifted, dim=-1)
    lse_new = torch.logaddexp(lse_in, lse_out[:, min_pos:])
    targets = ids[:, min_pos + 1 : seq_len]
    matches = (p_ids[:, None, :] == targets[:, :, None]).float()
    target_w = (a_sub * matches).sum(dim=-1)
    log_p = (target_logit[:, min_pos:] + scale * target_w) - lse_new
    return -log_p.mean()


def _eval_batch_loss(head: PointerHead, data: WindowBatchData, device: torch.device) -> float:
    """Evaluate exact mean NLL of ``head`` on ``data`` in batches without gradients.

    Args:
        head: Pointer head to evaluate.
        data: Window batch dataset.
        device: Torch device.

    Returns:
        Mean NLL in nats across all windows.
    """
    head.eval()
    total_loss, total_n = 0.0, 0
    n_win = data.h_seq.shape[0]
    # Batch validation windows so evaluation stays bounded in device memory.
    with torch.no_grad():
        for start in range(0, n_win, TRAIN_BATCH_SIZE):
            end = min(start + TRAIN_BATCH_SIZE, n_win)
            h_b = data.h_seq[start:end].to(device)
            ids_b = data.ids[start:end].to(device)
            alpha, g = head.forward_window(h_b)
            if head.head_mode == "mixture":
                loss = mixture_window_loss(
                    alpha, g, ids_b, data.p_base_target[start:end].to(device)
                )
            else:
                loss = logit_bonus_window_loss(
                    alpha,
                    ids_b,
                    data.prefix_logits[start:end].to(device),
                    data.first_occ[start:end].to(device),
                    data.lse_out[start:end].to(device),
                    data.target_logit[start:end].to(device),
                    head.bonus_scale(),
                )
            bsz = end - start
            total_loss += float(loss) * bsz
            total_n += bsz
    return total_loss / float(max(total_n, 1))


def train_pointer_head(  # long-function: AdamW cosine training loop with val checkpointing
    train_data: WindowBatchData,
    val_data: WindowBatchData,
    key_mode: str,
    use_dist: bool,
    head_mode: str,
    seed: int,
    device: str,
    init_scale: float = 0.6,
    epochs: int = TRAIN_EPOCHS,
) -> TrainResult:
    """Train one pointer head on corpus-train and pick the best corpus-val epoch.

    Args:
        train_data: Corpus-train window data.
        val_data: Corpus-val window data.
        key_mode: Key source (``"prev"``, ``"curr"``, or ``"dual"``).
        use_dist: Whether to include the relative-distance bias.
        head_mode: Either ``"mixture"`` or ``"logit_bonus"``.
        seed: Deterministic training seed.
        device: Torch device string.
        init_scale: Initial logit-bonus scale.
        epochs: Number of AdamW epochs.

    Returns:
        :class:`TrainResult` holding the best validation checkpoint on CPU.
    """
    torch.manual_seed(seed)
    dev = torch.device(device)
    flat_h = train_data.h_seq.reshape(-1, train_data.h_seq.shape[-1])
    mean = flat_h.mean(dim=0)
    std = flat_h.std(dim=0)
    head = PointerHead(
        d_model=train_data.h_seq.shape[-1],
        mean=mean,
        std=std,
        key_mode=key_mode,
        use_dist=use_dist,
        head_mode=head_mode,
        init_scale=init_scale,
    ).to(dev)
    decay_params = [p for p in head.parameters() if p.ndim >= 2]
    no_decay_params = [p for p in head.parameters() if p.ndim < 2]
    # Exclude biases and scalar parameters from weight decay so sentinel logits stay free.
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": TRAIN_WEIGHT_DECAY},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=TRAIN_LR,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    n_win = train_data.h_seq.shape[0]
    best_val = _eval_batch_loss(head, val_data, dev)
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    gen = torch.Generator().manual_seed(seed)

    for epoch in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(n_win, generator=gen)
        for start in range(0, n_win, TRAIN_BATCH_SIZE):
            idx = perm[start : start + TRAIN_BATCH_SIZE]
            h_b = train_data.h_seq[idx].to(dev)
            ids_b = train_data.ids[idx].to(dev)
            opt.zero_grad()
            alpha, g = head.forward_window(h_b)
            if head_mode == "mixture":
                loss = mixture_window_loss(alpha, g, ids_b, train_data.p_base_target[idx].to(dev))
            else:
                loss = logit_bonus_window_loss(
                    alpha,
                    ids_b,
                    train_data.prefix_logits[idx].to(dev),
                    train_data.first_occ[idx].to(dev),
                    train_data.lse_out[idx].to(dev),
                    train_data.target_logit[idx].to(dev),
                    head.bonus_scale(),
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        sched.step()
        val_nll = _eval_batch_loss(head, val_data, dev)
        if val_nll < best_val:
            best_val = val_nll
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_state)
    head.cpu().eval()
    return TrainResult(
        head=head,
        best_epoch=best_epoch,
        base_val_nll=val_data.base_nll,
        best_val_nll=best_val,
        val_nll_delta=best_val - val_data.base_nll,
        param_count=head.param_count(),
        learned_scale=float(head.bonus_scale().detach()),
    )


def make_random_init_head(
    train_data: WindowBatchData,
    seed: int,
    key_mode: str = "dual",
    use_dist: bool = True,
) -> PointerHead:
    """Build an untrained random-initialisation pointer head for null control.

    Args:
        train_data: Corpus-train window data for feature standardisation.
        seed: Deterministic initialisation seed.
        key_mode: Key source matching the primary architecture.
        use_dist: Distance-bias flag matching the primary architecture.

    Returns:
        Untrained :class:`PointerHead` in eval mode on CPU.
    """
    torch.manual_seed(seed)
    flat_h = train_data.h_seq.reshape(-1, train_data.h_seq.shape[-1])
    head = PointerHead(
        d_model=train_data.h_seq.shape[-1],
        mean=flat_h.mean(dim=0),
        std=flat_h.std(dim=0),
        key_mode=key_mode,
        use_dist=use_dist,
        head_mode="mixture",
    )
    head.eval()
    return head
