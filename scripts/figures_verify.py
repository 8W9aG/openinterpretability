"""The figures of papers/what-predicts-verification/README.md, from its results.jsonl (#3536)."""

from figure_svg import Figure, Panel

# Each method's label, top to bottom. The forest is the first colour, its parts the second,
# and the baselines the third.
METHODS = (
    ("forest", "forest, every feature", "c1"),
    ("no_lookahead", "without the lookahead measure", "c2"),
    ("no_history", "without the earlier attempts", "c2"),
    ("scan_only", "the scan alone", "c2"),
    ("layer_scale", "layer and max activation", "c3"),
    ("verify_odds", "verify_odds's strata", "c3"),
    ("layer", "layer alone", "c3"),
)
CHECKS = (("grouped_cv", "folds grouped by unit"), ("leave_one_model_out", "one model held out"))
NAMES = {
    "lookahead_kl": "lookahead KL", "histogram_kurtosis": "histogram kurtosis",
    "max_activation_rank": "max activation, ranked", "position_r2": "position R²",
    "last_earlier_ba": "last attempt's score", "lens_direction_cosine": "lens direction cosine",
    "input_norm": "input weight norm", "earlier_verified": "an earlier VERIFIED",
    "is_lookahead": "lookahead flag", "best_earlier_ba": "best earlier score",
    "active_share": "active share", "attempt": "attempt number", "depth": "relative depth",
    "token_r2": "token R²", "output_norm": "output weight norm", "partners": "partners",
    "peak_diversity": "peak-token diversity", "logit_kurtosis": "logit-lens kurtosis",
    "top_partner_lift": "top partner's lift", "jacobian_kurtosis": "Jacobian-lens kurtosis",
    "lens_overlap": "lens overlap", "frequency_correlation": "frequency correlation",
    "negative_pole": "negative pole", "mlp_width": "MLP width",
}  # fmt: skip


def _auc(rows: list[dict], check: str, method: str) -> float:
    """One method's AUC in one check.

    Args:
        rows: The paper's results.
        check: ``grouped_cv`` or ``leave_one_model_out``.
        method: The method.
    """
    found = [r for r in rows if r["table"] == "auc" and r["check"] == check]
    return next(r["auc"] for r in found if r["method"] == method)


def aucs(rows: list[dict]) -> Figure:
    """Each method's AUC in both checks.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    lead = next(r for r in rows if r["table"] == "lead" and r["check"] == "grouped_cv")
    fig = Figure(
        ["The forest predicts a pass better than layer and scale,",
         "and keeps most of its lead when one model is held out"],
        ["Each dot is a method's AUC on attempts it never trained on. The line marks",
         "an AUC of 0.5, a guess."],
        f"Two panels. With folds grouped by unit, the forest has an AUC of "
        f"{_auc(rows, 'grouped_cv', 'forest'):.3f}, against "
        f"{_auc(rows, 'grouped_cv', 'layer_scale'):.3f} for layer and max activation, a lead of "
        f"{lead['lead']:.3f} (95% interval {lead['low']:.3f} to {lead['high']:.3f}). With one "
        f"model held out it has {_auc(rows, 'leave_one_model_out', 'forest'):.3f} against "
        f"{_auc(rows, 'leave_one_model_out', 'layer_scale'):.3f}.",
    )  # fmt: skip
    top, height = fig.body_top + 30, 22.0 * len(METHODS)
    for slot, (check, label) in enumerate(CHECKS):
        panel = Panel(fig, (230 + slot * 270, top, 230, height), (0.45, 0.8), (0, len(METHODS)))
        panel.grid_x([0.5, 0.6, 0.7, 0.8], 1)
        panel.vertical(0.5, "axis soft")
        panel.head(label)
        panel.x_title("AUC")
        for i, (method, name, colour) in enumerate(METHODS):
            y = panel.y(len(METHODS) - i - 0.5)
            if slot == 0:
                fig.text(panel.left - 14, y + 4, name, "small", "end")
            value = _auc(rows, check, method)
            fig.line(panel.x(0.45), y, panel.x(value), y, f"s{colour} soft")
            fig.dot(panel.x(value), y, 4.5, f"f{colour}")
    fig.bottom = top + height + 40
    return fig


def importances(rows: list[dict], top_n: int = 12) -> Figure:
    """The forest's features by how much its AUC falls when each one is shuffled.

    Args:
        rows: The paper's results.
        top_n: The features to show.

    Returns:
        The figure.
    """
    found = sorted((r for r in rows if r["table"] == "importance"),
                   key=lambda r: -r["mean_decrease_in_auc"])[:top_n]  # fmt: skip
    best = found[0]
    fig = Figure(
        ["The lookahead measure carries the most,",
         "then the scan's evidence and the pole's scale"],
        ["Each bar is the fall in the forest's out-of-bag AUC when one feature's",
         "values are shuffled, on a forest trained on every attempt."],
        f"A bar chart of the {top_n} most important features. "
        f"{NAMES.get(best['feature'], best['feature'])} is first, at "
        f"{best['mean_decrease_in_auc']:.4f}.",
    )  # fmt: skip
    top, height = fig.body_top + 30, 20.0 * len(found)
    high = max(r["mean_decrease_in_auc"] for r in found)
    panel = Panel(fig, (260, top, 420, height), (0, high * 1.1), (0, len(found)))
    panel.grid_x([0, 0.005, 0.01, 0.015], 3)
    panel.x_title("fall in AUC when shuffled")
    for i, r in enumerate(found):
        y = panel.y(len(found) - i - 0.5)
        fig.text(panel.left - 12, y + 4, NAMES.get(r["feature"], r["feature"]), "small", "end")
        fig.bar(panel.x(0), y - 6, panel.x(r["mean_decrease_in_auc"]) - panel.x(0), 12, "fc1")
    fig.bottom = top + height + 40
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: The paper's results.

    Returns:
        Each figure by its file name in ``media/``.
    """
    return {"auc.svg": aucs(rows), "importance.svg": importances(rows)}
