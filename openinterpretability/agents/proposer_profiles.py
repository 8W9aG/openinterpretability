"""How the proposer's prompt describes a unit that is not a neuron pole.

A head is described by its attention-pattern scores and its OV lens, and a dictionary feature by its
dictionary's fit. A superposition is described by its member neurons and their weights.
"""

from __future__ import annotations

from openinterpretability.core.schemas import DictionaryProfile, HeadProfile, SuperpositionProfile

SHOWN_MEMBERS = 20  # the largest members by weight that the prompt lists


def format_head_profile(profile: HeadProfile) -> str:
    """The proposer's note on what a head's strength is, and its pattern scores.

    Args:
        profile: Head profile holding attention-pattern scores, OV lens and clusters.

    Returns:
        Multi-line description of the head's strength definition, pattern scores, OV lens
        and cluster notes.

    Examples:
        >>> prof = HeadProfile(
        ...     mean_output=[0.0], mean_tokens=10, previous_token_score=0.8,
        ...     duplicate_token_score=0.1, induction_score=0.2,
        ...     pattern_sequences=4, pattern_length=8, pattern_seed=0,
        ... )
        >>> "previous token 0.80" in format_head_profile(prof)
        True
    """
    return (
        f"Strength is |W_O (z - mean z)|: how far the head's write to the residual stream is "
        f"from its average write. Attention-pattern scores on {profile.pattern_sequences} "
        f"random {profile.pattern_length}-token sequences repeated twice (0-1; mean attention "
        f"weight): previous token {profile.previous_token_score:.2f}, duplicate token "
        f"{profile.duplicate_token_score:.2f}, induction (to the token after an earlier copy "
        f"of the current one) {profile.induction_score:.2f}.\n"
        + format_ov_lens(profile)
        + format_head_clusters(profile)
    )


def format_head_clusters(profile: HeadProfile) -> str:
    """The proposer's note on whether the head's top pairs split into clusters (#8936).

    Args:
        profile: The head's profile.

    Returns:
        One line, and a line for each cluster when a set splits above its null. "" when
        the profile has no clusters.

    Examples:
        >>> prof = HeadProfile(
        ...     mean_output=[0.0], mean_tokens=10, previous_token_score=0.0,
        ...     duplicate_token_score=0.0, induction_score=0.0,
        ...     pattern_sequences=4, pattern_length=8, pattern_seed=0,
        ... )
        >>> format_head_clusters(prof)
        ''
    """
    found = profile.clusters
    if found is None:
        return ""
    scores = ", ".join(
        f"{s.vectors.upper()} {s.score:.2f} (null {s.null:.2f})" for s in found.scores
    )
    line = (
        f"Clusters of the top {found.pairs} (query, key) pairs (best k-means silhouette in "
        f"the top {found.components} principal components, against the 95th percentile of "
        f"a one-cloud null): {scores}."
    )
    if found.clustered is None:
        return line + " No set splits above its null.\n"
    # Most heads split, so the note asks for a check and shows each cluster's pairs, and
    # doesn't call the split a second behaviour.
    lines = [
        line + f" {found.clustered.upper()} splits into {len(found.clusters)} clusters. Most "
        "heads split this way, so this is a hint to check, not a finding: if the clusters "
        "differ in kind, the claim should cover each one or name the one it covers. The "
        "pairs nearest each cluster's centre (query <- key in context):"
    ]
    for i, cluster in enumerate(found.clusters, 1):
        pairs = "; ".join(f"{p.query!r} <- {p.key!r} in {p.context!r}" for p in cluster.examples)
        lines.append(f"  cluster {i} ({cluster.size} pairs): {pairs}")
    return "\n".join(lines) + "\n"


def format_ov_lens(profile: HeadProfile) -> str:
    """The proposer's note on the head's OV circuit, read through the vocabulary (#5062).

    Args:
        profile: The head's profile.

    Returns:
        One line, or "" when the profile has no OV lens.

    Examples:
        >>> prof = HeadProfile(
        ...     mean_output=[0.0], mean_tokens=10, previous_token_score=0.0,
        ...     duplicate_token_score=0.0, induction_score=0.0,
        ...     pattern_sequences=4, pattern_length=8, pattern_seed=0,
        ... )
        >>> format_ov_lens(prof)
        ''
    """
    lens = profile.ov_lens
    if lens is None:
        return ""
    maps = "; ".join(f"{m.token!r} -> {', '.join(map(repr, m.top))}" for m in lens.mappings)
    return (
        f"OV circuit through the vocabulary (weights only): copying score "
        f"{lens.copying_score:+.2f} (+1 copies the attended token, -1 suppresses it). Of "
        f"{lens.tokens} random tokens, {lens.copy_share:.0%} have their own logit in the top "
        f"{lens.k} of their OV write and {lens.suppression_share:.0%} in the bottom {lens.k}; "
        f"median own rank {lens.median_rank}."
        + (f" The top examples' attended tokens map to: {maps}." if maps else "")
        + "\n"
    )


def format_dictionary_profile(profile: DictionaryProfile) -> str:
    """The proposer's note on what a dictionary latent's strength is, and its fit.

    Args:
        profile: Dictionary profile describing the latent's kind, density and fit metrics.

    Returns:
        One-line description of the dictionary latent's strength, output site and density.

    Examples:
        >>> prof = DictionaryProfile(
        ...     kind="sae", repo="r", path="p", input_site="mlp_out",
        ...     activation="relu", n_features=128, density=0.05, tokens=100,
        ... )
        >>> "sparse sae (128 latents)" in format_dictionary_profile(prof)
        True
    """
    if profile.kind == "basis":  # says nothing of which basis, so a null arm stays blind
        return (
            f"This is one direction in this layer's MLP hidden space (one of a basis of "
            f"{profile.n_features}), read where native neurons are: the input to the down "
            f"projection. Strength is the positive part of the hidden activations' "
            f"projection onto it; it writes that strength x the direction, through the "
            f"down projection, to the MLP output. It is non-zero on {profile.density:.2%} of "
            f"scanned tokens.\n"
        )
    residual = profile.output_site == "resid_post"
    output = "the residual stream after this layer" if residual else "the MLP output"
    fit = ""
    if profile.explained_variance is not None:
        fit = (
            f" On the scan the whole dictionary reconstructs "
            f"{profile.explained_variance:.0%} of {output}'s variance with "
            f"{profile.mean_l0:.0f} active latents per token."
        )
    if profile.kind == "spd":
        return (
            f"This is one latent ({profile.n_features} in this layer) of a parameter "
            f"decomposition of this layer's MLP down projection into rank-1 pieces, not a "
            f"native neuron. It reads where native neurons are: the input to the down "
            f"projection. Strength is the positive part of the hidden activations' "
            f"projection onto the piece's input direction, scaled by the piece's causal "
            f"importance on that token (0 to 1: how much ablating the piece would change "
            f"the model's output). It writes strength x the piece's output direction to the "
            f"MLP output. It is non-zero on {profile.density:.2%} of scanned tokens.{fit}\n"
        )
    trained = output if residual else "this layer's MLP"
    return (
        f"This is one latent of a sparse {profile.kind} ({profile.n_features} latents) "
        f"trained on {trained}, not a native neuron. Strength is the latent's "
        f"activation (non-negative); it writes activation x its decoder vector to "
        f"{output}. It is non-zero on {profile.density:.2%} of scanned tokens.{fit}\n"
    )


def format_superposition_profile(profile: SuperpositionProfile) -> str:
    """The superposition's members, largest weight first, and how it was found.

    Args:
        profile: Superposition profile holding member neurons, weights and discovery metadata.

    Returns:
        Description of the direction's members ranked by relative weight and its source.

    Examples:
        >>> from openinterpretability.core.profiles import SuperpositionMember
        >>> prof = SuperpositionProfile(
        ...     members=[
        ...         SuperpositionMember(neuron_idx=2, weight=2.0),
        ...         SuperpositionMember(neuron_idx=5, weight=-1.0),
        ...     ],
        ...     method="pca", source="scan",
        ... )
        >>> "N2 (+1.00), N5 (-0.50)" in format_superposition_profile(prof)
        True
        >>> at_input = prof.model_copy(update={"site": "mlp_in_normalized"})
        >>> "D2 (+1.00), D5 (-0.50)" in format_superposition_profile(at_input)
        True
    """
    prefix, over, summed = (
        ("D", "the coordinates of the MLP's normalised input", "those coordinates")
        if profile.reads_input
        else ("N", "the layer's neurons", "their activations")
    )
    members = sorted(profile.members, key=lambda m: -abs(m.weight))
    top = abs(members[0].weight)
    shown = ", ".join(
        f"{prefix}{m.neuron_idx} ({m.weight / top:+.2f})" for m in members[:SHOWN_MEMBERS]
    )
    more = len(members) - SHOWN_MEMBERS
    rest = f", and {more} more" if more > 0 else ""
    return (
        f"This unit is a superposition: one direction over {len(members)} of {over}, "
        f"active where the weighted sum of {summed} is positive. Members, "
        f"by relative weight: {shown}{rest}. It was found by {profile.method} "
        f"({profile.source}). Explain what the direction as a whole responds to, not one "
        f"{'coordinate' if profile.reads_input else 'neuron'}."
    )
