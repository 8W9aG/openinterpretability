"""Infer directions of change from positive numerical observations of six ideal laws."""

import math
import random
import re

import torch

# Output and two independently varied inputs, followed by the simulator.
SIMULATORS = [
    ("net force magnitude", "mass", "acceleration magnitude", lambda m, a: m * a),
    ("distance travelled", "average speed", "travel time", lambda v, t: v * t),
    ("mass", "density", "volume", lambda d, v: d * v),
    ("voltage", "electric current", "resistance", lambda i, r: i * r),
    ("normal force", "mean pressure", "contact area", lambda p, a: p * a),
    ("wave speed", "frequency", "wavelength", lambda f, w: f * w),
]
FORMS = [
    r"at constant (.+?), if (.+?) (increases|decreases), what happens to (.+?)\?",
    r"holding (.+?) steady, (.+?) (rises|falls)\. how does (.+?) change\?",
]


def estimate(samples):
    """Estimate the coefficients in log output = offset + a log x + b log y.

    Args:
        samples: Positive triples in output, x, y order.
    """
    data = torch.tensor(samples, dtype=torch.float64)
    if not torch.isfinite(data).all() or (data <= 0).any():
        raise ValueError("Expected positive finite observations")
    z, x, y = data.log().T
    design = torch.stack((torch.ones_like(x), x, y), 1)
    if torch.linalg.matrix_rank(design) < 3:
        raise ValueError("Vary both inputs independently")
    _, a, b = torch.linalg.lstsq(design, z).solution.tolist()
    return (1.0, -a, -b)


def learn(seed=16292):
    """Simulate measurements without using question text or answers.

    Args:
        seed: Local sampling seed.
    """
    rng = random.Random(seed)
    fitted = {}
    for out, x, y, fn in SIMULATORS:
        samples = []
        for _ in range(64):
            a, b = math.exp(rng.uniform(-2, 2)), math.exp(rng.uniform(-2, 2))
            samples.append((fn(a, b), a, b))
        fitted[frozenset((out, x, y))] = dict(zip((out, x, y), estimate(samples), strict=True))
    return fitted


def direction(stem, fitted):
    """Solve for the requested direction with one quantity held constant.

    Args:
        stem: One supported English question.
        fitted: Coefficients keyed by the three physical quantities.
    """
    for form in FORMS:
        match = re.fullmatch(form, stem.strip().casefold())
        if not match:
            continue
        fixed, cause, verb, effect = match.groups()
        names = [re.sub(r"^(?:positive|nonzero) ", "", s) for s in (fixed, cause, effect)]
        law = fitted.get(frozenset(names))
        if law is None or abs(law[names[2]]) < 1e-8:
            return None
        # With the third variable constant, the two log changes cancel.
        slope = -law[names[1]] / law[names[2]]
        if abs(slope) < 1e-8:
            return None
        return "increases" if (slope > 0) == (verb in ("increases", "rises")) else "decreases"
    return None


def choose(stem, options, fitted):
    """Return a zero-based index or abstain on unsupported prompts or options.

    Args:
        stem: English question.
        options: Candidate answers.
        fitted: Learned law coefficients.
    """
    labels = [s.strip().lower().removeprefix("it ").removesuffix(".") for s in options]
    if sorted(labels) != ["decreases", "increases"]:
        return None
    result = direction(stem, fitted)
    return labels.index(result) if result else None
