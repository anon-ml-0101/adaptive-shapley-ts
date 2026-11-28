import numpy as np
from scipy.stats import spearmanr


def shrink(values, se):
    values, se = np.asarray(values, float), np.asarray(se, float)
    variance = values.var()
    if variance <= 0:
        return values
    signal = max(variance - np.mean(se ** 2), 0.0)
    return values.mean() + np.sqrt(signal / variance) * (values - values.mean())


def predicted_stability(values, se, assignment, resolution, rng, draws=200, corrected=True):
    """
    values, se: feature-level estimate and SEs; assignment: timestep ->
    feature; resolution: timesteps per comparison segment (1 = timestep
    level). Features' values are split equally over their timesteps.
    """

    values, se = np.asarray(values, float), np.asarray(se, float)
    assignment = np.asarray(assignment)
    if not np.any(se > 0):
        return 1.0
    centre = shrink(values, se) if corrected else values
    sizes = np.bincount(assignment)

    def at_resolution(v):
        per_timestep = v[assignment] / sizes[assignment]
        return per_timestep.reshape(-1, resolution).sum(axis=1)

    out = []
    for _ in range(draws):
        a = at_resolution(centre + rng.normal(0, se))
        b = at_resolution(centre + rng.normal(0, se))
        rho = spearmanr(a, b)[0]
        out.append(0.0 if np.isnan(rho) else rho)
    return float(np.mean(out))
