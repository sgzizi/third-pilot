"""Uncertainty summaries for binomial outcomes on paired trial draws."""

import numpy as np
from scipy.stats import norm


def wilson(successes, trials, confidence=.95):
    z = norm.ppf((1 + confidence) / 2)
    p = successes / trials
    denominator = 1 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / denominator
    half = z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denominator
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def paired_change(old, new, rng, repetitions=10000):
    old = np.asarray(old, dtype=bool)
    new = np.asarray(new, dtype=bool)
    favorable = int(np.sum(~old & new))
    unfavorable = int(np.sum(old & ~new))
    same = len(old) - favorable - unfavorable
    draws = rng.multinomial(
        len(old), np.array([favorable, unfavorable, same]) / len(old), size=repetitions
    )
    return {
        "favorable_pairs": favorable,
        "unfavorable_pairs": unfavorable,
        "difference": (favorable - unfavorable) / len(old),
        "paired_bootstrap_95": np.quantile((draws[:, 0] - draws[:, 1]) / len(old), [.025, .975]).tolist(),
    }
