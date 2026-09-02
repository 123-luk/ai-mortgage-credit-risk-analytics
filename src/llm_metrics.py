"""Pre-registered Phase 8 attribution-fidelity, stability, and paired metrics."""

from __future__ import annotations

from itertools import combinations
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import kendalltau, spearmanr


def grounding_at_k(llm_features: Sequence[str], formal_features: Sequence[str], k: int) -> float:
    """Top-K overlap divided by min(K, available formal factors)."""
    if k < 1:
        raise ValueError("K must be positive.")
    formal = list(formal_features[:k])
    denominator = min(k, len(formal_features))
    if denominator == 0:
        return float("nan")
    return len(set(llm_features[:k]) & set(formal)) / denominator


def union_rank_vectors(left: Sequence[str], right: Sequence[str], k: int = 3) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Union top-K ranks, assigning missing features rank K+1."""
    if k < 1:
        raise ValueError("K must be positive.")
    left_top, right_top = list(left[:k]), list(right[:k])
    union = tuple(dict.fromkeys(left_top + right_top))
    left_rank = {feature: rank for rank, feature in enumerate(left_top, start=1)}
    right_rank = {feature: rank for rank, feature in enumerate(right_top, start=1)}
    missing = k + 1
    return (
        np.asarray([left_rank.get(feature, missing) for feature in union], dtype=float),
        np.asarray([right_rank.get(feature, missing) for feature in union], dtype=float),
        union,
    )


def rank_agreement(left: Sequence[str], right: Sequence[str], k: int = 3) -> tuple[float, float]:
    left_rank, right_rank, union = union_rank_vectors(left, right, k)
    if len(union) < 2:
        return (1.0, 1.0) if list(left[:k]) == list(right[:k]) else (float("nan"), float("nan"))
    rho = float(spearmanr(left_rank, right_rank).statistic)
    tau = float(kendalltau(left_rank, right_rank, variant="b").statistic)
    return rho, tau


def direction_agreement(
    llm_directions: Mapping[str, str], formal_contributions: Mapping[str, float],
    zero_tolerance: float,
) -> tuple[float, int, int, tuple[str, ...]]:
    """Agreement for mentioned valid features, excluding neutral contributions."""
    agreed, denominator, neutral = 0, 0, []
    for feature, direction in llm_directions.items():
        if feature not in formal_contributions:
            continue
        contribution = float(formal_contributions[feature])
        if abs(contribution) <= zero_tolerance:
            neutral.append(feature)
            continue
        expected = "risk_increasing" if contribution > 0 else "protective"
        denominator += 1
        agreed += int(direction == expected)
    rate = agreed / denominator if denominator else float("nan")
    return rate, agreed, denominator, tuple(neutral)


def input_feature_grounding(features: Iterable[str], model_inputs: Iterable[str]) -> tuple[float, int]:
    features, allowed = list(features), set(model_inputs)
    unsupported = sum(feature not in allowed for feature in features)
    return (1 - unsupported / len(features) if features else 1.0), unsupported


def jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left_set, right_set = set(left), set(right)
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 1.0


def mean_pairwise_jaccard(runs: Sequence[Sequence[str]]) -> float:
    pairs = list(combinations(runs, 2))
    return float(np.mean([jaccard(left, right) for left, right in pairs])) if pairs else float("nan")


def mean_pairwise_rank_agreement(runs: Sequence[Sequence[str]], k: int = 3) -> tuple[float, float]:
    pairs = list(combinations(runs, 2))
    if not pairs:
        return float("nan"), float("nan")
    values = [rank_agreement(left, right, k) for left, right in pairs]
    return float(np.nanmean([value[0] for value in values])), float(np.nanmean([value[1] for value in values]))


def direction_consistency(run_directions: Sequence[Mapping[str, str]]) -> float:
    """Share of feature/run comparisons agreeing with each feature's modal direction."""
    features = sorted(set().union(*(set(run) for run in run_directions))) if run_directions else []
    agreed, denominator = 0, 0
    for feature in features:
        observed = [run[feature] for run in run_directions if feature in run]
        if len(observed) < 2:
            continue
        modal = max(sorted(set(observed)), key=observed.count)
        agreed += sum(value == modal for value in observed)
        denominator += len(observed)
    return agreed / denominator if denominator else float("nan")


def paired_bootstrap(
    free: Sequence[float], grounded: Sequence[float], *, resamples: int = 10000,
    seed: int = 42, confidence: float = 0.95,
) -> dict:
    """Case-paired bootstrap CI for Grounded minus Free mean difference."""
    free_array, grounded_array = np.asarray(free, dtype=float), np.asarray(grounded, dtype=float)
    if free_array.shape != grounded_array.shape or free_array.ndim != 1:
        raise ValueError("Paired arrays must be one-dimensional and shape-identical.")
    valid = np.isfinite(free_array) & np.isfinite(grounded_array)
    differences = grounded_array[valid] - free_array[valid]
    if len(differences) == 0:
        return {"paired_n": 0, "mean_difference": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(int(resamples), len(differences)))
    estimates = differences[indices].mean(axis=1)
    alpha = 1 - confidence
    return {
        "paired_n": int(len(differences)),
        "mean_difference": float(differences.mean()),
        "ci_lower": float(np.quantile(estimates, alpha / 2)),
        "ci_upper": float(np.quantile(estimates, 1 - alpha / 2)),
        "confidence": confidence, "resamples": int(resamples), "seed": int(seed),
    }
