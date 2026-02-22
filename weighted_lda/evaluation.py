"""Model evaluation utilities for Weighted LDA.

Functions for convergence checking, model selection, and
performance assessment of topic models.
"""

import numpy as np


def has_converged(values, epsilon=1e-5, consecutive_iters=10):
    """Check whether a sequence of objective values has converged.

    Convergence is declared when the relative change between consecutive
    values stays below epsilon for a specified number of iterations.

    Args:
        values: List of objective values (e.g., ELBO or log likelihood).
        epsilon: Relative change threshold.
        consecutive_iters: Number of consecutive stable iterations required.

    Returns:
        True if converged, False otherwise.
    """
    if len(values) < consecutive_iters + 1:
        return False
    for i in range(1, consecutive_iters + 1):
        if values[-i - 1] == 0:
            return False
        if abs((values[-i] - values[-i - 1]) / values[-i - 1]) >= epsilon:
            return False
    return True


def compute_topic_coherence(beta, top_n=10):
    """Compute a simple topic coherence score based on top-word overlap.

    Higher values indicate more distinct (less overlapping) topics.

    Args:
        beta: Topic-word distribution matrix of shape (K, V).
        top_n: Number of top words per topic to consider.

    Returns:
        Average pairwise distinctness score across all topic pairs.
    """
    K = beta.shape[0]
    if K < 2:
        return 1.0

    top_words = [set(beta[k].argsort()[-top_n:]) for k in range(K)]

    distinctness_scores = []
    for i in range(K):
        for j in range(i + 1, K):
            overlap = len(top_words[i] & top_words[j])
            distinctness = 1.0 - overlap / top_n
            distinctness_scores.append(distinctness)

    return np.mean(distinctness_scores) if distinctness_scores else 1.0
