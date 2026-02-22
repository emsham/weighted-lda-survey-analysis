"""Tests for the evaluation module."""

import numpy as np
import pytest

from weighted_lda.evaluation import has_converged, compute_topic_coherence


class TestHasConverged:
    def test_converged_stable_values(self):
        values = [100.0 + 1e-8 * i for i in range(20)]
        assert has_converged(values, epsilon=1e-5, consecutive_iters=10)

    def test_not_converged_increasing(self):
        values = list(range(1, 21))
        assert not has_converged(values, epsilon=1e-5, consecutive_iters=10)

    def test_not_converged_too_few_values(self):
        values = [1.0, 1.0, 1.0]
        assert not has_converged(values, epsilon=1e-5, consecutive_iters=10)

    def test_converged_exact_duplicates(self):
        values = [50.0] * 15
        assert has_converged(values, epsilon=1e-5, consecutive_iters=10)

    def test_not_converged_oscillating(self):
        values = [(-1) ** i * 100.0 for i in range(20)]
        assert not has_converged(values, epsilon=1e-5, consecutive_iters=10)

    def test_handles_zero_value(self):
        values = [0.0] * 15
        # Division by zero case
        assert not has_converged(values, epsilon=1e-5, consecutive_iters=10)

    def test_custom_epsilon(self):
        values = [100.0 + 0.001 * i for i in range(20)]
        # Large epsilon should converge
        assert has_converged(values, epsilon=0.1, consecutive_iters=5)


class TestTopicCoherence:
    def test_identical_topics_low_coherence(self):
        """Topics with identical word distributions should have low distinctness."""
        beta = np.array([
            [0.5, 0.3, 0.1, 0.05, 0.05],
            [0.5, 0.3, 0.1, 0.05, 0.05],
        ])
        score = compute_topic_coherence(beta, top_n=3)
        assert score < 0.5

    def test_distinct_topics_high_coherence(self):
        """Topics with non-overlapping top words should have high distinctness."""
        beta = np.array([
            [0.9, 0.05, 0.03, 0.01, 0.01],
            [0.01, 0.01, 0.03, 0.05, 0.9],
        ])
        score = compute_topic_coherence(beta, top_n=2)
        assert score > 0.5

    def test_single_topic(self):
        beta = np.array([[0.5, 0.3, 0.2]])
        score = compute_topic_coherence(beta, top_n=2)
        assert score == 1.0

    def test_score_bounded(self):
        np.random.seed(42)
        beta = np.random.dirichlet([1.0] * 10, size=5)
        score = compute_topic_coherence(beta, top_n=5)
        assert 0.0 <= score <= 1.0
