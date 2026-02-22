"""Tests for the Gibbs sampling model module."""

import numpy as np
import pandas as pd
import pytest

from weighted_lda.gibbs import WeightedLDAGibbs


@pytest.fixture
def synthetic_df():
    """Create small synthetic binary survey data as a DataFrame."""
    np.random.seed(123)
    n_docs, n_features = 15, 8
    data = np.random.binomial(1, 0.4, size=(n_docs, n_features)).astype(float)
    columns = [f"feat_{i}" for i in range(n_features)]
    return pd.DataFrame(data, columns=columns)


@pytest.fixture
def synthetic_df_with_nan():
    """Synthetic data with some NaN values."""
    np.random.seed(123)
    data = np.random.binomial(1, 0.4, size=(10, 6)).astype(float)
    data[0, 2] = np.nan
    data[3, 5] = np.nan
    columns = [f"feat_{i}" for i in range(6)]
    return pd.DataFrame(data, columns=columns)


class TestGibbsInit:
    def test_basic_initialization(self, synthetic_df):
        model = WeightedLDAGibbs(synthetic_df, alpha=1.0, eta=1.0, K=3)
        assert model.K == 3
        assert model.n == 15
        assert model.m == 8
        assert model.alpha == 1.0
        assert model.eta == 1.0

    def test_nan_handling(self, synthetic_df_with_nan):
        model = WeightedLDAGibbs(synthetic_df_with_nan, alpha=1.0, eta=1.0, K=2)
        # NaN should be replaced with -1
        assert model.df[0, 2] == -1
        assert model.df[3, 5] == -1

    def test_omega_defaults(self, synthetic_df):
        model = WeightedLDAGibbs(synthetic_df, alpha=1.0, eta=1.0, K=2)
        assert model.omega1 == 1.0
        assert model.omega2 == 1.0

    def test_custom_omegas(self, synthetic_df):
        model = WeightedLDAGibbs(
            synthetic_df, alpha=1.0, eta=1.0, K=2, omega1=0.5, omega2=2.0
        )
        assert model.omega1 == 0.5
        assert model.omega2 == 2.0


class TestGibbsVarInit:
    def test_init_vars_shapes(self, synthetic_df):
        model = WeightedLDAGibbs(synthetic_df, alpha=1.0, eta=1.0, K=3)
        model._init_vars()
        assert model.thetas.shape == (15, 3)
        assert model.betas.shape == (3, 8)
        assert model.zs.shape == (15, 8)

    def test_thetas_sum_to_one(self, synthetic_df):
        model = WeightedLDAGibbs(synthetic_df, alpha=1.0, eta=1.0, K=3)
        model._init_vars()
        row_sums = model.thetas.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-10)

    def test_betas_sum_to_one(self, synthetic_df):
        model = WeightedLDAGibbs(synthetic_df, alpha=1.0, eta=1.0, K=3)
        model._init_vars()
        row_sums = model.betas.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-10)

    def test_zs_valid_range(self, synthetic_df):
        model = WeightedLDAGibbs(synthetic_df, alpha=1.0, eta=1.0, K=3)
        model._init_vars()
        assert np.all(model.zs >= 0)
        assert np.all(model.zs < 3)

    def test_dirichlet_sampling(self, synthetic_df):
        model = WeightedLDAGibbs(synthetic_df, alpha=1.0, eta=1.0, K=2)
        samples = model._init_dirichlet(1.0, 5, 3)
        assert samples.shape == (3, 5)
        np.testing.assert_allclose(samples.sum(axis=1), 1.0, atol=1e-10)


class TestGibbsConditional:
    def test_log_conditional_shape(self, synthetic_df):
        model = WeightedLDAGibbs(synthetic_df, alpha=1.0, eta=1.0, K=3)
        model._init_vars()
        log_prob = model._log_conditional_z(0, 0)
        assert log_prob.shape == (3,)

    def test_log_conditional_unknown_returns_neginf(self, synthetic_df_with_nan):
        model = WeightedLDAGibbs(synthetic_df_with_nan, alpha=1.0, eta=1.0, K=2)
        model._init_vars()
        # Position (0, 2) was NaN -> -1
        log_prob = model._log_conditional_z(0, 2)
        assert np.all(log_prob == -np.inf)

    def test_sample_z_valid_range(self, synthetic_df):
        model = WeightedLDAGibbs(synthetic_df, alpha=1.0, eta=1.0, K=4)
        model._init_vars()
        for _ in range(10):
            z = model._sample_z(0, 0)
            assert 0 <= z < 4


class TestGibbsPosterior:
    def test_posterior_theta_shape(self, synthetic_df):
        model = WeightedLDAGibbs(synthetic_df, alpha=1.0, eta=1.0, K=3)
        model._init_vars()
        post_theta = model._posterior_theta()
        assert post_theta.shape == (15, 3)
        np.testing.assert_allclose(post_theta.sum(axis=1), 1.0, atol=1e-10)

    def test_posterior_beta_shape(self, synthetic_df):
        model = WeightedLDAGibbs(synthetic_df, alpha=1.0, eta=1.0, K=3)
        model._init_vars()
        post_beta = model._posterior_beta()
        assert post_beta.shape == (3, 8)
        np.testing.assert_allclose(post_beta.sum(axis=1), 1.0, atol=1e-10)


class TestGibbsLogLikelihood:
    def test_log_likelihood_finite(self, synthetic_df):
        model = WeightedLDAGibbs(synthetic_df, alpha=1.0, eta=1.0, K=2)
        model._init_vars()
        ll = model.log_likelihood()
        assert np.isfinite(ll)

    def test_log_likelihood_negative(self, synthetic_df):
        model = WeightedLDAGibbs(synthetic_df, alpha=1.0, eta=1.0, K=2)
        model._init_vars()
        ll = model.log_likelihood()
        assert ll <= 0


class TestGibbsFit:
    def test_fit_returns_tuple(self, synthetic_df):
        model = WeightedLDAGibbs(synthetic_df, alpha=1.0, eta=1.0, K=2)
        result = model.fit(max_iter=3, verbose=False)
        betas, thetas, zs, lls = result
        assert betas.shape == (2, 8)
        assert thetas.shape == (15, 2)
        assert zs.shape == (15, 8)
        assert len(lls) > 0

    def test_fit_short_run(self, synthetic_df):
        """Verify a short training run completes without error."""
        model = WeightedLDAGibbs(synthetic_df, alpha=1.0, eta=1.0, K=2)
        betas, thetas, zs, lls = model.fit(max_iter=2, verbose=False)
        assert len(lls) >= 1
        assert np.all(np.isfinite(thetas))
        assert np.all(np.isfinite(betas))

    def test_fit_with_nan_data(self, synthetic_df_with_nan):
        """Model should handle NaN data gracefully."""
        model = WeightedLDAGibbs(
            synthetic_df_with_nan, alpha=1.0, eta=1.0, K=2
        )
        betas, thetas, zs, lls = model.fit(max_iter=2, verbose=False)
        assert np.all(np.isfinite(betas))
        assert np.all(np.isfinite(thetas))
