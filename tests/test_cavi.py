"""Tests for the CAVI model module."""

import numpy as np
import pandas as pd
import pytest

from weighted_lda.cavi import WeightedLDACAVI


@pytest.fixture
def synthetic_data():
    """Create small synthetic binary survey data (20 docs x 10 features)."""
    np.random.seed(42)
    n_docs, n_features = 20, 10
    data = np.random.binomial(1, 0.3, size=(n_docs, n_features))
    columns = [f"feature_{i}" for i in range(n_features)]
    return pd.DataFrame(data, columns=columns)


@pytest.fixture
def fitted_model(synthetic_data):
    """Return a fitted CAVI model on synthetic data."""
    model = WeightedLDACAVI(
        synthetic_data, K=2, alpha=1.0, eta=1.0,
        omega1=1.0, omega2=1.0, random_state=42,
        iter_for_theta=10,
    )
    model.fit(max_iter=50, verbose=False)
    return model


class TestCAVIInit:
    def test_basic_initialization(self, synthetic_data):
        model = WeightedLDACAVI(synthetic_data, K=3)
        assert model.K == 3
        assert model.N + len(model.X_test) == len(synthetic_data)
        assert model.V == 10

    def test_train_test_split(self, synthetic_data):
        model = WeightedLDACAVI(synthetic_data, K=2, test_size=0.3)
        expected_test = int(len(synthetic_data) * 0.3)
        assert abs(len(model.X_test) - expected_test) <= 1

    def test_omega_defaults(self, synthetic_data):
        model = WeightedLDACAVI(synthetic_data, K=2)
        assert model.omega1 == 1.0
        assert model.omega2 == 1.0


class TestCAVIParamInit:
    def test_param_shapes(self, synthetic_data):
        model = WeightedLDACAVI(synthetic_data, K=3, random_state=42)
        model._init_params()
        assert model.lambda_kv.shape == (3, 10)
        assert model.gamma_ik.shape == (model.N, 3)
        assert model.phi_ijk.shape == (model.N, 10, 3)

    def test_phi_sums_to_one(self, synthetic_data):
        model = WeightedLDACAVI(synthetic_data, K=3, random_state=42)
        model._init_params()
        phi_sums = model.phi_ijk.sum(axis=2)
        np.testing.assert_allclose(phi_sums, 1.0, atol=1e-10)

    def test_gamma_initialized_to_ones(self, synthetic_data):
        model = WeightedLDACAVI(synthetic_data, K=2, random_state=42)
        model._init_params()
        np.testing.assert_array_equal(model.gamma_ik, np.ones((model.N, 2)))


class TestCAVIUpdates:
    def test_update_phi_normalized(self, synthetic_data):
        model = WeightedLDACAVI(synthetic_data, K=2, random_state=42)
        model._init_params()
        model._update_phi()
        phi_sums = model.phi_ijk.sum(axis=2)
        np.testing.assert_allclose(phi_sums, 1.0, atol=1e-6)

    def test_update_gamma_positive(self, synthetic_data):
        model = WeightedLDACAVI(synthetic_data, K=2, random_state=42)
        model._init_params()
        model._update_phi()
        model._update_gamma()
        assert np.all(model.gamma_ik > 0)

    def test_update_lambda_positive(self, synthetic_data):
        model = WeightedLDACAVI(synthetic_data, K=2, random_state=42)
        model._init_params()
        model._update_phi()
        model._update_lambda()
        assert np.all(model.lambda_kv > 0)


class TestCAVIMath:
    def test_expected_log_dirichlet_shape(self, synthetic_data):
        model = WeightedLDACAVI(synthetic_data, K=2, random_state=42)
        model._init_params()
        result = model._expected_log_dirichlet(model.gamma_ik)
        assert result.shape == model.gamma_ik.shape

    def test_dirichlet_entropy_scalar(self, synthetic_data):
        model = WeightedLDACAVI(synthetic_data, K=2, random_state=42)
        alpha = np.array([1.0, 1.0, 1.0])
        entropy = model._dirichlet_entropy(alpha)
        assert isinstance(entropy, float)

    def test_dirichlet_entropy_uniform(self, synthetic_data):
        """Uniform Dirichlet (alpha=1) should have known entropy."""
        model = WeightedLDACAVI(synthetic_data, K=2, random_state=42)
        alpha = np.array([1.0, 1.0])
        entropy = model._dirichlet_entropy(alpha)
        # For Dir(1,1), entropy = log(B(1,1)) = log(1) = 0
        assert abs(entropy) < 1e-10

    def test_elbo_is_finite(self, synthetic_data):
        model = WeightedLDACAVI(synthetic_data, K=2, random_state=42)
        model._init_params()
        elbo = model.get_elbo()
        assert np.isfinite(elbo)


class TestCAVIFit:
    def test_fit_returns_self(self, synthetic_data):
        model = WeightedLDACAVI(
            synthetic_data, K=2, random_state=42, iter_for_theta=10
        )
        result = model.fit(max_iter=5, verbose=False)
        assert result is model

    def test_fit_populates_elbo(self, synthetic_data):
        model = WeightedLDACAVI(
            synthetic_data, K=2, random_state=42, iter_for_theta=10
        )
        model.fit(max_iter=10, verbose=False)
        assert len(model.elbo_values) > 1

    def test_beta_hat_normalized(self, fitted_model):
        beta = fitted_model.beta_hat()
        row_sums = beta.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-10)

    def test_beta_hat_shape(self, fitted_model):
        beta = fitted_model.beta_hat()
        assert beta.shape == (fitted_model.K, fitted_model.V)

    def test_beta_hat_nonnegative(self, fitted_model):
        beta = fitted_model.beta_hat()
        assert np.all(beta >= 0)


class TestCAVIConvergence:
    def test_has_converged_true(self):
        values = [100.0] + [100.0 + 1e-7 * i for i in range(15)]
        assert WeightedLDACAVI.has_converged(values, epsilon=1e-5, consecutive_iters=10)

    def test_has_converged_false_not_enough(self):
        values = [100.0, 100.001]
        assert not WeightedLDACAVI.has_converged(values, consecutive_iters=10)

    def test_has_converged_false_large_change(self):
        values = list(range(20))
        assert not WeightedLDACAVI.has_converged(values, epsilon=1e-5)


class TestCAVIOmega:
    def test_different_omegas_different_results(self, synthetic_data):
        """Different omega values should produce different topic distributions."""
        model1 = WeightedLDACAVI(
            synthetic_data, K=2, omega1=1.0, omega2=1.0, random_state=42,
            iter_for_theta=10,
        )
        model1.fit(max_iter=30, verbose=False)

        model2 = WeightedLDACAVI(
            synthetic_data, K=2, omega1=0.2, omega2=1.0, random_state=42,
            iter_for_theta=10,
        )
        model2.fit(max_iter=30, verbose=False)

        beta1 = model1.beta_hat()
        beta2 = model2.beta_hat()
        # They should differ (not be identical)
        assert not np.allclose(beta1, beta2, atol=1e-3)


class TestCAVILogLikelihood:
    def test_log_likelihood_negative(self, fitted_model):
        beta = fitted_model.beta_hat()
        theta = fitted_model.theta_i_hat()
        ll = fitted_model.calculate_log_likelihood(
            theta, beta, fitted_model.test_new_df
        )
        assert ll <= 0

    def test_log_likelihood_finite(self, fitted_model):
        beta = fitted_model.beta_hat()
        theta = fitted_model.theta_i_hat()
        ll = fitted_model.calculate_log_likelihood(
            theta, beta, fitted_model.test_new_df
        )
        assert np.isfinite(ll)


class TestCAVITopWords:
    def test_get_top_words_returns_dict(self, fitted_model):
        topics = fitted_model.get_top_words(n_top_words=3)
        assert isinstance(topics, dict)
        assert len(topics) == fitted_model.K

    def test_get_top_words_correct_count(self, fitted_model):
        topics = fitted_model.get_top_words(n_top_words=5)
        for k, words in topics.items():
            assert len(words) == 5
            for word, prob in words:
                assert isinstance(word, str)
                assert 0 <= prob <= 1
