"""Weighted LDA using Coordinate Ascent Variational Inference (CAVI).

This module implements a weighted variant of Latent Dirichlet Allocation where
the influence of document-topic and topic-word distributions can be separately
controlled through omega parameters.
"""

import numpy as np
import pandas as pd
from scipy.special import psi, gammaln, digamma
from sklearn.model_selection import train_test_split


class WeightedLDACAVI:
    """Weighted Latent Dirichlet Allocation with CAVI inference.

    This model extends standard LDA by introducing weight parameters (omega1, omega2)
    that control the relative influence of the document-topic and topic-word
    distributions in the variational updates. Inference is performed using
    Coordinate Ascent Variational Inference (CAVI), which iteratively optimizes
    the Evidence Lower Bound (ELBO).

    Args:
        X: DataFrame representing the document-term matrix.
        K: Number of topics to discover.
        alpha: Dirichlet prior hyperparameter for document-topic distributions.
        eta: Dirichlet prior hyperparameter for topic-word distributions.
        omega1: Weight for the document-topic distribution influence.
        omega2: Weight for the topic-word distribution influence.
        test_size: Fraction of data to hold out for evaluation.
        random_state: Random seed for reproducibility.
        iter_for_theta: Number of iterations for estimating topic proportions
            of new documents.
    """

    def __init__(self, X, K=2, alpha=1.0, eta=1.0, omega1=1.0, omega2=1.0,
                 test_size=0.2, random_state=42, iter_for_theta=100):
        self.X = X
        self.K = K
        self.alpha = alpha
        self.eta = eta
        self.omega1 = omega1
        self.omega2 = omega2
        self.random_state = random_state
        self.iter_for_theta = iter_for_theta

        self.X_train, self.X_test = train_test_split(
            X, test_size=test_size, random_state=random_state
        )
        self.N, self.V = self.X_train.shape
        self.test_obs_df, self.test_new_df = self._generate_obs_new_df(self.X_test)

        self.lambda_kv = None
        self.gamma_ik = None
        self.phi_ijk = None
        self.elbo_values = []
        self.held_out = None

    def _generate_obs_new_df(self, df):
        """Split test columns into observed and new halves for evaluation.

        Args:
            df: Test DataFrame to split.

        Returns:
            Tuple of (observed_df, new_df) with disjoint column sets.
        """
        shuffled_columns = df.columns.to_list()
        shuffled_columns = (
            pd.Series(shuffled_columns)
            .sample(frac=1, random_state=self.random_state)
            .tolist()
        )
        midpoint = len(shuffled_columns) // 2
        test_obs_df = df[shuffled_columns[midpoint:]]
        test_new_df = df[shuffled_columns[:midpoint]]
        return test_obs_df, test_new_df

    def _init_params(self):
        """Initialize variational parameters."""
        np.random.seed(self.random_state)
        self.lambda_kv = np.random.uniform(0.001, 0.01, size=(self.K, self.V))
        self.gamma_ik = np.ones((self.N, self.K))
        self.phi_ijk = np.full((self.N, self.V, self.K), 1.0 / self.K)

    def _expected_log_dirichlet(self, param_matrix):
        """Compute E[log(Dir)] for a parameter matrix.

        Args:
            param_matrix: Parameter matrix of the Dirichlet distribution.

        Returns:
            Matrix of expected log values.
        """
        return psi(param_matrix) - psi(np.sum(param_matrix, axis=1, keepdims=True))

    def _dirichlet_entropy(self, alpha):
        """Compute the entropy of a Dirichlet distribution.

        Args:
            alpha: Parameter vector of the Dirichlet distribution.

        Returns:
            Entropy value (scalar).
        """
        return (
            gammaln(np.sum(alpha))
            - np.sum(gammaln(alpha))
            + np.sum((alpha - 1.0) * (psi(alpha) - psi(np.sum(alpha))))
        )

    def _expected_log_joint(self):
        """Compute the expected log joint probability under variational distributions.

        Returns:
            Scalar value of the expected log joint.
        """
        expected_log_theta = self._expected_log_dirichlet(self.gamma_ik)
        expected_log_beta = self._expected_log_dirichlet(self.lambda_kv)
        return np.sum(
            self.phi_ijk
            * (
                self.omega1 * expected_log_theta[:, np.newaxis, :]
                + self.omega2 * expected_log_beta.T[np.newaxis, :, :]
            )
        )

    def _negative_entropy(self):
        """Compute the negative entropy of the variational distributions.

        Returns:
            Sum of negative entropies for beta, theta, and z distributions.
        """
        neg_entropy_beta = -np.sum(
            [self._dirichlet_entropy(a) for a in self.lambda_kv]
        )
        neg_entropy_theta = -np.sum(
            [self._dirichlet_entropy(a) for a in self.gamma_ik]
        )
        neg_entropy_z = -np.sum(self.phi_ijk * np.log(self.phi_ijk + 1e-10))
        return neg_entropy_beta + neg_entropy_theta + neg_entropy_z

    def get_elbo(self):
        """Calculate the Evidence Lower Bound (ELBO).

        Returns:
            ELBO value (scalar).
        """
        return self._expected_log_joint() + self._negative_entropy()

    def _update_phi(self):
        """Update phi (word-topic assignment probabilities)."""
        log_theta = self._expected_log_dirichlet(self.gamma_ik)
        log_beta = self._expected_log_dirichlet(self.lambda_kv)

        self.phi_ijk = np.exp(
            self.omega1 * log_theta[:, np.newaxis, :]
            + self.omega2 * log_beta.T[np.newaxis, :, :]
        )
        phi_sum = np.sum(self.phi_ijk, axis=2, keepdims=True)
        phi_sum = np.where(phi_sum == 0, 1e-10, phi_sum)
        self.phi_ijk /= phi_sum

    def _update_gamma(self):
        """Update gamma (document-topic distribution parameters)."""
        self.gamma_ik = self.alpha + np.sum(self.phi_ijk, axis=1)

    def _update_lambda(self):
        """Update lambda (topic-word distribution parameters)."""
        X_train = (
            self.X_train.values
            if isinstance(self.X_train, pd.DataFrame)
            else self.X_train
        )
        expected_n_kv = np.einsum('ij,ijk->kj', X_train, self.phi_ijk)
        self.lambda_kv = self.eta + expected_n_kv

    def _cavi_step(self):
        """Perform a single CAVI iteration."""
        self._update_phi()
        self._update_gamma()
        self._update_lambda()

    @staticmethod
    def has_converged(elbo_values, epsilon=1e-5, consecutive_iters=10):
        """Check if the ELBO has converged.

        Args:
            elbo_values: List of ELBO values from training.
            epsilon: Relative change threshold for convergence.
            consecutive_iters: Number of consecutive iterations to check.

        Returns:
            True if ELBO has converged, False otherwise.
        """
        if len(elbo_values) < consecutive_iters + 1:
            return False
        for i in range(1, consecutive_iters + 1):
            if elbo_values[-i - 1] == 0:
                return False
            if (
                abs((elbo_values[-i] - elbo_values[-i - 1]) / elbo_values[-i - 1])
                >= epsilon
            ):
                return False
        return True

    def fit(self, max_iter=1000, verbose=True):
        """Fit the Weighted LDA model using CAVI.

        Args:
            max_iter: Maximum number of CAVI iterations.
            verbose: Whether to print progress.

        Returns:
            Self (fitted model).
        """
        self._init_params()
        self.elbo_values = [self.get_elbo()]

        for iter_ in range(1, max_iter + 1):
            self._cavi_step()
            elbo_current = self.get_elbo()
            self.elbo_values.append(elbo_current)

            if verbose and iter_ % 10 == 0:
                print(f'Iteration {iter_}: ELBO {elbo_current:.3f}')

            if self.has_converged(self.elbo_values):
                if verbose:
                    print(
                        f'Converged at iteration {iter_} '
                        f'(ELBO={elbo_current:.3f}, K={self.K})'
                    )
                beta_hat = self.beta_hat()
                theta_hat = self.theta_i_hat()
                self.held_out = self.calculate_log_likelihood(
                    theta_hat, beta_hat, self.test_new_df
                )
                break
        else:
            if verbose:
                print(f'Reached max iterations (ELBO={self.elbo_values[-1]:.3f})')

        return self

    def beta_hat(self):
        """Compute the expected word-topic distribution.

        Returns:
            Array of shape (K, V) with normalized topic-word probabilities.
        """
        return self.lambda_kv / self.lambda_kv.sum(axis=1, keepdims=True)

    def theta_i_hat(self):
        """Estimate topic proportions for each test document.

        Returns:
            Array of shape (n_test, K) with topic proportions.
        """
        theta_hat = []
        for _, new_doc in self.test_obs_df.iterrows():
            proportions = self._compute_topic_proportions(new_doc)
            theta_hat.append(proportions)
        return np.array(theta_hat)

    def _compute_topic_proportions(self, new_doc):
        """Compute topic proportions for a single new document.

        Args:
            new_doc: pandas Series representing word counts in the document.

        Returns:
            Array of topic proportions of length K.
        """
        gamma_new = np.ones(self.K) * self.alpha
        observed_words = new_doc.index.intersection(self.X_train.columns)
        observed_word_indices = [
            self.X_train.columns.get_loc(word) for word in observed_words
        ]
        observed_counts = new_doc[observed_words].values.astype(float)
        phi_new = np.ones((len(observed_word_indices), self.K)) / self.K

        for _ in range(self.iter_for_theta):
            for j, word_idx in enumerate(observed_word_indices):
                phi_new[j, :] = np.exp(
                    digamma(gamma_new)
                    + digamma(self.lambda_kv[:, word_idx])
                    - digamma(np.sum(self.lambda_kv, axis=1))
                )
            row_sums = np.sum(phi_new, axis=1, keepdims=True)
            row_sums = np.where(row_sums == 0, 1e-10, row_sums)
            phi_new /= row_sums
            gamma_new = self.alpha + np.dot(observed_counts, phi_new)

        topic_proportions = gamma_new / np.sum(gamma_new)
        return topic_proportions

    def calculate_log_likelihood(self, theta_hat, beta_hat, X_out):
        """Calculate log likelihood of held-out data.

        Args:
            theta_hat: Estimated topic distributions, shape (n_docs, K).
            beta_hat: Estimated word-topic distribution, shape (K, V).
            X_out: Held-out data DataFrame.

        Returns:
            Log likelihood (scalar).
        """
        log_likelihood = 0.0
        for i, (_, doc) in enumerate(X_out.iterrows()):
            if i >= len(theta_hat):
                break
            theta_i = theta_hat[i]
            for word, count in doc.items():
                if word in self.X_train.columns:
                    word_idx = self.X_train.columns.get_loc(word)
                    term_prob = np.dot(theta_i, beta_hat[:, word_idx])
                    if term_prob > 0:
                        log_likelihood += count * np.log(term_prob)
                    else:
                        log_likelihood += count * np.log(1e-10)
        return log_likelihood

    def find_optimal_k(self, k_values, max_iter=1000, verbose=True):
        """Find the optimal number of topics by comparing held-out likelihoods.

        Args:
            k_values: Iterable of K values to evaluate.
            max_iter: Maximum iterations per model fit.
            verbose: Whether to print progress.

        Returns:
            Tuple of (best_k, list of likelihoods for each K).
        """
        best_k = None
        highest_ll = -np.inf
        likelihoods = []

        for k in k_values:
            if verbose:
                print(f"Testing K={k}")
            model = WeightedLDACAVI(
                self.X, K=k, alpha=self.alpha, eta=self.eta,
                omega1=self.omega1, omega2=self.omega2,
                test_size=0.2, random_state=self.random_state,
            )
            model.fit(max_iter=max_iter, verbose=verbose)
            ll = model.held_out if model.held_out is not None else -np.inf
            likelihoods.append(ll)
            if ll > highest_ll:
                best_k = k
                highest_ll = ll

        return best_k, likelihoods

    def find_optimal_params(self, param_grid, max_iter=1000, verbose=True):
        """Grid search over hyperparameters to find optimal configuration.

        Args:
            param_grid: Dict with keys 'K', 'alpha', 'eta', 'omega1', 'omega2',
                each mapping to a list of values to try.
            max_iter: Maximum iterations per model fit.
            verbose: Whether to print progress.

        Returns:
            Dict with 'best_params' and 'highest_likelihood'.
        """
        best_params = None
        highest_ll = -np.inf

        for k in param_grid['K']:
            for alpha in param_grid['alpha']:
                for eta in param_grid['eta']:
                    for omega1 in param_grid['omega1']:
                        for omega2 in param_grid['omega2']:
                            if verbose:
                                print(
                                    f"Testing: K={k}, alpha={alpha}, "
                                    f"eta={eta}, omega1={omega1}, omega2={omega2}"
                                )
                            model = WeightedLDACAVI(
                                self.X, K=k, alpha=alpha, eta=eta,
                                omega1=omega1, omega2=omega2,
                                test_size=0.2, random_state=self.random_state,
                            )
                            model.fit(max_iter=max_iter, verbose=False)
                            ll = model.calculate_log_likelihood(
                                model.theta_i_hat(), model.beta_hat(),
                                model.X_test,
                            )
                            if ll > highest_ll:
                                best_params = {
                                    'K': k, 'alpha': alpha, 'eta': eta,
                                    'omega1': omega1, 'omega2': omega2,
                                }
                                highest_ll = ll

        return {'best_params': best_params, 'highest_likelihood': highest_ll}

    def print_top_words(self, n_top_words=10):
        """Print the top words for each discovered topic.

        Args:
            n_top_words: Number of top words to display per topic.
        """
        beta = self.beta_hat()
        for k, beta_k in enumerate(beta):
            print(f"\nTopic #{k + 1}:")
            top_indices = beta_k.argsort()[-n_top_words:][::-1]
            for idx in top_indices:
                print(f"  {self.X_train.columns[idx]}: {beta_k[idx]:.6f}")

    def get_top_words(self, n_top_words=10):
        """Get the top words for each topic as a dictionary.

        Args:
            n_top_words: Number of top words per topic.

        Returns:
            Dict mapping topic index to list of (word, probability) tuples.
        """
        beta = self.beta_hat()
        topics = {}
        for k, beta_k in enumerate(beta):
            top_indices = beta_k.argsort()[-n_top_words:][::-1]
            topics[k] = [
                (self.X_train.columns[idx], beta_k[idx]) for idx in top_indices
            ]
        return topics
