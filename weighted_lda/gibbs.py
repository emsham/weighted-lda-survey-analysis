"""Weighted LDA using Gibbs Sampling.

This module implements a weighted variant of Latent Dirichlet Allocation where
the influence of document-topic and topic-word distributions can be separately
controlled through omega parameters. Inference is performed via collapsed
Gibbs sampling.
"""

import numpy as np


class WeightedLDAGibbs:
    """Weighted Latent Dirichlet Allocation with Gibbs Sampling inference.

    This model extends standard LDA by introducing weight parameters (omega1, omega2)
    that control the relative influence of the document-topic and topic-word
    distributions when sampling topic assignments.

    Args:
        dataframe: DataFrame or array-like representing the document-term matrix.
            NaN values are treated as unknown/missing.
        alpha: Dirichlet prior hyperparameter for document-topic distributions.
        eta: Dirichlet prior hyperparameter for topic-word distributions.
        K: Number of topics to discover.
        omega1: Weight for the document-topic distribution influence.
        omega2: Weight for the topic-word distribution influence.
    """

    UNKNOWN_INDEX = -1

    def __init__(self, dataframe, alpha, eta, K, omega1=1.0, omega2=1.0):
        self.df = dataframe.fillna(self.UNKNOWN_INDEX).to_numpy().astype(int)
        self.alpha = alpha
        self.eta = eta
        self.K = K
        self.omega1 = omega1
        self.omega2 = omega2
        self.n, self.m = self.df.shape

        self.thetas = None
        self.betas = None
        self.zs = None

    def _init_vars(self):
        """Initialize latent variables theta, beta, and z."""
        self.thetas = self._init_dirichlet(self.alpha, self.K, self.n)
        self.betas = self._init_dirichlet(self.eta, self.m, self.K)
        self.zs = self._init_categorical(self.thetas)

    def _init_dirichlet(self, param, ny, nx):
        """Sample from a symmetric Dirichlet distribution.

        Args:
            param: Concentration parameter.
            ny: Dimension of each Dirichlet draw.
            nx: Number of independent draws.

        Returns:
            Array of shape (nx, ny) with Dirichlet samples.
        """
        return np.random.dirichlet([param] * ny, size=nx)

    def _init_categorical(self, thetas):
        """Initialize topic assignments by sampling from theta distributions.

        Args:
            thetas: Document-topic distributions, shape (n_docs, K).

        Returns:
            Integer array of shape (n_docs, n_features) with topic assignments.
        """
        n, _ = thetas.shape
        zs = np.zeros((n, self.m), dtype=int)
        cumsum_thetas = np.cumsum(thetas, axis=1)
        for i in range(n):
            random_values = np.random.rand(self.m)
            zs[i] = np.searchsorted(cumsum_thetas[i], random_values, side='right')
        return zs

    def _calculate_nka(self):
        """Count co-occurrences of topics and features.

        Returns:
            Array of shape (K, m) where entry (k, v) counts how many times
            topic k co-occurs with feature v having value 1.
        """
        nka = np.zeros((self.K, self.m))
        for k in range(self.K):
            for v in range(self.m):
                condition_x = (self.df[:, v] == 1).reshape(-1, 1)
                nka[k, v] = np.sum((self.zs == k) & condition_x)
        return nka

    def _calculate_mi(self):
        """Count topic assignments per document.

        Returns:
            Array of shape (n_docs, K) with topic counts per document.
        """
        mi = np.zeros((self.n, self.K))
        for k in range(self.K):
            mi[:, k] = np.sum(self.zs == k, axis=1)
        return mi

    def _posterior_dirichlet(self, param, ny, nx, ndata):
        """Sample from the posterior Dirichlet distribution.

        Args:
            param: Prior concentration parameter.
            ny: Dimension of each Dirichlet draw.
            nx: Number of independent draws.
            ndata: Sufficient statistics (counts) to add to the prior.

        Returns:
            Array of shape (nx, ny) with posterior Dirichlet samples.
        """
        params = np.full((nx, ny), param) + ndata
        return np.array([np.random.dirichlet(p) for p in params])

    def _posterior_theta(self):
        """Sample theta from its full conditional.

        Returns:
            Array of shape (n_docs, K) with document-topic distributions.
        """
        mi = self._calculate_mi()
        return self._posterior_dirichlet(self.alpha, self.K, self.n, mi)

    def _posterior_beta(self):
        """Sample beta from its full conditional.

        Returns:
            Array of shape (K, m) with topic-word distributions.
        """
        nka = self._calculate_nka()
        nk = np.sum(nka, axis=1).reshape(-1, 1)
        return self._posterior_dirichlet(self.eta, self.m, self.K, nk)

    def _log_conditional_z(self, i, j):
        """Compute log conditional probability of z_ij for each topic.

        Args:
            i: Document index.
            j: Feature index.

        Returns:
            Array of length K with log probabilities (or -inf for invalid).
        """
        log_prob = np.full(self.K, -np.inf, dtype=float)

        if self.df[i, j] == self.UNKNOWN_INDEX:
            return log_prob

        xij = int(self.df[i, j])
        if xij < 0 or xij >= self.betas.shape[1]:
            return log_prob

        log_prob = (
            self.omega1 * np.log(self.thetas[i])
            + self.omega2 * np.log(self.betas[:, xij])
        )
        return log_prob

    def _sample_z(self, i, j):
        """Sample a topic assignment for position (i, j).

        Args:
            i: Document index.
            j: Feature index.

        Returns:
            Sampled topic index.
        """
        log_probs = self._log_conditional_z(i, j)
        probs = np.exp(log_probs - np.max(log_probs))
        probs = np.nan_to_num(probs, nan=1e-10)
        probs /= np.sum(probs)
        return np.random.choice(self.K, p=probs)

    def log_likelihood(self):
        """Compute the log likelihood of the current model state.

        Returns:
            Total log likelihood (scalar).
        """
        total = 0.0
        for i in range(self.n):
            for j in range(self.m):
                k = self.zs[i, j]
                if self.df[i, j] == self.UNKNOWN_INDEX:
                    continue
                xij = int(self.df[i, j])
                if xij < 0 or xij >= self.betas.shape[1]:
                    continue
                total += (
                    self.omega1 * np.log(self.thetas[i, k])
                    + self.omega2 * np.log(self.betas[k, xij])
                )
        return total

    def fit(self, max_iter=1000, convergence_threshold=1e-4,
            ll_threshold=1e-3, verbose=True):
        """Run the Gibbs sampling algorithm.

        Args:
            max_iter: Maximum number of sampling iterations.
            convergence_threshold: Threshold for parameter change convergence.
            ll_threshold: Threshold for log likelihood change convergence.
            verbose: Whether to print progress.

        Returns:
            Tuple of (betas, thetas, zs, log_likelihoods).
        """
        self._init_vars()
        prev_theta = None
        prev_beta = None
        log_likelihoods = []

        for iteration in range(max_iter):
            if verbose and iteration % 100 == 0:
                print(f'Iteration: {iteration}')

            self.thetas = self._posterior_theta()
            self.betas = self._posterior_beta()

            for i in range(self.n):
                for j in range(self.m):
                    self.zs[i, j] = self._sample_z(i, j)

            ll = self.log_likelihood()
            log_likelihoods.append(ll)

            if prev_theta is not None and prev_beta is not None:
                theta_diff = np.linalg.norm(self.thetas - prev_theta)
                beta_diff = np.linalg.norm(self.betas - prev_beta)
                if (abs(theta_diff) < convergence_threshold
                        and abs(beta_diff) < convergence_threshold):
                    if verbose:
                        print(f'Parameter convergence at iteration {iteration}')
                    break

            if (len(log_likelihoods) > 1
                    and abs(log_likelihoods[-1] - log_likelihoods[-2]) < ll_threshold):
                if verbose:
                    print(f'Log likelihood convergence at iteration {iteration}')
                break

            prev_theta = self.thetas.copy()
            prev_beta = self.betas.copy()

        return self.betas, self.thetas, self.zs, log_likelihoods
