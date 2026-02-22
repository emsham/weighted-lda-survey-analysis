"""Visualization utilities for Weighted LDA models.

Plotting functions for ELBO convergence, model selection,
hyperparameter surfaces, and topic analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.interpolate import make_interp_spline


def setup_style():
    """Configure matplotlib/seaborn plotting style."""
    sns.set_style("whitegrid")
    sns.set_context("talk", font_scale=1.2)


def plot_elbo(elbo_values, title="ELBO Convergence", ax=None):
    """Plot ELBO values over training iterations.

    Args:
        elbo_values: List of ELBO values from model training.
        title: Plot title.
        ax: Optional matplotlib Axes to plot on.

    Returns:
        The matplotlib Axes object.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(elbo_values, linewidth=2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("ELBO")
    ax.set_title(title)
    ax.grid(True)
    return ax


def plot_likelihood_vs_k(k_values, likelihoods, title="Held-out Likelihood vs K",
                         smooth=True, ax=None):
    """Plot held-out log likelihood as a function of the number of topics.

    Args:
        k_values: Array-like of K values tested.
        likelihoods: Corresponding held-out log likelihoods.
        title: Plot title.
        smooth: Whether to apply spline smoothing.
        ax: Optional matplotlib Axes.

    Returns:
        The matplotlib Axes object.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    k_arr = np.array(k_values)
    ll_arr = np.array(likelihoods)

    valid = ~np.isnan(ll_arr)
    k_arr = k_arr[valid]
    ll_arr = ll_arr[valid]

    if len(k_arr) < 2:
        ax.text(0.5, 0.5, "Not enough valid data points",
                ha='center', va='center', transform=ax.transAxes)
        return ax

    if smooth and len(k_arr) >= 4:
        spl = make_interp_spline(k_arr, ll_arr)
        k_smooth = np.linspace(k_arr.min(), k_arr.max(), 500)
        ll_smooth = spl(k_smooth)
        ax.plot(k_smooth, ll_smooth, 'b-', linewidth=2)
    else:
        ax.plot(k_arr, ll_arr, 'b-o', linewidth=2)

    ax.set_xlabel("K (Number of Topics)")
    ax.set_ylabel("Held-out Log Likelihood")
    ax.set_title(title)
    ax.grid(True)
    return ax


def plot_omega_surface(likelihoods_dict, title="Likelihood vs Omega Weights", ax=None):
    """Plot a 3D surface of likelihoods over omega1/omega2 combinations.

    Args:
        likelihoods_dict: Dict mapping (omega1, omega2) tuples to likelihood values.
        title: Plot title.
        ax: Optional 3D matplotlib Axes.

    Returns:
        The matplotlib Axes object.
    """
    fig = plt.figure(figsize=(10, 10))
    if ax is None:
        ax = fig.add_subplot(111, projection='3d')

    keys = list(likelihoods_dict.keys())
    values = [likelihoods_dict[k] for k in keys]
    values = [v[0] if isinstance(v, list) else v for v in values]

    x = [k[0] for k in keys]
    y = [k[1] for k in keys]

    ax.scatter(x, y, values)
    ax.set_xlabel('Omega1', fontsize=10)
    ax.set_ylabel('Omega2', fontsize=10)
    ax.set_zlabel('Likelihood', fontsize=10)
    ax.set_title(title)
    ax.view_init(elev=20, azim=35)
    ax.tick_params(axis='both', which='major', labelsize=8)
    return ax


def plot_top_words(model, n_top_words=10, figsize=None):
    """Create a horizontal bar chart of top words for each topic.

    Args:
        model: A fitted WeightedLDACAVI model with X_train columns and beta_hat().
        n_top_words: Number of top words to show per topic.
        figsize: Optional figure size tuple.

    Returns:
        The matplotlib Figure object.
    """
    beta = model.beta_hat()
    K = beta.shape[0]

    if figsize is None:
        figsize = (12, 4 * K)

    fig, axes = plt.subplots(K, 1, figsize=figsize)
    if K == 1:
        axes = [axes]

    for k in range(K):
        top_indices = beta[k].argsort()[-n_top_words:][::-1]
        words = [model.X_train.columns[i] for i in top_indices]
        probs = [beta[k, i] for i in top_indices]

        axes[k].barh(range(n_top_words), probs[::-1])
        axes[k].set_yticks(range(n_top_words))
        axes[k].set_yticklabels(words[::-1], fontsize=8)
        axes[k].set_title(f"Topic {k + 1}")
        axes[k].set_xlabel("Probability")

    plt.tight_layout()
    return fig
