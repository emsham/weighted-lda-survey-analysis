"""Weighted Latent Dirichlet Allocation for survey data analysis.

This package implements weighted variants of LDA with two inference methods:
Coordinate Ascent Variational Inference (CAVI) and Gibbs Sampling. The omega
weight parameters allow controlling the relative influence of document-topic
and topic-word distributions.
"""

from weighted_lda.cavi import WeightedLDACAVI
from weighted_lda.gibbs import WeightedLDAGibbs
from weighted_lda.preprocessing import (
    load_raw_data,
    filter_by_response_rate,
    remove_duplicate_columns,
    encode_features,
    filter_sparse_rows,
    finalize_features,
    preprocess_pipeline,
)
from weighted_lda.evaluation import has_converged, compute_topic_coherence
from weighted_lda.visualization import (
    setup_style,
    plot_elbo,
    plot_likelihood_vs_k,
    plot_omega_surface,
    plot_top_words,
)

__all__ = [
    "WeightedLDACAVI",
    "WeightedLDAGibbs",
    "load_raw_data",
    "filter_by_response_rate",
    "remove_duplicate_columns",
    "encode_features",
    "filter_sparse_rows",
    "finalize_features",
    "preprocess_pipeline",
    "has_converged",
    "compute_topic_coherence",
    "setup_style",
    "plot_elbo",
    "plot_likelihood_vs_k",
    "plot_omega_surface",
    "plot_top_words",
]
