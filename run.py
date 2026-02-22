#!/usr/bin/env python
"""CLI entry point for Weighted LDA topic modeling.

Train and evaluate Weighted LDA models on survey data using either
Coordinate Ascent Variational Inference (CAVI) or Gibbs Sampling.

Examples:
    # Run CAVI with default settings
    python run.py --data data/GACTT_RESULTS_ANONYMIZED_v2.csv

    # Run with specific hyperparameters
    python run.py --data data/GACTT_RESULTS_ANONYMIZED_v2.csv --K 7 --alpha 1.5 --eta 1.5

    # Use Gibbs sampling instead
    python run.py --data data/GACTT_RESULTS_ANONYMIZED_v2.csv --method gibbs --K 5

    # Search for optimal K
    python run.py --data data/GACTT_RESULTS_ANONYMIZED_v2.csv --search-k 3 10

    # Use pre-cleaned data
    python run.py --data data/cleaned_data.csv --skip-preprocessing
"""

import argparse
import sys

import numpy as np
import pandas as pd

from weighted_lda.preprocessing import preprocess_pipeline
from weighted_lda.cavi import WeightedLDACAVI
from weighted_lda.gibbs import WeightedLDAGibbs
from weighted_lda.visualization import plot_elbo, plot_likelihood_vs_k, setup_style


def parse_args(argv=None):
    """Parse command-line arguments.

    Args:
        argv: Argument list (defaults to sys.argv).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Weighted LDA Topic Modeling for Survey Data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --data data/GACTT_RESULTS_ANONYMIZED_v2.csv
  python run.py --data data/GACTT_RESULTS_ANONYMIZED_v2.csv --K 7 --omega1 1.0 --omega2 0.5
  python run.py --data data/GACTT_RESULTS_ANONYMIZED_v2.csv --search-k 3 10
  python run.py --data data/cleaned_data.csv --skip-preprocessing --method gibbs
        """,
    )

    parser.add_argument(
        "--data", required=True,
        help="Path to the input CSV data file.",
    )
    parser.add_argument(
        "--method", choices=["cavi", "gibbs"], default="cavi",
        help="Inference method: 'cavi' (variational) or 'gibbs' (sampling). Default: cavi",
    )
    parser.add_argument(
        "--K", type=int, default=7,
        help="Number of topics. Default: 7",
    )
    parser.add_argument(
        "--alpha", type=float, default=1.0,
        help="Dirichlet prior for document-topic distributions. Default: 1.0",
    )
    parser.add_argument(
        "--eta", type=float, default=1.0,
        help="Dirichlet prior for topic-word distributions. Default: 1.0",
    )
    parser.add_argument(
        "--omega1", type=float, default=1.0,
        help="Weight for document-topic influence. Default: 1.0",
    )
    parser.add_argument(
        "--omega2", type=float, default=1.0,
        help="Weight for topic-word influence. Default: 1.0",
    )
    parser.add_argument(
        "--max-iter", type=int, default=1000,
        help="Maximum training iterations. Default: 1000",
    )
    parser.add_argument(
        "--top-words", type=int, default=10,
        help="Number of top words to display per topic. Default: 10",
    )
    parser.add_argument(
        "--skip-preprocessing", action="store_true",
        help="Skip preprocessing (use if data is already cleaned).",
    )
    parser.add_argument(
        "--response-threshold", type=float, default=0.9,
        help="Min column response rate for preprocessing. Default: 0.9",
    )
    parser.add_argument(
        "--search-k", nargs=2, type=int, metavar=("MIN_K", "MAX_K"),
        help="Search for optimal K in range [MIN_K, MAX_K].",
    )
    parser.add_argument(
        "--save-plot", type=str, default=None,
        help="Path to save the ELBO/likelihood plot.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility. Default: 42",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress progress output.",
    )

    return parser.parse_args(argv)


def load_data(args):
    """Load and optionally preprocess the data.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Cleaned DataFrame ready for modeling.
    """
    if args.skip_preprocessing:
        print(f"Loading pre-cleaned data from {args.data}")
        df = pd.read_csv(args.data)
        df = df.fillna(0)
        # Drop index column if present
        if df.columns[0] == "Unnamed: 0":
            df = df.iloc[:, 1:]
        df = df.apply(pd.to_numeric, errors="coerce").fillna(0)
    else:
        print(f"Preprocessing raw data from {args.data}")
        df = preprocess_pipeline(
            args.data, response_threshold=args.response_threshold
        )

    print(f"Data shape: {df.shape[0]} documents x {df.shape[1]} features")
    return df


def run_cavi(df, args):
    """Train and evaluate a CAVI model.

    Args:
        df: Preprocessed DataFrame.
        args: Parsed command-line arguments.

    Returns:
        Fitted WeightedLDACAVI model.
    """
    verbose = not args.quiet
    model = WeightedLDACAVI(
        df, K=args.K, alpha=args.alpha, eta=args.eta,
        omega1=args.omega1, omega2=args.omega2,
        random_state=args.seed,
    )
    model.fit(max_iter=args.max_iter, verbose=verbose)
    return model


def run_gibbs(df, args):
    """Train and evaluate a Gibbs model.

    Args:
        df: Preprocessed DataFrame.
        args: Parsed command-line arguments.

    Returns:
        Fitted WeightedLDAGibbs model.
    """
    verbose = not args.quiet
    model = WeightedLDAGibbs(
        df, alpha=args.alpha, eta=args.eta, K=args.K,
        omega1=args.omega1, omega2=args.omega2,
    )
    betas, thetas, zs, log_likelihoods = model.fit(
        max_iter=args.max_iter, verbose=verbose,
    )
    return model, log_likelihoods


def search_optimal_k(df, args):
    """Search for the optimal number of topics.

    Args:
        df: Preprocessed DataFrame.
        args: Parsed command-line arguments.
    """
    min_k, max_k = args.search_k
    k_values = range(min_k, max_k + 1)
    verbose = not args.quiet

    print(f"\nSearching for optimal K in [{min_k}, {max_k}]...")
    model = WeightedLDACAVI(
        df, K=min_k, alpha=args.alpha, eta=args.eta,
        omega1=args.omega1, omega2=args.omega2,
        random_state=args.seed,
    )
    best_k, likelihoods = model.find_optimal_k(
        k_values, max_iter=args.max_iter, verbose=verbose
    )

    print(f"\nResults:")
    for k, ll in zip(k_values, likelihoods):
        marker = " <-- best" if k == best_k else ""
        print(f"  K={k}: log likelihood = {ll:.2f}{marker}")
    print(f"\nOptimal K = {best_k}")

    if args.save_plot:
        setup_style()
        ax = plot_likelihood_vs_k(list(k_values), likelihoods)
        ax.figure.savefig(args.save_plot, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {args.save_plot}")

    return best_k, likelihoods


def main(argv=None):
    """Main entry point.

    Args:
        argv: Command-line arguments (defaults to sys.argv).
    """
    args = parse_args(argv)
    np.random.seed(args.seed)

    df = load_data(args)

    if args.search_k:
        search_optimal_k(df, args)
        return

    print(f"\nTraining Weighted LDA ({args.method.upper()}) with K={args.K}")
    print(f"  alpha={args.alpha}, eta={args.eta}, "
          f"omega1={args.omega1}, omega2={args.omega2}")
    print()

    if args.method == "cavi":
        model = run_cavi(df, args)
        print(f"\nFinal ELBO: {model.elbo_values[-1]:.3f}")
        if model.held_out is not None:
            print(f"Held-out log likelihood: {model.held_out:.3f}")
        model.print_top_words(n_top_words=args.top_words)

        if args.save_plot:
            setup_style()
            ax = plot_elbo(model.elbo_values)
            ax.figure.savefig(args.save_plot, dpi=150, bbox_inches="tight")
            print(f"\nPlot saved to {args.save_plot}")

    elif args.method == "gibbs":
        model, log_likelihoods = run_gibbs(df, args)
        print(f"\nFinal log likelihood: {log_likelihoods[-1]:.3f}")

        if args.save_plot and log_likelihoods:
            setup_style()
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(log_likelihoods, linewidth=2)
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Log Likelihood")
            ax.set_title("Gibbs Sampling Convergence")
            fig.savefig(args.save_plot, dpi=150, bbox_inches="tight")
            print(f"\nPlot saved to {args.save_plot}")


if __name__ == "__main__":
    main()
