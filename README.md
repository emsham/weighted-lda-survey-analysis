# Weighted Latent Dirichlet Allocation for Survey Data Analysis

A class research project for PhD-level **Probabilistic Models and Machine Learning** (STCS 6701) at Columbia University.

This project extends standard Latent Dirichlet Allocation (LDA) with tunable weight parameters that control the relative influence of document-topic and topic-word distributions. Two inference methods are implemented from scratch: **Coordinate Ascent Variational Inference (CAVI)** and **Gibbs Sampling**. The models are applied to the [Great American Coffee Taste Test](https://github.com/rfordatascience/tidytuesday/tree/master/data/2024/2024-05-14) survey dataset to discover latent preference groups among coffee consumers.

## Project Structure

```
weighted-lda-survey-analysis/
├── weighted_lda/               # Python package
│   ├── __init__.py             # Public API exports
│   ├── cavi.py                 # Weighted LDA with CAVI inference
│   ├── gibbs.py                # Weighted LDA with Gibbs Sampling
│   ├── preprocessing.py        # Survey data cleaning pipeline
│   ├── evaluation.py           # Convergence & model selection utilities
│   └── visualization.py        # Plotting functions (ELBO, topics, etc.)
├── tests/                      # Unit tests (pytest)
│   ├── test_cavi.py
│   ├── test_gibbs.py
│   ├── test_preprocessing.py
│   └── test_evaluation.py
├── notebooks/                  # Interactive analysis notebooks
│   ├── WeightedLDA_Analysis.ipynb   # Full analysis walkthrough
│   ├── WeightedLDACAVI.ipynb        # CAVI experiments & results
│   ├── WeightedLDAGibbs.ipynb       # Gibbs sampling experiments
│   ├── data_cleanup.ipynb           # Data preprocessing walkthrough
│   └── plotter.ipynb                # Visualization experiments
├── data/                       # Data directory (not tracked in git)
├── run.py                      # CLI entry point
├── pyproject.toml              # Build configuration & dependencies
├── requirements.txt            # Runtime dependencies
└── README.md
```

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/weighted-lda-survey-analysis.git
cd weighted-lda-survey-analysis

# Install in development mode with test dependencies
pip install -e ".[dev]"
```

## Dataset

This project uses the **Great American Coffee Taste Test** dataset, a survey of ~4,000 respondents on their coffee preferences, collected by James Hoffmann.

**Download:** Place the CSV file in the `data/` directory:
- Source: [TidyTuesday 2024-05-14](https://github.com/rfordatascience/tidytuesday/tree/master/data/2024/2024-05-14)
- Direct: `GACTT_RESULTS_ANONYMIZED_v2.csv`

The preprocessing pipeline handles the raw CSV automatically, including response-rate filtering, one-hot encoding of categorical variables, and sparse-row removal.

## Usage

### CLI

```bash
# Train with default settings (CAVI, K=7)
python run.py --data data/GACTT_RESULTS_ANONYMIZED_v2.csv

# Specify hyperparameters
python run.py --data data/GACTT_RESULTS_ANONYMIZED_v2.csv \
    --K 7 --alpha 1.5 --eta 1.5 --omega1 1.0 --omega2 0.5

# Search for optimal number of topics
python run.py --data data/GACTT_RESULTS_ANONYMIZED_v2.csv --search-k 3 10

# Use Gibbs sampling
python run.py --data data/GACTT_RESULTS_ANONYMIZED_v2.csv --method gibbs --K 5

# Use pre-cleaned data
python run.py --data data/cleaned_data.csv --skip-preprocessing

# Save convergence plot
python run.py --data data/GACTT_RESULTS_ANONYMIZED_v2.csv --save-plot elbo.png

# See all options
python run.py --help
```

### Notebook

Open `notebooks/WeightedLDA_Analysis.ipynb` for an interactive walkthrough that includes data preprocessing, model fitting, hyperparameter tuning, and result visualization.

### Library API

```python
import pandas as pd
from weighted_lda import WeightedLDACAVI, preprocess_pipeline

# Preprocess raw survey data
df = preprocess_pipeline("data/GACTT_RESULTS_ANONYMIZED_v2.csv")

# Fit a Weighted LDA model with CAVI
model = WeightedLDACAVI(df, K=7, alpha=1.5, eta=1.5, omega1=1.0, omega2=0.5)
model.fit(max_iter=1000)

# Inspect discovered topics
model.print_top_words(n_top_words=10)

# Get topic-word distributions
beta = model.beta_hat()

# Evaluate held-out likelihood
print(f"Held-out log likelihood: {model.held_out:.3f}")
```

## Implementation Details

| Component | Description |
|---|---|
| **Weighted LDA** | Extends standard LDA with omega1/omega2 parameters weighting the document-topic and topic-word influence in inference updates |
| **CAVI** | Coordinate Ascent Variational Inference optimizing the ELBO; updates variational parameters phi (topic assignments), gamma (document-topic), and lambda (topic-word) |
| **Gibbs Sampling** | Collapsed Gibbs sampler drawing from full conditional distributions for theta, beta, and z |
| **Model Selection** | Held-out log likelihood evaluation with train/test split; grid search over K, alpha, eta, omega1, omega2 |
| **Convergence** | ELBO-based convergence detection with configurable epsilon and consecutive-iteration thresholds |
| **Preprocessing** | Response-rate filtering, duplicate column removal, one-hot encoding, sparse-row filtering |

## Results Summary

- **Optimal K = 7** topics discovered via held-out log likelihood comparison across K in {3, ..., 10}
- **Weighted LDA** (omega1=1.0, omega2=0.5) produces more interpretable, distinct topic clusters compared to standard LDA (omega1=omega2=1.0), where all topics collapse to near-identical distributions
- Topics correspond to meaningful coffee consumer segments: expertise-focused, light-roast enthusiasts, strong-coffee drinkers, black-coffee purists, etc.
- CAVI typically converges within 200-500 iterations

## Testing

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run a specific test file
pytest tests/test_cavi.py

# Run with coverage
pytest --cov=weighted_lda
```

## License

MIT
