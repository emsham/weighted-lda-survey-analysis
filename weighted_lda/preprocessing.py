"""Data preprocessing utilities for survey data analysis.

Functions for loading, cleaning, encoding, and preparing survey data
for use with topic models. Designed for binary/categorical survey responses
such as the Great American Coffee Taste Test dataset.
"""

import pandas as pd
import numpy as np


def load_raw_data(filepath):
    """Load raw survey data from a CSV file.

    Args:
        filepath: Path to the CSV data file.

    Returns:
        DataFrame with raw survey data.
    """
    return pd.read_csv(filepath)


def filter_by_response_rate(df, threshold=0.9):
    """Filter columns to keep only those with sufficient response rates.

    Args:
        df: Input DataFrame.
        threshold: Minimum fraction of non-null values required to keep a column.

    Returns:
        DataFrame with only high-response-rate columns retained.
    """
    response_rates = df.notnull().mean()
    columns_above = response_rates[response_rates >= threshold].index
    return df[columns_above]


def remove_duplicate_columns(df):
    """Remove duplicate base-name columns, keeping subcategory versions.

    When multiple columns share the same base name (text before parentheses),
    keeps the columns with parenthetical subcategories and removes the
    generic ones without parentheses.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with duplicate columns removed.
    """
    def extract_base_name(column_name):
        return column_name.split('(')[0].strip()

    base_names = {col: extract_base_name(col) for col in df.columns}

    columns_to_keep = []
    for col, base_name in base_names.items():
        duplicates = [c for c, b in base_names.items() if b == base_name and c != col]
        if '(' in col or not any('(' in dup for dup in duplicates):
            columns_to_keep.append(col)

    return df[columns_to_keep]


def encode_features(df):
    """Identify binary and categorical columns, then one-hot encode categoricals.

    Replaces True/False with 1/0, identifies which columns are already binary,
    and one-hot encodes remaining categorical (object-type) columns.

    Args:
        df: Input DataFrame (first column should be an ID column).

    Returns:
        DataFrame with categorical columns one-hot encoded.
    """
    def is_binary(col):
        unique_vals = pd.Series(col.dropna().unique())
        return unique_vals.isin([0, 1]).all()

    df = df.copy()
    df.replace({True: 1, False: 0}, inplace=True)

    columns_to_check = df.columns[1:]
    binary_columns = [col for col in columns_to_check if is_binary(df[col])]
    categorical_columns = [
        col for col in columns_to_check
        if col not in binary_columns and df[col].dtype == 'object'
    ]

    df_encoded = pd.get_dummies(df, columns=categorical_columns, dummy_na=True)
    return df_encoded


def filter_sparse_rows(df, threshold=0.2):
    """Remove rows where fewer than threshold fraction of features are non-null.

    Args:
        df: Input DataFrame.
        threshold: Minimum fraction of non-null values required to keep a row.

    Returns:
        DataFrame with sparse rows removed.
    """
    row_completeness = df.iloc[:, 1:].notnull().mean(axis=1)
    return df[row_completeness >= threshold]


def finalize_features(df):
    """Drop the ID column, convert to numeric, and fill NaN with 0.

    Args:
        df: Input DataFrame after encoding and filtering.

    Returns:
        Cleaned numeric DataFrame ready for model input.
    """
    df = df.iloc[:, 1:]
    df = df.apply(pd.to_numeric, errors='coerce')
    df = df.fillna(0)
    return df


def preprocess_pipeline(filepath, response_threshold=0.9, row_threshold=0.2):
    """Run the full preprocessing pipeline on raw survey data.

    Loads the data, filters by response rate, removes duplicate columns,
    encodes features, filters sparse rows, and prepares the final numeric matrix.

    Args:
        filepath: Path to the raw CSV data file.
        response_threshold: Minimum column response rate to retain.
        row_threshold: Minimum row completeness to retain.

    Returns:
        Cleaned, numeric DataFrame ready for topic modeling.
    """
    df = load_raw_data(filepath)
    df = filter_by_response_rate(df, threshold=response_threshold)
    df = remove_duplicate_columns(df)
    df = encode_features(df)
    df = filter_sparse_rows(df, threshold=row_threshold)
    df = finalize_features(df)
    return df
