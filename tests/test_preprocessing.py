"""Tests for the preprocessing module."""

import numpy as np
import pandas as pd
import pytest

from weighted_lda.preprocessing import (
    filter_by_response_rate,
    remove_duplicate_columns,
    encode_features,
    filter_sparse_rows,
    finalize_features,
)


@pytest.fixture
def sample_df():
    """Create a small synthetic survey DataFrame."""
    return pd.DataFrame({
        "Submission ID": ["s1", "s2", "s3", "s4", "s5"],
        "Age": ["25-34", "35-44", "25-34", None, "45-54"],
        "Where do you drink coffee?": ["Home", "Cafe", "Home", "Office", "Home"],
        "Where do you drink coffee? (At home)": [1, 0, 1, 0, 1],
        "Where do you drink coffee? (At a cafe)": [0, 1, 0, 0, 0],
        "Cups per day": [2, 3, 1, 2, None],
        "Binary col": [1, 0, 1, 1, 0],
    })


class TestFilterByResponseRate:
    def test_keeps_complete_columns(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [1, None, None]})
        result = filter_by_response_rate(df, threshold=0.9)
        assert "a" in result.columns
        assert "b" not in result.columns

    def test_threshold_boundary(self):
        df = pd.DataFrame({"a": [1, 2, None, 4, 5]})
        # 80% non-null
        result = filter_by_response_rate(df, threshold=0.8)
        assert "a" in result.columns
        result = filter_by_response_rate(df, threshold=0.9)
        assert "a" not in result.columns

    def test_all_null_column_removed(self):
        df = pd.DataFrame({"a": [1, 2], "b": [None, None]})
        result = filter_by_response_rate(df, threshold=0.1)
        assert "b" not in result.columns

    def test_empty_dataframe(self):
        df = pd.DataFrame()
        result = filter_by_response_rate(df, threshold=0.5)
        assert result.empty


class TestRemoveDuplicateColumns:
    def test_removes_generic_keeps_subcategories(self, sample_df):
        result = remove_duplicate_columns(sample_df)
        assert "Where do you drink coffee? (At home)" in result.columns
        assert "Where do you drink coffee? (At a cafe)" in result.columns
        assert "Where do you drink coffee?" not in result.columns

    def test_keeps_unique_columns(self, sample_df):
        result = remove_duplicate_columns(sample_df)
        assert "Age" in result.columns
        assert "Binary col" in result.columns

    def test_no_duplicates(self):
        df = pd.DataFrame({"a": [1], "b": [2], "c": [3]})
        result = remove_duplicate_columns(df)
        assert list(result.columns) == ["a", "b", "c"]


class TestEncodeFeatures:
    def test_one_hot_encodes_categoricals(self, sample_df):
        result = encode_features(sample_df)
        # Age should be one-hot encoded
        age_cols = [c for c in result.columns if c.startswith("Age_")]
        assert len(age_cols) > 0

    def test_preserves_binary_columns(self, sample_df):
        result = encode_features(sample_df)
        assert "Binary col" in result.columns

    def test_replaces_true_false(self):
        df = pd.DataFrame({"id": [1], "flag": [True]})
        result = encode_features(df)
        assert result["flag"].iloc[0] == 1


class TestFilterSparseRows:
    def test_removes_sparse_rows(self):
        df = pd.DataFrame({
            "id": [1, 2, 3],
            "a": [1, None, 1],
            "b": [1, None, 1],
            "c": [1, None, None],
        })
        result = filter_sparse_rows(df, threshold=0.5)
        assert len(result) == 2  # row with all None removed
        assert 1 not in result.index

    def test_keeps_complete_rows(self):
        df = pd.DataFrame({"id": [1], "a": [1], "b": [2]})
        result = filter_sparse_rows(df, threshold=0.5)
        assert len(result) == 1


class TestFinalizeFeatures:
    def test_drops_first_column(self):
        df = pd.DataFrame({"id": [1, 2], "a": [3, 4], "b": [5, 6]})
        result = finalize_features(df)
        assert "id" not in result.columns
        assert list(result.columns) == ["a", "b"]

    def test_fills_nan_with_zero(self):
        df = pd.DataFrame({"id": [1], "a": [None], "b": [2]})
        result = finalize_features(df)
        assert result["a"].iloc[0] == 0.0

    def test_converts_to_numeric(self):
        df = pd.DataFrame({"id": ["x"], "a": ["1.5"], "b": ["abc"]})
        result = finalize_features(df)
        assert result["a"].iloc[0] == 1.5
        assert result["b"].iloc[0] == 0.0  # non-numeric becomes NaN then 0
