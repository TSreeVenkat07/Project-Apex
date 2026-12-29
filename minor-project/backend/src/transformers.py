"""Custom scikit-learn transformers for the FairGhar pricing pipeline."""

from typing import Any
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class LocationGrouper(BaseEstimator, TransformerMixin):
    """Group rare locations (< min_count training rows) into 'other'."""

    def __init__(self, min_count: int = 10) -> None:
        self.min_count = min_count

    def fit(self, X: Any, y: Any = None) -> "LocationGrouper":
        series = self._to_series(X)
        counts = series.value_counts()
        self.frequent_locations_ = set(counts[counts >= self.min_count].index)
        return self

    def transform(self, X: Any) -> np.ndarray:
        series = self._to_series(X)
        mapped = series.apply(
            lambda loc: loc if loc in self.frequent_locations_ else "other"
        )
        return mapped.to_numpy().reshape(-1, 1)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(["location"])

    @staticmethod
    def _to_series(X: Any) -> pd.Series:
        if isinstance(X, pd.DataFrame):
            col = X.iloc[:, 0]
        elif isinstance(X, pd.Series):
            col = X
        else:
            arr = np.asarray(X)
            col = pd.Series(arr[:, 0] if arr.ndim > 1 else arr)
        return col.astype(str).str.strip()


class LogTransformer(BaseEstimator, TransformerMixin):
    """Apply natural logarithm to positive numeric features."""

    def fit(self, X: Any, y: Any = None) -> "LogTransformer":
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if np.any(arr <= 0):
            raise ValueError("LogTransformer requires strictly positive values.")
        return np.log(arr)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is None:
            return np.array(["log_feature"])
        return np.array([f"log_{name}" for name in input_features])
