"""Lab 4 order: split first; fit imputation, clipping and scaling only on train."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .dataset import FEATURES


class Preprocessor(TransformerMixin, BaseEstimator):
    def __init__(self, lower_quantile=.01, upper_quantile=.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def _frame(self, X):
        if list(X.columns) != FEATURES:
            raise ValueError("Feature names/order must match the saved schema exactly")
        frame = X.astype(float).copy()
        if np.isinf(frame.to_numpy()).any() or (frame < 0).any().any():
            raise ValueError("Features must be nonnegative and finite, or NaN")
        return frame

    def fit(self, X, y=None):
        if not 0 <= self.lower_quantile < self.upper_quantile <= 1:
            raise ValueError("Invalid clipping quantiles")
        frame = self._frame(X)
        self.medians_ = frame.median()
        if self.medians_.isna().any():
            raise ValueError("Feature is completely missing in training")
        filled = frame.fillna(self.medians_)
        self.lower_ = filled.quantile(self.lower_quantile)
        self.upper_ = filled.quantile(self.upper_quantile)
        clipped = filled.clip(self.lower_, self.upper_, axis=1)
        self.scaler_ = StandardScaler().fit(clipped)
        self.feature_names_in_ = np.asarray(FEATURES, dtype=object)
        self.n_features_in_ = len(FEATURES)
        self.fit_rows_ = len(frame)
        return self

    def transform(self, X):
        check_is_fitted(self, "scaler_")
        frame = self._frame(X).fillna(self.medians_).clip(self.lower_, self.upper_, axis=1)
        output = self.scaler_.transform(frame).astype(np.float32)
        if not np.isfinite(output).all():
            raise ValueError("Non-finite transformed values")
        return output

    def summary(self):
        check_is_fitted(self, "scaler_")
        return {"features": FEATURES, "fit_rows": self.fit_rows_,
                "median": self.medians_.to_dict(), "lower_clip": self.lower_.to_dict(),
                "upper_clip": self.upper_.to_dict(), "mean": self.scaler_.mean_.tolist(),
                "scale": self.scaler_.scale_.tolist()}
