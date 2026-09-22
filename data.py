import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from config import COLUMN_NAMES, DATA_PATH, FEATURES, ZERO_AS_MISSING_COLS


def load_data(path=DATA_PATH):
    frame = pd.read_csv(path, header=None)
    if frame.shape[1] != len(COLUMN_NAMES):
        raise ValueError("CSV must contain eight features followed by Outcome.")
    if frame.iloc[0].tolist() == COLUMN_NAMES:
        frame = frame.iloc[1:].reset_index(drop=True)
    frame.columns = COLUMN_NAMES
    frame = frame.apply(pd.to_numeric, errors="raise")
    validate_features(frame[FEATURES])
    if frame.Outcome.isna().any() or not frame.Outcome.isin([0, 1]).all():
        raise ValueError("Outcome must be 0 or 1 with no missing labels.")
    frame = frame.drop_duplicates().reset_index(drop=True)
    if frame.groupby(FEATURES, dropna=False).Outcome.nunique().gt(1).any():
        raise ValueError("Identical feature rows have conflicting outcomes.")
    if frame.Outcome.value_counts().reindex([0, 1], fill_value=0).min() < 10:
        raise ValueError("At least 10 rows per class are required.")
    return frame


def clean_data(frame):
    frame = frame.copy()
    frame[ZERO_AS_MISSING_COLS] = frame[ZERO_AS_MISSING_COLS].replace(0, np.nan)
    return frame


def validate_features(frame):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Provide a pandas DataFrame with the eight named features.")
    if frame.empty or frame.columns.has_duplicates or set(frame.columns) != set(FEATURES):
        raise ValueError(f"Expected exactly these columns: {FEATURES}; at least one row required.")
    result = frame.loc[:, FEATURES].copy()
    for name in FEATURES:
        if result[name].map(lambda value: isinstance(value, (bool, np.bool_))).any():
            raise ValueError(f"{name} must be numeric, not boolean.")
        result[name] = pd.to_numeric(result[name], errors="raise").astype(float)
    if np.isinf(result.to_numpy()).any() or (result < 0).any().any():
        raise ValueError("Inputs cannot contain infinity or negative numbers.")
    if result[["Pregnancies", "Age", "DiabetesPedigreeFunction"]].isna().any().any():
        raise ValueError("Pregnancies, Age and DiabetesPedigreeFunction are required.")
    if (result["Age"] < 21).any():
        raise ValueError("This dataset does not support predictions for ages below 21.")
    for name in ["Age", "Pregnancies"]:
        if (result[name] % 1 != 0).any():
            raise ValueError(f"{name} must contain whole numbers.")
    if (result["DiabetesPedigreeFunction"] <= 0).any():
        raise ValueError("DiabetesPedigreeFunction must be positive.")
    return result


class CleanFeatures(TransformerMixin, BaseEstimator):
    """Keep this module beside the pickle: loading references this class by name."""

    def fit(self, X, y=None):
        validate_features(X)
        self.feature_names_in_ = np.asarray(FEATURES, dtype=object)
        self.n_features_in_ = len(FEATURES)
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        frame = validate_features(X)
        # These five zeros mean missing; zero pregnancies remains a valid value.
        frame = clean_data(frame)
        if frame[ZERO_AS_MISSING_COLS].isna().all(axis=1).any():
            raise ValueError("At least one of the five measurement fields must be supplied.")
        return frame

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURES, dtype=object)
