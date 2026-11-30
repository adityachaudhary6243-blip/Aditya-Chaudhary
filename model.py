import re
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier, HistGradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score


# ------------------------- shared data hygiene -------------------------

GRID_NUM = [
    "ambient_temp_c", "relative_humidity_pct", "solar_irradiance_wm2",
    "industrial_activity_index", "voltage_kv", "power_factor", "hour_of_day"
]
GRID_CAT = ["substation_zone", "is_weekend"]

PAY_NUM = [
    "txn_amount_usd", "txn_velocity_1h", "txn_velocity_24h", "geo_distance_km",
    "device_trust_score", "ip_proxy_risk_index", "account_age_days",
    "failed_auth_attempts"
]
PAY_CAT = ["merchant_category", "is_cross_border"]

SHOP_NUM = [
    "annual_spend_usd", "purchase_frequency_yr", "avg_basket_size_usd",
    "days_since_last_order", "discount_affinity_pct", "return_rate_pct",
    "app_session_mins_wk"
]
SHOP_CAT = ["preferred_channel", "loyalty_tier"]

ID_COLS = {"record_id", "txn_id", "shopper_id"}


def _numeric(series):
    """Parse numbers from values such as '$145.20', '88.4 units', or '1,234'."""
    s = series.astype("string").str.strip()
    s = s.replace({
        "": pd.NA, "NA": pd.NA, "N/A": pd.NA, "null": pd.NA,
        "None": pd.NA, "--": pd.NA, "unknown": pd.NA, "ERR_READ": pd.NA,
        "error": pd.NA, "corrupt_sensor": pd.NA
    })

        s = s.str.replace(r"[^0-9eE.+\-]", "", regex=True)
    return pd.to_numeric(s, errors="coerce")


def _category(series):
    s = series.astype("string").str.strip().str.lower()
    s = s.replace({
        "": pd.NA, "na": pd.NA, "n/a": pd.NA, "null": pd.NA,
        "none": pd.NA, "--": pd.NA, "unknown": pd.NA
    })
    return s.fillna("__missing__").astype(str)


def _binary(series):
    s = series.astype("string").str.strip().str.lower()
    mapping = {
        "yes": 1.0, "true": 1.0, "1": 1.0, "1.0": 1.0,
        "no": 0.0, "false": 0.0, "0": 0.0, "0.0": 0.0
    }
    mapped = s.map(mapping)
    return mapped.fillna(_numeric(series))


class FrameCleaner(BaseEstimator, TransformerMixin):
    """Stable, train-fitted parser, outlier clipping and feature engineering."""
    def __init__(self, numeric_cols, categorical_cols, track):
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.track = track

    def fit(self, X, y=None):
        X = pd.DataFrame(X).copy()
        self.num_cols_ = [c for c in self.numeric_cols if c in X.columns]
        self.cat_cols_ = [c for c in self.categorical_cols if c in X.columns]
        self.bounds_ = {}
        self.medians_ = {}
        for c in self.num_cols_:
            vals = _numeric(X[c])
            lo, hi = vals.quantile(0.01), vals.quantile(0.99)
            self.bounds_[c] = (float(lo) if pd.notna(lo) else -np.inf,
                               float(hi) if pd.notna(hi) else np.inf)
            med = vals.median()
            self.medians_[c] = float(med) if pd.notna(med) else 0.0
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        out = pd.DataFrame(index=X.index)
        for c in self.num_cols_:
            vals = _numeric(X[c]) if c in X.columns else pd.Series(np.nan, index=X.index)
            lo, hi = self.bounds_[c]
            out[c] = vals.clip(lo, hi).fillna(self.medians_[c]).astype(float)
        for c in self.cat_cols_:
            vals = X[c] if c in X.columns else pd.Series(pd.NA, index=X.index)
            if c in ("is_weekend", "is_cross_border"):
                b = _binary(vals)
                out[c] = b.fillna(-1).astype(str)
            else:
                out[c] = _category(vals)

# Track-specific robust signals. Guard all divisions and logs.
        if self.track == "grid":
            if "hour_of_day" in out:
                h = out["hour_of_day"].clip(0, 23)
                out["hour_sin"] = np.sin(2 * np.pi * h / 24)
                out["hour_cos"] = np.cos(2 * np.pi * h / 24)
            if "ambient_temp_c" in out:
                out["temp_squared"] = out["ambient_temp_c"] ** 2
            if {"ambient_temp_c", "relative_humidity_pct"}.issubset(out.columns):
                out["heat_humidity"] = out["ambient_temp_c"] * out["relative_humidity_pct"] / 100
            if {"power_factor", "voltage_kv"}.issubset(out.columns):
                out["voltage_loss_proxy"] = out["voltage_kv"] * (1 - out["power_factor"])
        elif self.track == "pay":
            if "txn_amount_usd" in out:
                out["log_txn_amount"] = np.log1p(out["txn_amount_usd"].clip(lower=0))
            if {"txn_velocity_1h", "txn_velocity_24h"}.issubset(out.columns):
                out["velocity_ratio"] = out["txn_velocity_1h"] / (out["txn_velocity_24h"] + 1.0)
            if {"failed_auth_attempts", "device_trust_score"}.issubset(out.columns):
                out["auth_device_risk"] = out["failed_auth_attempts"] * (100 - out["device_trust_score"])
            if {"txn_amount_usd", "geo_distance_km"}.issubset(out.columns):
                out["amount_geo_interaction"] = np.log1p(out["txn_amount_usd"].clip(lower=0)) * np.log1p(out["geo_distance_km"].clip(lower=0))
        elif self.track == "shop":
            for c in ("annual_spend_usd", "avg_basket_size_usd", "app_session_mins_wk"):
                if c in out:
                    out["log_" + c] = np.log1p(out[c].clip(lower=0))
            if {"annual_spend_usd", "purchase_frequency_yr"}.issubset(out.columns):
                out["spend_per_order"] = out["annual_spend_usd"] / (out["purchase_frequency_yr"] + 1)
        return out.replace([np.inf, -np.inf], np.nan)
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return Pipeline([
        ("clean", cleaner),
        ("columns", ColumnTransformer([
            ("num", numeric_pipe, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_pipe, make_column_selector(dtype_exclude=np.number))
        ], remainder="drop"))
    ])


def _clean_target(y):
    vals = _numeric(pd.Series(y, copy=False))
    return vals


# ------------------------------ GridVolt ------------------------------

def train_gridvolt(X_train: pd.DataFrame, y_train: pd.Series):
    X = pd.DataFrame(X_train).drop(columns=list(ID_COLS), errors="ignore").copy()
    y = _clean_target(y_train)
    valid = y.notna() & np.isfinite(y)
    X, y = X.loc[valid], y.loc[valid]
    if len(y) < 20:
        raise ValueError("Not enough valid GridVolt target rows to train.")
    cleaner = FrameCleaner(GRID_NUM, GRID_CAT, "grid")
    prep = _preprocessor(cleaner, "robust")
    estimator = ExtraTreesRegressor(
        n_estimators=350, min_samples_leaf=2, max_features=0.9,
        random_state=42, n_jobs=-1
    )
    pipe = Pipeline([("prep", prep), ("model", estimator)])
    pipe.fit(X, y)
    return {"pipeline": pipe, "feature_columns": list(X.columns)}


def predict_gridvolt(model, X_test: pd.DataFrame) -> np.ndarray:
    X = pd.DataFrame(X_test).drop(columns=list(ID_COLS), errors="ignore").copy()
    preds = model["pipeline"].predict(X)
    return np.asarray(preds, dtype=float).reshape(-1)


# ------------------------------ PayShield ------------------------------

def train_payshield(X_train: pd.DataFrame, y_train: pd.Series):
    X = pd.DataFrame(X_train).drop(columns=list(ID_COLS), errors="ignore").copy()
    y = _clean_target(y_train)
    valid = y.isin([0, 1])
    X, y = X.loc[valid], y.loc[valid].astype(int)
    if y.nunique() < 2:
        raise ValueError("PayShield training data must contain both risk classes.")

    cleaner = FrameCleaner(PAY_NUM, PAY_CAT, "pay")
    prep = _preprocessor(cleaner, "robust")
    estimator = ExtraTreesClassifier(
        n_estimators=450, min_samples_leaf=2, max_features=0.9,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    pipe = Pipeline([("prep", prep), ("model", estimator)])

    # Select an F1-oriented threshold using an internal stratified holdout.
    # The final estimator is then refit on all available valid training rows.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    pipe.fit(X_fit, y_fit)
    probs = pipe.predict_proba(X_val)[:, 1]
    thresholds = np.arange(0.15, 0.61, 0.025)
    scores = [f1_score(y_val, (probs >= t).astype(int), zero_division=0) for t in thresholds]
    best_threshold = float(thresholds[int(np.argmax(scores))])
    pipe.fit(X, y)
    return {"pipeline": pipe, "threshold": best_threshold, "feature_columns": list(X.columns)}


def predict_payshield(model, X_test: pd.DataFrame) -> np.ndarray:
    X = pd.DataFrame(X_test).drop(columns=list(ID_COLS), errors="ignore").copy()
    probs = model["pipeline"].predict_proba(X)[:, 1]
    return (probs >= model.get("threshold", 0.5)).astype(int).reshape(-1)


# ------------------------------ ShopSphere ------------------------------

def train_shopsphere(X_train: pd.DataFrame):
    X = pd.DataFrame(X_train).drop(columns=list(ID_COLS), errors="ignore").copy()
    cleaner = FrameCleaner(SHOP_NUM, SHOP_CAT, "shop")
    prep = _preprocessor(cleaner, "standard")
    # KMeans is trained only on X_train. Test records are assigned to learned
    # centroids by Pipeline.predict; the clustering model is never refit.
    pipe = Pipeline([
        ("prep", prep),
        ("cluster", KMeans(n_clusters=5, n_init=25, random_state=42))
    ])
    pipe.fit(X)
    return {"pipeline": pipe, "feature_columns": list(X.columns)}


def predict_shopsphere(model, X_test: pd.DataFrame) -> np.ndarray:
    X = pd.DataFrame(X_test).drop(columns=list(ID_COLS), errors="ignore").copy()
    labels = model["pipeline"].predict(X)
    return np.asarray(labels, dtype=int).reshape(-1)