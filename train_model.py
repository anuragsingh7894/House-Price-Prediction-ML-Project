"""Train the YESBROKER property price model from the bundled CSV.

Run from the project folder with:
    python train_model.py

The source dataset calls its coordinate columns LONGITUDE and LATITUDE in the
opposite order. This module normalizes them before training and is also used by
app.py so the estimator and the displayed comparable listings share one filter.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "House Price.csv"
MODEL_PATH = PROJECT_DIR / "yesbroker_house_price_model.joblib"

TARGET_COLUMN = "TARGET(PRICE_IN_LACS)"
NUMERIC_FEATURES = ["BHK_NO.", "SQUARE_FT", "LATITUDE", "LONGITUDE"]
BINARY_FEATURES = [
    "UNDER_CONSTRUCTION",
    "RERA",
    "READY_TO_MOVE",
    "RESALE",
]
CATEGORICAL_FEATURES = ["POSTED_BY", "BHK_OR_RK", "CITY"]
FEATURE_COLUMNS = [
    "POSTED_BY",
    "BHK_OR_RK",
    "CITY",
    "UNDER_CONSTRUCTION",
    "RERA",
    "READY_TO_MOVE",
    "RESALE",
    "BHK_NO.",
    "SQUARE_FT",
    "LATITUDE",
    "LONGITUDE",
]


def prepare_property_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize columns and keep plausible, India-based property records."""
    required = {
        "POSTED_BY",
        "UNDER_CONSTRUCTION",
        "RERA",
        "BHK_NO.",
        "BHK_OR_RK",
        "SQUARE_FT",
        "READY_TO_MOVE",
        "RESALE",
        "ADDRESS",
        "LONGITUDE",
        "LATITUDE",
        TARGET_COLUMN,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    data = frame.copy()
    for column in [
        "BHK_NO.",
        "SQUARE_FT",
        "UNDER_CONSTRUCTION",
        "RERA",
        "READY_TO_MOVE",
        "RESALE",
        TARGET_COLUMN,
    ]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # In this CSV the field named LONGITUDE stores latitude and vice versa.
    data["LATITUDE"] = pd.to_numeric(frame["LONGITUDE"], errors="coerce")
    data["LONGITUDE"] = pd.to_numeric(frame["LATITUDE"], errors="coerce")
    data["CITY"] = (
        frame["ADDRESS"]
        .fillna("Unknown")
        .astype(str)
        .str.rsplit(",", n=1)
        .str[-1]
        .str.strip()
        .replace("", "Unknown")
        .replace({"Bangalore": "Bengaluru"})
    )

    price_per_sqft = data[TARGET_COLUMN] * 100_000 / data["SQUARE_FT"]
    plausible = (
        data[TARGET_COLUMN].between(0.25, 5_000)
        & data["SQUARE_FT"].between(180, 20_000)
        & data["BHK_NO."].between(1, 8)
        & data["LATITUDE"].between(6, 38)
        & data["LONGITUDE"].between(68, 98)
        & price_per_sqft.between(500, 100_000)
    )
    data = data.loc[plausible].copy()

    for column in CATEGORICAL_FEATURES:
        data[column] = data[column].fillna("Unknown").astype(str).str.strip()
    for column in BINARY_FEATURES:
        data[column] = data[column].fillna(0).astype(int)

    data["ADDRESS"] = frame.loc[data.index, "ADDRESS"].fillna("Address unavailable")
    data["PRICE_PER_SQFT"] = data[TARGET_COLUMN] * 100_000 / data["SQUARE_FT"]
    return data.reset_index(drop=True)


def build_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "power_scale",
                PowerTransformer(method="yeo-johnson", standardize=True),
            ),
        ]
    )
    binary_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=20,
                    sparse_output=True,
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("binary", binary_pipeline, BINARY_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                ExtraTreesRegressor(
                    n_estimators=180,
                    max_depth=25,
                    min_samples_leaf=4,
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )


def _city_metadata(data: pd.DataFrame) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for city, group in data.groupby("CITY", sort=False):
        if len(group) < 20:
            continue
        stats[str(city)] = {
            "listings": int(len(group)),
            "latitude": float(group["LATITUDE"].median()),
            "longitude": float(group["LONGITUDE"].median()),
            "median_price_lacs": float(group[TARGET_COLUMN].median()),
            "median_area_sqft": float(group["SQUARE_FT"].median()),
        }
    return stats


def train_model(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
) -> dict[str, Any]:
    raw = pd.read_csv(data_path)
    data = prepare_property_data(raw)
    if data.empty:
        raise ValueError("No records remain after the data quality filters.")

    X = data[FEATURE_COLUMNS]
    y_log = np.log1p(data[TARGET_COLUMN].to_numpy(dtype=float))
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y_log, test_size=0.20, random_state=42
    )

    validation_model = build_pipeline()
    validation_model.fit(X_train, y_train)
    valid_log_predictions = validation_model.predict(X_valid)
    valid_predictions = np.clip(np.expm1(valid_log_predictions), 0, None)
    valid_actual = np.expm1(y_valid)
    log_residuals = y_valid - valid_log_predictions

    metrics = {
        "mae_lacs": float(mean_absolute_error(valid_actual, valid_predictions)),
        "rmse_lacs": float(np.sqrt(mean_squared_error(valid_actual, valid_predictions))),
        "r2_log": float(r2_score(y_valid, valid_log_predictions)),
        "validation_rows": int(len(X_valid)),
    }
    residual_interval = [
        float(np.quantile(log_residuals, 0.10)),
        float(np.quantile(log_residuals, 0.90)),
    ]

    final_model = build_pipeline()
    final_model.fit(X, y_log)

    city_stats = _city_metadata(data)
    metadata: dict[str, Any] = {
        "model_name": "Extra Trees regression with log-price target",
        "target_unit": "Indian lakh rupees",
        "feature_columns": FEATURE_COLUMNS,
        "raw_rows": int(len(raw)),
        "training_rows": int(len(data)),
        "filtered_rows": int(len(raw) - len(data)),
        "location_label_count": int(data["CITY"].nunique()),
        "cities": sorted(city_stats, key=lambda name: city_stats[name]["listings"], reverse=True),
        "city_stats": city_stats,
        "posted_by_options": sorted(data["POSTED_BY"].unique().tolist()),
        "property_type_options": sorted(data["BHK_OR_RK"].unique().tolist()),
        "bhk_options": sorted(
            int(value)
            for value in data["BHK_NO."].unique()
            if 1 <= value <= 6
        ),
        "area_range_sqft": [200, 12_000],
        "latitude_range": [6.0, 38.0],
        "longitude_range": [68.0, 98.0],
        "log_residual_interval_80": residual_interval,
        "validation": metrics,
        "data_note": (
            "The dataset has no listing dates. Location labels are parsed from "
            "the final comma-separated part of ADDRESS; they are not geocoded. "
            "Coordinate columns are swapped in the source and are normalized here."
        ),
    }
    bundle = {"model": final_model, "metadata": metadata}
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path, compress=3)

    print(f"Rows used: {len(data):,} / {len(raw):,}")
    print(f"Locations shown in the app: {len(city_stats):,}")
    print(
        "Validation: "
        f"MAE INR {metrics['mae_lacs']:.1f} L | "
        f"RMSE INR {metrics['rmse_lacs']:.1f} L | "
        f"log-target R2 {metrics['r2_log']:.3f}"
    )
    print(f"Saved model bundle: {model_path}")
    return bundle


if __name__ == "__main__":
    train_model()
