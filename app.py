"""YESBROKER property intelligence app."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import gettempdir
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

from train_model import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    prepare_property_data,
    train_model,
)


PROJECT_DIR = Path(__file__).resolve().parent
ASSET_DIR = PROJECT_DIR / "assets"
MODEL_PATH = Path(
    os.getenv(
        "YESBROKER_MODEL_PATH",
        str(PROJECT_DIR / "yesbroker_house_price_model.joblib"),
    )
)
DATA_PATH = PROJECT_DIR / "House Price.csv"
HERO_PATH = ASSET_DIR / "yesbroker_hero.png"
YESBROKER_MARK_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64" fill="none">
  <rect width="64" height="64" rx="18" fill="#EAF7F2"/>
  <path d="M12.5 30.2 32 13.8l19.5 16.4V51H37.3V37.7H26.7V51H12.5V30.2Z" stroke="#087A74" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="m39.6 22.2 4.4 4.2 8.8-9.2" stroke="#8DDF55" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""
HERO_IMAGE_URL = (
    "https://images.unsplash.com/photo-1777196335543-40efd9aee63f"
    "?auto=format&fit=crop&w=1800&q=85"
)
HERO_IMAGE_PAGE_URL = (
    "https://unsplash.com/photos/modern-house-nestled-among-lush-green-trees-and-plants-2dJLtlNVDwk"
)

NAV_ITEMS = ["Home", "Predict price", "Explore homes", "Market insights", "About"]
AREA_MIN, AREA_MAX = 200, 12_000

st.set_page_config(
    page_title="YESBROKER | Property intelligence",
    page_icon=":material/real_estate_agent:",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading or preparing the property model…")
def load_model_bundle(path: str, data_path: str) -> dict[str, Any]:
    """Load the committed model, or rebuild it if Cloud omitted the artifact."""
    model_file = Path(path)
    dataset_file = Path(data_path)
    load_error: Exception | None = None

    if model_file.is_file():
        try:
            return joblib.load(model_file)
        except Exception as exc:
            # A missing, incomplete, or version-incompatible pickle can be
            # rebuilt from the source CSV below.
            load_error = exc

    if not dataset_file.is_file():
        raise FileNotFoundError(
            "YESBROKER needs House Price.csv to rebuild its model. Include "
            "House Price.csv and train_model.py in the deployed repository."
        ) from load_error

    fallback_model = Path(gettempdir()) / "yesbroker_house_price_model.joblib"
    return train_model(data_path=dataset_file, model_path=fallback_model)


@st.cache_data(ttl=86_400, max_entries=1, show_spinner=False)
def load_hero_image(url: str, fallback_path: str) -> tuple[bytes | None, bool]:
    """Fetch the hero from its public URL, falling back to the bundled image."""
    try:
        response = requests.get(url, timeout=(3, 8))
        response.raise_for_status()
        if not response.headers.get("content-type", "").lower().startswith("image/"):
            raise requests.RequestException("The hero URL did not return an image.")
        return response.content, True
    except requests.RequestException:
        local_image = Path(fallback_path)
        if local_image.is_file():
            return local_image.read_bytes(), False
        return None, False


@st.cache_data(show_spinner=False)
def load_training_data(path: str) -> pd.DataFrame:
    return prepare_property_data(pd.read_csv(path))


def format_lacs(value: float) -> str:
    """Format a target value (INR lakhs) for Indian property users."""
    if not np.isfinite(value):
        return "Not available"
    if value >= 100:
        return f"₹{value / 100:,.2f} Cr"
    return f"₹{value:,.1f} L"


def location_label(city: str, city_stats: dict[str, dict[str, Any]]) -> str:
    listings = city_stats.get(city, {}).get("listings", 0)
    return f"{city}  ·  {listings:,} dataset listings"


def clear_prediction() -> None:
    st.session_state.pop("prediction_result", None)
    st.session_state.pop("prediction_input", None)


def navigate_to(page_name: str) -> None:
    st.session_state["nav"] = page_name


def sync_location_coordinates(
    city_stats: dict[str, dict[str, Any]],
) -> None:
    city = st.session_state.get("location_city")
    stats = city_stats.get(city)
    if stats:
        st.session_state["latitude_input"] = round(stats["latitude"], 5)
        st.session_state["longitude_input"] = round(stats["longitude"], 5)
    clear_prediction()


def initialize_property_inputs(metadata: dict[str, Any]) -> None:
    city_stats = metadata["city_stats"]
    cities = metadata["cities"]
    default_city = "Bengaluru" if "Bengaluru" in cities else cities[0]
    if st.session_state.get("location_city") not in cities:
        st.session_state["location_city"] = default_city
    city = st.session_state["location_city"]
    stats = city_stats[city]
    st.session_state.setdefault("latitude_input", round(stats["latitude"], 5))
    st.session_state.setdefault("longitude_input", round(stats["longitude"], 5))


def build_feature_row(values: dict[str, Any]) -> pd.DataFrame:
    under_construction = int(values["construction_status"] == "Under construction")
    feature_values = {
        "POSTED_BY": values["posted_by"],
        "BHK_OR_RK": values["property_type"],
        "CITY": values["city"],
        "UNDER_CONSTRUCTION": under_construction,
        "RERA": int(values["rera"] == "Yes"),
        "READY_TO_MOVE": int(not under_construction),
        "RESALE": int(values["resale"] == "Yes"),
        "BHK_NO.": int(values["bedrooms"]),
        "SQUARE_FT": float(values["area_sqft"]),
        "LATITUDE": float(values["latitude"]),
        "LONGITUDE": float(values["longitude"]),
    }
    return pd.DataFrame([feature_values], columns=FEATURE_COLUMNS)


def predict_value(
    model: Any,
    metadata: dict[str, Any],
    values: dict[str, Any],
) -> dict[str, float]:
    features = build_feature_row(values)
    predicted_log = float(model.predict(features)[0])
    lower_shift, upper_shift = metadata["log_residual_interval_80"]
    estimate = max(0.0, float(np.expm1(predicted_log)))
    lower = max(0.0, float(np.expm1(predicted_log + lower_shift)))
    upper = max(estimate, float(np.expm1(predicted_log + upper_shift)))
    return {"estimate_lacs": estimate, "lower_lacs": lower, "upper_lacs": upper}


def predict_rows(model: Any, rows: list[dict[str, Any]]) -> np.ndarray:
    features = pd.concat(
        [build_feature_row(row) for row in rows],
        ignore_index=True,
    )
    return np.asarray(model.predict(features), dtype=float)


def prediction_scenarios(
    model: Any,
    values: dict[str, Any],
    estimate_lacs: float,
) -> pd.DataFrame:
    alternatives: list[tuple[str, dict[str, Any]]] = []

    more_area = dict(values)
    more_area["area_sqft"] = min(AREA_MAX, round(values["area_sqft"] * 1.10))
    if more_area["area_sqft"] != values["area_sqft"]:
        alternatives.append(("Area +10%", more_area))

    bedroom_change = dict(values)
    if int(values["bedrooms"]) < 6:
        bedroom_change["bedrooms"] = int(values["bedrooms"]) + 1
        bedroom_label = "One more bedroom"
    else:
        bedroom_change["bedrooms"] = int(values["bedrooms"]) - 1
        bedroom_label = "One fewer bedroom"
    alternatives.append((bedroom_label, bedroom_change))

    rera_change = dict(values)
    rera_change["rera"] = "No" if values["rera"] == "Yes" else "Yes"
    alternatives.append((f"RERA → {rera_change['rera']}", rera_change))

    status_change = dict(values)
    status_change["construction_status"] = (
        "Ready to move"
        if values["construction_status"] == "Under construction"
        else "Under construction"
    )
    alternatives.append((f"Status → {status_change['construction_status']}", status_change))

    log_predictions = predict_rows(model, [row for _, row in alternatives])
    records = [
        {
            "scenario": "Current selection",
            "change_lacs": 0.0,
            "estimate_lacs": estimate_lacs,
        }
    ]
    for (label, _), predicted_log in zip(alternatives, log_predictions):
        estimate = max(0.0, float(np.expm1(predicted_log)))
        records.append(
            {
                "scenario": label,
                "change_lacs": estimate - estimate_lacs,
                "estimate_lacs": estimate,
            }
        )
    return pd.DataFrame(records)


def area_sensitivity(
    model: Any,
    metadata: dict[str, Any],
    values: dict[str, Any],
) -> pd.DataFrame:
    current_area = float(values["area_sqft"])
    low_area = max(AREA_MIN, current_area * 0.60)
    high_area = min(AREA_MAX, current_area * 1.40)
    areas = np.unique(np.linspace(low_area, high_area, 9).round(0)).astype(int)
    rows: list[dict[str, Any]] = []
    for area in areas:
        row = dict(values)
        row["area_sqft"] = int(area)
        rows.append(row)

    log_values = predict_rows(model, rows)
    lower_shift, upper_shift = metadata["log_residual_interval_80"]
    estimates = np.maximum(0, np.expm1(log_values))
    lowers = np.maximum(0, np.expm1(log_values + lower_shift))
    uppers = np.maximum(estimates, np.expm1(log_values + upper_shift))
    return pd.DataFrame(
        {
            "area_sqft": areas,
            "estimate_lacs": estimates,
            "lower_lacs": lowers,
            "band_lacs": uppers - lowers,
        }
    )


def profile_percentile(series: pd.Series, value: float) -> float:
    return float(np.clip((series <= value).mean() * 100, 0, 100))


def comparable_properties(
    data: pd.DataFrame,
    values: dict[str, Any],
) -> pd.DataFrame:
    city_rows = data.loc[data["CITY"] == values["city"]].copy()
    if city_rows.empty:
        return city_rows

    target_area = float(values["area_sqft"])
    area_match = city_rows["SQUARE_FT"].between(target_area * 0.60, target_area * 1.50)
    same_bedrooms = city_rows["BHK_NO."] == int(values["bedrooms"])
    matches = city_rows.loc[area_match & same_bedrooms].copy()
    if len(matches) < 5:
        matches = city_rows.loc[area_match].copy()
    if matches.empty:
        matches = city_rows

    matches["distance"] = (
        np.abs(np.log(matches["SQUARE_FT"].clip(lower=1) / target_area))
        + 0.20 * np.abs(matches["BHK_NO."] - int(values["bedrooms"]))
    )
    return matches.sort_values("distance").head(8)


def render_property_estimator(metadata: dict[str, Any], model: Any) -> None:
    city_stats = metadata["city_stats"]
    city_options = metadata["cities"]
    with st.container(border=True):
        st.subheader("Start your property estimate", icon=":material/real_estate_agent:")
        st.caption("Choose values present in the training data. Location coordinates start at the selected label’s median.")

        posted_options = metadata["posted_by_options"]
        property_options = metadata["property_type_options"]
        bedrooms_options = metadata["bhk_options"]
        row_one = st.columns(4, vertical_alignment="bottom")
        with row_one[0]:
            posted_by = st.selectbox(
                "Posted by",
                options=posted_options,
                index=posted_options.index("Owner") if "Owner" in posted_options else 0,
                key="posted_by",
                on_change=clear_prediction,
            )
        with row_one[1]:
            bedrooms = st.selectbox(
                "Bedrooms (BHK)",
                options=bedrooms_options,
                index=bedrooms_options.index(2) if 2 in bedrooms_options else 0,
                key="bedrooms",
                on_change=clear_prediction,
            )
        with row_one[2]:
            property_type = st.selectbox(
                "Property type",
                options=property_options,
                index=property_options.index("BHK") if "BHK" in property_options else 0,
                key="property_type",
                on_change=clear_prediction,
            )
        with row_one[3]:
            area_sqft = st.number_input(
                "Area (sq ft)",
                min_value=AREA_MIN,
                max_value=AREA_MAX,
                value=1_250,
                step=25,
                key="area_sqft",
                on_change=clear_prediction,
            )

        row_two = st.columns(4, vertical_alignment="bottom")
        with row_two[0]:
            construction_status = st.selectbox(
                "Construction status",
                options=["Ready to move", "Under construction"],
                key="construction_status",
                on_change=clear_prediction,
            )
        with row_two[1]:
            rera = st.selectbox(
                "RERA registered",
                options=["Yes", "No"],
                key="rera",
                on_change=clear_prediction,
            )
        with row_two[2]:
            resale = st.selectbox(
                "Resale property",
                options=["No", "Yes"],
                key="resale",
                on_change=clear_prediction,
            )
        with row_two[3]:
            city = st.selectbox(
                "Location area",
                options=city_options,
                format_func=lambda value: location_label(value, city_stats),
                key="location_city",
                on_change=sync_location_coordinates,
                args=(city_stats,),
            )

        row_three = st.columns([1, 1, 1.5, 1.4], vertical_alignment="bottom")
        with row_three[0]:
            latitude = st.number_input(
                "Latitude",
                min_value=metadata["latitude_range"][0],
                max_value=metadata["latitude_range"][1],
                step=0.0001,
                format="%.5f",
                key="latitude_input",
                on_change=clear_prediction,
            )
        with row_three[1]:
            longitude = st.number_input(
                "Longitude",
                min_value=metadata["longitude_range"][0],
                max_value=metadata["longitude_range"][1],
                step=0.0001,
                format="%.5f",
                key="longitude_input",
                on_change=clear_prediction,
            )
        with row_three[2]:
            st.caption("The dataset provides locality labels, not verified street-level geocodes.")
        with row_three[3]:
            submitted = st.button(
                "Predict property price",
                icon=":material/arrow_forward:",
                type="primary",
                width="stretch",
                key="predict_property_price",
            )

        if submitted:
            values = {
                "posted_by": posted_by,
                "bedrooms": int(bedrooms),
                "property_type": property_type,
                "area_sqft": int(area_sqft),
                "construction_status": construction_status,
                "rera": rera,
                "resale": resale,
                "city": city,
                "latitude": float(latitude),
                "longitude": float(longitude),
            }
            try:
                result = predict_value(model, metadata, values)
            except (ValueError, FloatingPointError) as exc:
                st.error(f"The estimate could not be calculated: {exc}", icon=":material/error:")
            else:
                st.session_state["prediction_input"] = values
                st.session_state["prediction_result"] = result


def render_estimate_results(
    data: pd.DataFrame,
    model: Any,
    metadata: dict[str, Any],
) -> None:
    result = st.session_state.get("prediction_result")
    values = st.session_state.get("prediction_input")
    if not result or not values:
        return

    st.space("medium")
    st.header("Your property estimate", icon=":material/insights:")
    metric_columns = st.columns(3)
    metric_columns[0].metric(
        "Estimated value",
        format_lacs(result["estimate_lacs"]),
        icon=":material/payments:",
        border=True,
    )
    metric_columns[1].metric(
        "Indicative range",
        f"{format_lacs(result['lower_lacs'])} – {format_lacs(result['upper_lacs'])}",
        icon=":material/straighten:",
        border=True,
    )
    metric_columns[2].metric(
        "Selected location",
        values["city"],
        icon=":material/location_on:",
        border=True,
    )
    st.caption(
        "The range uses the held-out model’s 10th–90th percentile log residuals. "
        "It describes historical model error, not a guaranteed sale price."
    )

    chart_columns = st.columns(2)
    sensitivity = area_sensitivity(model, metadata, values)
    with chart_columns[0].container(border=True, height="stretch"):
        st.subheader("Area and estimated value")
        st.caption("The curve and shaded range update from the trained model.")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "compact"},
                "grid": {"left": 28, "right": 18, "top": 18, "bottom": 28, "containLabel": True},
                "dataset": {"source": sensitivity},
                "xAxis": {
                    "type": "value",
                    "name": "Area (sq ft)",
                    "min": int(sensitivity["area_sqft"].min()),
                    "max": int(sensitivity["area_sqft"].max()),
                },
                "yAxis": {"type": "value", "name": "Value (₹ L)"},
                "series": [
                    {
                        "type": "line",
                        "name": "Historical error range",
                        "stack": "estimate_band",
                        "stackStrategy": "all",
                        "showSymbol": False,
                        "silent": True,
                        "tooltip": {"show": False},
                        "lineStyle": {"width": 0},
                        "areaStyle": {"opacity": 0},
                        "encode": {"x": "area_sqft", "y": "lower_lacs"},
                    },
                    {
                        "type": "line",
                        "name": "Historical error range",
                        "stack": "estimate_band",
                        "stackStrategy": "all",
                        "showSymbol": False,
                        "silent": True,
                        "tooltip": {"show": False},
                        "lineStyle": {"width": 0},
                        "areaStyle": {"opacity": 0.16},
                        "encode": {"x": "area_sqft", "y": "band_lacs"},
                    },
                    {
                        "type": "line",
                        "name": "Model estimate",
                        "smooth": 0.25,
                        "symbolSize": 7,
                        "lineStyle": {"width": 3},
                        "encode": {
                            "x": "area_sqft",
                            "y": "estimate_lacs",
                            "tooltip": ["area_sqft", "estimate_lacs"],
                        },
                    },
                ],
            },
            height=330,
            alt="Estimated property value rises across floor-area scenarios with a shaded historical model-error range",
        )

    scenarios = prediction_scenarios(model, values, result["estimate_lacs"])
    with chart_columns[1].container(border=True, height="stretch"):
        st.subheader("Explore alternate scenarios")
        st.caption("Modelled differences from your selection; these are not causal effects.")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "compact"},
                "grid": {"left": 130, "right": 20, "top": 18, "bottom": 28, "containLabel": True},
                "dataset": {"source": scenarios},
                "xAxis": {"type": "value", "name": "Change (₹ L)"},
                "yAxis": {"type": "category", "inverse": True},
                "series": [
                    {
                        "type": "bar",
                        "name": "Modelled change",
                        "encode": {
                            "x": "change_lacs",
                            "y": "scenario",
                            "tooltip": ["scenario", "change_lacs", "estimate_lacs"],
                        },
                        "label": {
                            "show": True,
                            "position": "right",
                            "formatter": "{c}",
                        },
                        "markLine": {
                            "symbol": ["none", "none"],
                            "data": [{"xAxis": 0}],
                        },
                    }
                ],
            },
            height=330,
            alt="Modelled estimate changes when area, bedroom count, RERA status or construction status changes",
        )

    city_stats = metadata["city_stats"]
    median_prices = pd.Series(
        [stats["median_price_lacs"] for stats in city_stats.values()],
        dtype=float,
    )
    locality_value = city_stats.get(values["city"], {}).get("median_price_lacs", 0.0)
    profile_values = [
        profile_percentile(data["SQUARE_FT"], float(values["area_sqft"])),
        profile_percentile(data["BHK_NO."], float(values["bedrooms"])),
        profile_percentile(median_prices, float(locality_value)),
        100.0 if values["rera"] == "Yes" else 0.0,
        100.0 if values["construction_status"] == "Ready to move" else 0.0,
    ]
    with st.container(border=True):
        st.subheader("Property signal profile")
        st.caption("Area, bedrooms and location are percentiles within the cleaned training set; status indicators are 0 or 100.")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "item"},
                "radar": {
                    "indicator": [
                        {"name": "Area", "max": 100},
                        {"name": "Bedrooms", "max": 100},
                        {"name": "Location median", "max": 100},
                        {"name": "RERA", "max": 100},
                        {"name": "Ready to move", "max": 100},
                    ],
                    "splitNumber": 4,
                    "shape": "circle",
                },
                "series": [
                    {
                        "type": "radar",
                        "data": [{"name": "Selected home", "value": profile_values}],
                        "areaStyle": {"opacity": 0.18},
                        "lineStyle": {"width": 2},
                        "symbolSize": 5,
                    }
                ],
            },
            height=330,
            alt="Selected home's area, bedroom count, location median, RERA and move-in status compared with training data",
        )

    matches = comparable_properties(data, values)
    if not matches.empty:
        st.subheader("Comparable dataset listings", icon=":material/compare_arrows:")
        st.caption(f"Closest available examples for {values['city']} in the training dataset. Listing dates are not available.")
        view = matches[["ADDRESS", "BHK_NO.", "SQUARE_FT", TARGET_COLUMN, "PRICE_PER_SQFT"]].copy()
        view.columns = ["Address label", "Bedrooms", "Area (sq ft)", "Asking price", "Price per sq ft"]
        view["Bedrooms"] = view["Bedrooms"].astype(int)
        view["Area (sq ft)"] = view["Area (sq ft)"].round(0).astype(int)
        view["Asking price"] = view["Asking price"].map(format_lacs)
        view["Price per sq ft"] = view["Price per sq ft"].map(lambda amount: f"₹{amount:,.0f}")
        st.dataframe(
            view,
            hide_index=True,
            height=330,
            alt="Closest recorded property listings by location, bedroom count and floor area",
        )


def market_overview_chart(data: pd.DataFrame) -> pd.DataFrame:
    summary = (
        data.groupby("CITY", as_index=False)
        .agg(
            listings=(TARGET_COLUMN, "size"),
            median_price_lacs=(TARGET_COLUMN, "median"),
            median_price_per_sqft=("PRICE_PER_SQFT", "median"),
        )
    )
    return summary.loc[summary["listings"] >= 50].nlargest(12, "listings")


def render_market_insights(data: pd.DataFrame, metadata: dict[str, Any]) -> None:
    st.title("Market insights", icon=":material/insights:", anchor=False)
    st.write("Compare the undated source listings by location, size and bedroom count.")
    city_stats = metadata["city_stats"]
    selected_city = st.selectbox(
        "Select a location label",
        options=metadata["cities"],
        format_func=lambda value: location_label(value, city_stats),
        key="insights_city",
    )
    local = data.loc[data["CITY"] == selected_city]
    if local.empty:
        st.info("There are no cleaned listings for this location.")
        return

    metrics = st.columns(4)
    metrics[0].metric("Dataset listings", f"{len(local):,}", border=True)
    metrics[1].metric("Median asking price", format_lacs(float(local[TARGET_COLUMN].median())), border=True)
    metrics[2].metric("Median area", f"{local['SQUARE_FT'].median():,.0f} sq ft", border=True)
    metrics[3].metric("Median price per sq ft", f"₹{local['PRICE_PER_SQFT'].median():,.0f}", border=True)

    by_bedrooms = (
        local.groupby("BHK_NO.", as_index=False)
        .agg(listings=(TARGET_COLUMN, "size"), median_price_lacs=(TARGET_COLUMN, "median"))
        .sort_values("BHK_NO.")
    )
    by_bedrooms["bedrooms_label"] = by_bedrooms["BHK_NO."].astype(int).astype(str)
    top_locations = market_overview_chart(data)
    chart_columns = st.columns(2)
    with chart_columns[0].container(border=True, height="stretch"):
        st.subheader("Typical price by bedroom count")
        st.caption(f"Median observed asking price for {selected_city}.")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "compact"},
                "grid": {"left": 18, "right": 18, "top": 22, "bottom": 30, "containLabel": True},
                "dataset": {"source": by_bedrooms},
                "xAxis": {"type": "category", "name": "Bedrooms", "axisLabel": {"formatter": "{value} BHK"}},
                "yAxis": {"type": "value", "name": "Median asking price (₹ L)"},
                "series": [
                    {
                        "type": "bar",
                        "name": "Median price",
                        "encode": {"x": "bedrooms_label", "y": "median_price_lacs", "tooltip": ["listings", "median_price_lacs"]},
                        "label": {"show": True, "position": "top", "formatter": "{c}"},
                    }
                ],
            },
            height=340,
            alt=f"Median asking price by bedroom count in {selected_city}",
        )

    with chart_columns[1].container(border=True, height="stretch"):
        st.subheader("Listings by location")
        st.caption("The 12 most represented location labels in the cleaned data.")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "compact"},
                "grid": {"left": 8, "right": 20, "top": 12, "bottom": 20, "containLabel": True},
                "dataset": {"source": top_locations},
                "xAxis": {"type": "value", "name": "Listings"},
                "yAxis": {"type": "category", "inverse": True},
                "series": [
                    {
                        "type": "bar",
                        "name": "Dataset listings",
                        "encode": {"x": "listings", "y": "CITY", "tooltip": ["CITY", "listings", "median_price_lacs"]},
                        "label": {"show": True, "position": "right", "formatter": "{c}"},
                    }
                ],
            },
            height=340,
            alt="Dataset listing counts for the 12 most represented location labels",
        )

    chart_rows = local.sample(min(len(local), 900), random_state=42)
    with st.container(border=True):
        st.subheader("Area and asking price")
        st.caption("Each point is one cleaned source listing; values are not time-series data.")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "item", "valueFormatter": "compact"},
                "grid": {"left": 20, "right": 20, "top": 16, "bottom": 28, "containLabel": True},
                "dataset": {"source": chart_rows[["SQUARE_FT", TARGET_COLUMN, "ADDRESS"]]},
                "xAxis": {"type": "value", "name": "Area (sq ft)"},
                "yAxis": {"type": "value", "name": "Asking price (₹ L)"},
                "series": [
                    {
                        "type": "scatter",
                        "name": "Source listing",
                        "symbolSize": 9,
                        "encode": {"x": "SQUARE_FT", "y": TARGET_COLUMN, "tooltip": ["ADDRESS", "SQUARE_FT", TARGET_COLUMN]},
                        "itemStyle": {"opacity": 0.62},
                    }
                ],
            },
            height=390,
            alt=f"Cleaned asking prices plotted against floor area for {selected_city}",
        )
    st.caption("The CSV has no listing dates, so YESBROKER shows static dataset comparisons rather than live market trends.")


def render_explore_homes(data: pd.DataFrame, metadata: dict[str, Any]) -> None:
    st.title("Explore homes", icon=":material/travel_explore:", anchor=False)
    st.write("Browse a filtered sample of the property records used to train the estimator.")
    city_stats = metadata["city_stats"]
    filters = st.columns([1.4, 1, 2], vertical_alignment="bottom")
    with filters[0]:
        city = st.selectbox(
            "Location label",
            options=metadata["cities"],
            format_func=lambda value: location_label(value, city_stats),
            key="explore_city",
        )
    with filters[1]:
        bedrooms = st.selectbox(
            "Bedrooms",
            options=["Any"] + metadata["bhk_options"],
            key="explore_bedrooms",
        )
    with filters[2]:
        area_range = st.slider(
            "Floor area (sq ft)",
            min_value=AREA_MIN,
            max_value=AREA_MAX,
            value=(300, 4_000),
            step=100,
            key="explore_area_range",
        )

    filtered = data.loc[
        (data["CITY"] == city)
        & data["SQUARE_FT"].between(area_range[0], area_range[1])
    ].copy()
    if bedrooms != "Any":
        filtered = filtered.loc[filtered["BHK_NO."] == int(bedrooms)]
    if filtered.empty:
        st.info("No records match these filters. Widen the area range or choose another location.")
        return

    summary = st.columns(3)
    summary[0].metric("Matching listings", f"{len(filtered):,}", border=True)
    summary[1].metric("Median asking price", format_lacs(float(filtered[TARGET_COLUMN].median())), border=True)
    summary[2].metric("Median area", f"{filtered['SQUARE_FT'].median():,.0f} sq ft", border=True)

    chart_rows = filtered.sample(min(len(filtered), 1_200), random_state=42)
    chart_rows = chart_rows.rename(
        columns={"LATITUDE": "latitude", "LONGITUDE": "longitude", "CITY": "location_label"}
    )
    with st.container(border=True):
        st.subheader("Location footprint")
        st.caption("Coordinates are normalized from the source dataset; each point is a listing record.")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "item", "valueFormatter": "compact"},
                "grid": {"left": 25, "right": 20, "top": 20, "bottom": 30, "containLabel": True},
                "dataset": {"source": chart_rows[["latitude", "longitude", "location_label", TARGET_COLUMN]]},
                "xAxis": {"type": "value", "name": "Longitude", "scale": True},
                "yAxis": {"type": "value", "name": "Latitude", "scale": True},
                "series": [
                    {
                        "type": "scatter",
                        "name": "Property record",
                        "symbolSize": 10,
                        "encode": {"x": "longitude", "y": "latitude", "tooltip": ["location_label", TARGET_COLUMN]},
                        "itemStyle": {"opacity": 0.58},
                    }
                ],
            },
            height=400,
            alt=f"Coordinates of filtered property records labelled {city}",
        )

    st.subheader("Sample listings")
    records = filtered.sort_values("SQUARE_FT").head(12)[
        ["ADDRESS", "CITY", "POSTED_BY", "BHK_NO.", "SQUARE_FT", TARGET_COLUMN, "PRICE_PER_SQFT"]
    ].copy()
    records.columns = [
        "Address label",
        "Location label",
        "Posted by",
        "Bedrooms",
        "Area (sq ft)",
        "Asking price",
        "Price per sq ft",
    ]
    records["Bedrooms"] = records["Bedrooms"].astype(int)
    records["Area (sq ft)"] = records["Area (sq ft)"].round(0).astype(int)
    records["Asking price"] = records["Asking price"].map(format_lacs)
    records["Price per sq ft"] = records["Price per sq ft"].map(lambda amount: f"₹{amount:,.0f}")
    st.dataframe(
        records,
        hide_index=True,
        alt="Sample property records matching the selected location, bedroom and area filters",
    )


def render_about(metadata: dict[str, Any]) -> None:
    validation = metadata["validation"]
    st.title("About YESBROKER", icon=":material/info:", anchor=False)
    st.write(
        "YESBROKER is a data-led property estimator built from the House Price India dataset. "
        "It uses property type, room count, floor area, location label, coordinates, listing source, "
        "construction status and registration/resale flags."
    )
    metric_row = st.columns(4)
    metric_row[0].metric("Source records", f"{metadata['raw_rows']:,}", border=True)
    metric_row[1].metric("Training records", f"{metadata['training_rows']:,}", border=True)
    metric_row[2].metric("Location labels", f"{metadata['location_label_count']:,}", border=True)
    metric_row[3].metric("Supported location options", f"{len(metadata['cities']):,}", border=True)

    st.subheader("How an estimate is produced")
    st.mermaid_chart(
        """
        flowchart LR
            A[Property details] --> B[Data quality filters]
            B --> C[Imputation and feature encoding]
            C --> D[Extra Trees model]
            D --> E[INR lakh estimate]
            D --> F[Historical error range]
        """,
        alt="Property details pass through data checks and feature encoding into the Extra Trees model, which returns an estimate and historical error range",
    )

    st.subheader("Held-out validation")
    validation_columns = st.columns(3)
    validation_columns[0].metric("Mean absolute error", format_lacs(validation["mae_lacs"]), border=True)
    validation_columns[1].metric("Root mean squared error", format_lacs(validation["rmse_lacs"]), border=True)
    validation_columns[2].metric("R² on log price", f"{validation['r2_log']:.3f}", border=True)
    st.caption(f"Validation used {validation['validation_rows']:,} records held out from model fitting.")

    st.subheader("Data notes")
    st.markdown(
        "- The target is listed in **Indian lakh rupees**.\n"
        "- The source contains no listing date, so charts describe a static dataset, not current market movement.\n"
        "- The coordinate columns in the CSV are reversed; YESBROKER normalizes them before training and display.\n"
        "- Location labels are parsed from the final comma-separated address fragment and are not independently geocoded.\n"
        "- Implausible coordinates, area, bedroom counts, prices, and price-per-square-foot values are excluded."
    )
    st.caption(metadata["data_note"])
    st.warning(
        "Use the estimate as an initial research aid. It is not a bank valuation, an appraisal, or a promise of a sale price.",
        icon=":material/warning:",
    )


bundle = load_model_bundle(str(MODEL_PATH), str(DATA_PATH))
model = bundle["model"]
metadata = bundle["metadata"]
data = load_training_data(str(DATA_PATH))
initialize_property_inputs(metadata)

if "nav" not in st.session_state or st.session_state["nav"] not in NAV_ITEMS:
    st.session_state["nav"] = "Home"

header_brand, header_navigation, header_action = st.columns(
    [1.35, 4.1, 1.2],
    vertical_alignment="center",
)
with header_brand.container(horizontal=True, vertical_alignment="center", gap="small"):
    st.image(YESBROKER_MARK_SVG, width=38, alt="YESBROKER home and location mark")
    st.markdown("### YESBROKER")
with header_navigation:
    st.segmented_control(
        "Main navigation",
        options=NAV_ITEMS,
        key="nav",
        required=True,
        label_visibility="collapsed",
        width="stretch",
    )
with header_action:
    st.button(
        "Get started",
        icon=":material/arrow_forward:",
        type="primary",
        width="stretch",
        key="header_get_started",
        on_click=navigate_to,
        args=("Predict price",),
    )

st.space("small")
current_page = st.session_state["nav"]

if current_page == "Home":
    hero_copy, hero_visual = st.columns([0.92, 1.08], gap="large", vertical_alignment="center")
    with hero_copy:
        st.badge("AI-powered property intelligence", icon=":material/auto_awesome:", color="green")
        st.title("Know what a home is really worth.", anchor=False)
        st.write("Estimate property value with location signals and machine learning trained on Indian property listings.")
        action_columns = st.columns(2)
        with action_columns[0]:
            st.button(
                "Predict a price",
                icon=":material/arrow_forward:",
                type="primary",
                width="stretch",
                key="hero_predict",
                on_click=navigate_to,
                args=("Predict price",),
            )
        with action_columns[1]:
            st.button(
                "Explore homes",
                icon=":material/apartment:",
                width="stretch",
                key="hero_explore",
                on_click=navigate_to,
                args=("Explore homes",),
            )
        st.caption("Location-aware estimates · Explainable comparisons · India-focused dataset")
    with hero_visual.container(border=True):
        hero_image, is_remote_image = load_hero_image(HERO_IMAGE_URL, str(HERO_PATH))
        if hero_image is not None:
            st.image(
                hero_image,
                width="stretch",
                alt="Contemporary home surrounded by lush green trees and plants",
            )
            if is_remote_image:
                st.caption(f"[Photo by J. Hyun Park on Unsplash]({HERO_IMAGE_PAGE_URL})")
        else:
            st.info("The property image is temporarily unavailable. The estimator is still ready to use.")

    metric_cards = st.columns(3)
    metric_cards[0].metric("Clean training listings", f"{metadata['training_rows']:,}", border=True)
    metric_cards[1].metric("Supported location labels", f"{len(metadata['cities']):,}", border=True)
    metric_cards[2].metric("Model validation MAE", format_lacs(metadata["validation"]["mae_lacs"]), border=True)

    render_property_estimator(metadata, model)
    render_estimate_results(data, model, metadata)

    feature_columns = st.columns(3)
    feature_columns[0].markdown("**:material/memory: AI price estimation**\n\nExtra Trees model trained on cleaned property records.")
    feature_columns[1].markdown("**:material/location_on: Locality insights**\n\nCompare location labels, area and bedroom patterns.")
    feature_columns[2].markdown("**:material/compare_arrows: Property comparisons**\n\nReview similar rows from the source dataset.")

elif current_page == "Predict price":
    st.title("Predict a property price", icon=":material/real_estate_agent:", anchor=False)
    st.write("Enter the property details to get a model estimate and compare nearby dataset examples.")
    render_property_estimator(metadata, model)
    render_estimate_results(data, model, metadata)

elif current_page == "Explore homes":
    render_explore_homes(data, metadata)

elif current_page == "Market insights":
    render_market_insights(data, metadata)

else:
    render_about(metadata)

st.space("large")
with st.container(horizontal=True, vertical_alignment="center"):
    st.markdown("**YESBROKER**  ·  AI property intelligence")
    st.caption("Estimates use an undated training dataset; they are indicative only.")
