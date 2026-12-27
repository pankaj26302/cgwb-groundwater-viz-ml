"""Data loading, cleaning, and feature engineering for CGWB quarterly groundwater data."""

from pathlib import Path
import numpy as np
import pandas as pd


SEASON_MAP = {
    1: "Winter (Jan-Feb)",
    2: "Winter (Jan-Feb)",
    3: "Pre-Monsoon (Mar-May)",
    4: "Pre-Monsoon (Mar-May)",
    5: "Pre-Monsoon (Mar-May)",
    6: "Monsoon (Jun-Sep)",
    7: "Monsoon (Jun-Sep)",
    8: "Monsoon (Jun-Sep)",
    9: "Monsoon (Jun-Sep)",
    10: "Post-Monsoon (Oct-Dec)",
    11: "Post-Monsoon (Oct-Dec)",
    12: "Post-Monsoon (Oct-Dec)",
}


def load_raw_data(data_dir: Path) -> pd.DataFrame:
    """Load and standardize the four CGWB state CSV files."""
    csv_files = sorted(Path(data_dir).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    frames = []
    for file in csv_files:
        df_part = pd.read_csv(file)
        df_part["source_file"] = file.name
        frames.append(df_part)

    raw = pd.concat(frames, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["Data Acquisition Time"], dayfirst=True, errors="coerce")
    raw["water_level"] = pd.to_numeric(
        raw["Groundwater Level Quarterly Manual (meter)"], errors="coerce"
    )
    raw["state"] = raw["State"].astype(str).str.strip()
    raw["district"] = raw["District"].fillna("Unknown").astype(str).str.strip()
    raw["station"] = raw["Station"].fillna("Unknown").astype(str).str.strip()
    raw["lat"] = pd.to_numeric(raw["Latitude"], errors="coerce")
    raw["lon"] = pd.to_numeric(raw["Longitude"], errors="coerce")

    raw["station_id"] = (
        raw["state"]
        + "|"
        + raw["district"]
        + "|"
        + raw["station"]
        + "|"
        + raw["lat"].round(4).astype(str)
        + "|"
        + raw["lon"].round(4).astype(str)
    )
    raw["year"] = raw["date"].dt.year
    raw["month"] = raw["date"].dt.month
    raw["quarter"] = raw["date"].dt.quarter
    raw["year_quarter"] = raw["date"].dt.to_period("Q").astype(str)
    raw["season"] = raw["month"].map(SEASON_MAP)
    return raw


def compute_state_summary(raw: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive summary statistics per state."""
    summary = (
        raw.groupby("state")
        .agg(
            records=("water_level", "count"),
            missing_levels=("water_level", lambda s: s.isna().sum()),
            stations=("station_id", "nunique"),
            districts=("district", "nunique"),
            median_depth_m=("water_level", "median"),
            mean_depth_m=("water_level", "mean"),
            std_depth_m=("water_level", "std"),
            max_depth_m=("water_level", "max"),
            first_date=("date", "min"),
            last_date=("date", "max"),
        )
        .reset_index()
        .sort_values("records", ascending=False)
    )
    return summary


def compute_station_summary(raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate station-level spatial statistics for mapping and exploration."""
    clean = raw.dropna(subset=["date", "water_level", "lat", "lon"]).copy()
    clean = clean.sort_values(["station_id", "date"])

    def _trend(group: pd.DataFrame) -> float:
        if len(group) < 2:
            return np.nan
        return float(group["water_level"].iloc[-1] - group["water_level"].iloc[0])

    station_df = (
        clean.groupby(["station_id", "state", "district", "station"], as_index=False)
        .agg(
            lat=("lat", "median"),
            lon=("lon", "median"),
            n_obs=("water_level", "count"),
            median_depth=("water_level", "median"),
            mean_depth=("water_level", "mean"),
            min_depth=("water_level", "min"),
            max_depth=("water_level", "max"),
            std_depth=("water_level", "std"),
            first_date=("date", "min"),
            last_date=("date", "max"),
        )
    )
    station_df["depth_range"] = station_df["max_depth"] - station_df["min_depth"]

    trends = clean.groupby("station_id").apply(_trend, include_groups=False).rename("net_change_m")
    station_df = station_df.merge(trends, on="station_id", how="left")
    return station_df


def build_forecasting_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    """Build station-level next-observation forecasting dataset (60-150 day gap)."""
    data = raw.dropna(subset=["date", "water_level"]).copy()
    data = data.sort_values(["station_id", "date"]).reset_index(drop=True)
    grouped = data.groupby("station_id", sort=False)

    data["target"] = grouped["water_level"].shift(-1)
    data["next_date"] = grouped["date"].shift(-1)
    data["gap_days"] = (data["next_date"] - data["date"]).dt.days

    # Lags: lag_1 is current observation, lag_2 and lag_3 are prior observations
    for k in [1, 2, 3]:
        data[f"lag_{k}"] = grouped["water_level"].shift(k - 1)

    data["rolling_mean_4"] = grouped["water_level"].transform(
        lambda s: s.rolling(4, min_periods=1).mean()
    )
    data["rolling_std_4"] = grouped["water_level"].transform(
        lambda s: s.rolling(4, min_periods=2).std()
    )

    # Enhanced domain features (causal: only current & past observations)
    data["delta_1"] = data["lag_1"] - data["lag_2"]
    data["delta_2"] = data["lag_2"] - data["lag_3"]
    data["expanding_mean"] = grouped["water_level"].transform(
        lambda s: s.expanding(min_periods=1).mean()
    )
    data["anomaly_vs_station"] = data["lag_1"] - data["expanding_mean"]
    data["month_sin"] = np.sin(2 * np.pi * data["month"] / 12.0)
    data["month_cos"] = np.cos(2 * np.pi * data["month"] / 12.0)
    data["next_month"] = data["next_date"].dt.month
    data["next_quarter"] = data["next_date"].dt.quarter

    model_data = data[data["gap_days"].between(60, 150)].dropna(subset=["target", "lag_1"]).copy()
    model_data["target_delta"] = model_data["target"] - model_data["lag_1"]
    model_data["state_cat"] = model_data["state"].astype(str)
    model_data["district_cat"] = model_data["district"].astype(str)
    model_data["station_cat"] = model_data["station_id"].astype(str)
    return model_data.reset_index(drop=True)
