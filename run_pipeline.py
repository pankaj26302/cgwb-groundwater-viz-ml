"""End-to-end pipeline runner: data prep -> multi-protocol ML -> 10 publication figures."""

from pathlib import Path
from src.data_prep import (
    build_forecasting_dataset,
    compute_state_summary,
    compute_station_summary,
    load_raw_data,
)
from src.models import run_all_protocols
from src.visualizations import generate_all_figures


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    metrics_dir = root / "outputs" / "metrics"
    figures_dir = root / "outputs" / "figures"

    print("1/4 Loading and cleaning CGWB quarterly groundwater datasets...")
    raw = load_raw_data(data_dir)
    state_summary = compute_state_summary(raw)
    station_summary = compute_station_summary(raw)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    state_summary.to_csv(metrics_dir / "state_data_summary.csv", index=False)
    station_summary.to_csv(metrics_dir / "station_spatial_summary.csv", index=False)
    print(f"    Loaded {len(raw):,} records across {raw['station_id'].nunique():,} stations.")

    print("2/4 Building station-level forecasting dataset (gap 60-150 days)...")
    model_data = build_forecasting_dataset(raw)
    print(f"    Built {len(model_data):,} eligible pairs across {model_data['station_id'].nunique():,} stations.")

    print("3/4 Running Protocols A, A2, B, C, and D (District-blocked) + 80% PIs...")
    results = run_all_protocols(model_data, metrics_dir, holdout_frac=0.20, n_repeats=5, random_seed=42)
    print("    Summary of overall results:")
    print(results["summary"].round(3).to_string(index=False))

    print("4/4 Generating 10 publication-grade figures (300 DPI)...")
    saved = generate_all_figures(raw, station_summary, model_data, results, figures_dir)
    for p in saved:
        print(f"    Saved {p.name}")
    print("Pipeline complete!")


if __name__ == "__main__":
    main()
