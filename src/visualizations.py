"""Publication-grade static visualizations (300 DPI) addressing all research & EDA gaps."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="notebook")
STATE_PALETTE = {
    "Rajasthan": "#d95f02",
    "Chhattisgarh": "#1b9e77",
    "Jammu & Kashmir": "#7570b3",
    "Tripura": "#e7298a",
}


def generate_all_figures(
    raw: pd.DataFrame,
    station_df: pd.DataFrame,
    model_data: pd.DataFrame,
    results: dict,
    figures_dir: Path,
) -> list[Path]:
    """Generate 10 high-resolution figures and return their file paths."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Coverage & Sampling Heatmap (State x Year-Quarter)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ct = pd.crosstab(raw["state"], raw["year_quarter"]).sort_index(axis=1)
    sns.heatmap(ct, annot=True, fmt="d", cmap="YlGnBu", linewidths=0.4, ax=ax)
    ax.set_title("1. Temporal & Geographic Sampling Coverage (Records per State × Quarter)", fontweight="bold")
    ax.set_xlabel("Year-Quarter")
    ax.set_ylabel("State")
    plt.xticks(rotation=45, ha="right")
    p1 = figures_dir / "01_coverage_and_sampling_heatmap.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Geospatial Station Map across Four States + Rajasthan Inset
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.3, 1]})
    valid_st = station_df.dropna(subset=["lat", "lon", "median_depth"]).copy()
    valid_st["log_depth"] = np.log1p(valid_st["median_depth"].clip(lower=0))

    sc = axes[0].scatter(
        valid_st["lon"],
        valid_st["lat"],
        c=valid_st["log_depth"],
        cmap="viridis_r",
        s=12,
        alpha=0.75,
        edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=axes[0], shrink=0.85)
    cbar.set_label("log(1 + Median Depth [m bgl])")
    axes[0].set_title("All 3,310 Monitoring Wells Across Four States", fontweight="bold")
    axes[0].set_xlabel("Longitude (°E)")
    axes[0].set_ylabel("Latitude (°N)")

    rj = valid_st[valid_st["state"] == "Rajasthan"]
    sc2 = axes[1].scatter(
        rj["lon"],
        rj["lat"],
        c=rj["median_depth"].clip(upper=80),
        cmap="magma_r",
        s=16,
        alpha=0.8,
        edgecolors="none",
    )
    cbar2 = fig.colorbar(sc2, ax=axes[1], shrink=0.85)
    cbar2.set_label("Median Depth (m bgl, capped at 80m)")
    axes[1].set_title("Rajasthan Hotspot: Extreme Depth Gradient (West vs East)", fontweight="bold")
    axes[1].set_xlabel("Longitude (°E)")
    axes[1].set_ylabel("Latitude (°N)")
    fig.suptitle("2. Geospatial Distribution of CGWB Groundwater Monitoring Wells", fontweight="bold", y=1.02)
    plt.tight_layout()
    p2 = figures_dir / "02_geospatial_station_map.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Depth Distribution (Violin + Boxplot, Log1p scale)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    plot_raw = raw.dropna(subset=["water_level"]).copy()
    plot_raw["depth_shifted"] = plot_raw["water_level"] - plot_raw["water_level"].min() + 1.0
    order = ["Rajasthan", "Chhattisgarh", "Tripura", "Jammu & Kashmir"]
    sns.violinplot(
        data=plot_raw,
        x="state",
        y="water_level",
        order=order,
        palette=STATE_PALETTE,
        hue="state",
        legend=False,
        inner="box",
        cut=0,
        ax=ax,
    )
    ax.set_yscale("symlog", linthresh=2.0)
    ax.set_title("3. Groundwater Depth Distribution by State (Symmetric Log Scale)", fontweight="bold")
    ax.set_xlabel("State")
    ax.set_ylabel("Groundwater Depth (m bgl, symlog)")
    for i, st in enumerate(order):
        sub = plot_raw[plot_raw["state"] == st]["water_level"]
        ax.text(
            i,
            sub.max() * 1.08,
            f"med={sub.median():.2f}m\nmax={sub.max():.1f}m\nn={len(sub):,}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_ylim(bottom=-2, top=plot_raw["water_level"].max() * 1.8)
    plt.tight_layout()
    p3 = figures_dir / "03_depth_distribution_violin_box.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. Seasonal Monsoon Dynamics (Depth & Quarter-to-Quarter Change)
    season_order = [
        "Winter (Jan-Feb)",
        "Pre-Monsoon (Mar-May)",
        "Monsoon (Jun-Sep)",
        "Post-Monsoon (Oct-Dec)",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    seas_df = raw.dropna(subset=["water_level", "season"]).copy()
    sns.pointplot(
        data=seas_df,
        x="season",
        y="water_level",
        hue="state",
        order=season_order,
        palette=STATE_PALETTE,
        estimator="median",
        errorbar=("pi", 50),
        dodge=0.2,
        ax=axes[0],
    )
    axes[0].set_title("Median Depth (IQR) Across Hydrological Seasons", fontweight="bold")
    axes[0].set_xlabel("Season")
    axes[0].set_ylabel("Median Depth (m bgl)")
    axes[0].tick_params(axis="x", rotation=20)

    md = model_data.dropna(subset=["target_delta", "season"]).copy()
    sns.boxplot(
        data=md,
        x="season",
        y="target_delta",
        hue="state",
        order=season_order,
        palette=STATE_PALETTE,
        showfliers=False,
        ax=axes[1],
    )
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("Next-Quarter Depth Change (Δ = Target − Current)", fontweight="bold")
    axes[1].set_xlabel("Current Season")
    axes[1].set_ylabel("Quarterly Change Δ (m; <0 = Recharge, >0 = Drawdown)")
    axes[1].tick_params(axis="x", rotation=20)
    fig.suptitle("4. Seasonal Monsoon Recharge vs. Pre-Monsoon Drawdown Dynamics", fontweight="bold", y=1.02)
    plt.tight_layout()
    p4 = figures_dir / "04_seasonal_monsoon_dynamics.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # 5. Multi-Year Trajectory (2021-2024)
    fig, ax = plt.subplots(figsize=(12, 5))
    yr_q = (
        raw.dropna(subset=["water_level", "year_quarter"])
        .groupby(["state", "year_quarter"], as_index=False)
        .agg(median=("water_level", "median"), count=("water_level", "count"))
    )
    yr_q = yr_q[yr_q["count"] >= 10].sort_values("year_quarter")
    sns.lineplot(
        data=yr_q,
        x="year_quarter",
        y="median",
        hue="state",
        palette=STATE_PALETTE,
        marker="o",
        linewidth=2.2,
        ax=ax,
    )
    ax.set_title("5. Multi-Year State Median Groundwater Depth Trajectory (2021–2024, n≥10/quarter)", fontweight="bold")
    ax.set_xlabel("Year-Quarter")
    ax.set_ylabel("Median Depth (m bgl)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    p5 = figures_dir / "05_yearly_trend_and_depletion.png"
    fig.savefig(p5, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    # 6. Protocol & Model Comparison (MAE & MAE Skill)
    summary = results["summary"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    sns.barplot(data=summary, x="protocol", y="MAE", hue="model", ax=axes[0])
    axes[0].set_title("Mean Absolute Error (MAE, lower is better)", fontweight="bold")
    axes[0].set_xlabel("Evaluation Protocol")
    axes[0].set_ylabel("MAE (m)")
    axes[0].set_ylim(0, summary["MAE"].max() * 1.28)
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(fontsize=7.5, loc="upper right", ncol=2)

    non_pers = summary[summary["model"] != "Persistence baseline"]
    sns.barplot(data=non_pers, x="protocol", y="MAE_skill", hue="model", ax=axes[1])
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("MAE Skill vs Persistence (>0 beats persistence)", fontweight="bold")
    axes[1].set_xlabel("Evaluation Protocol")
    axes[1].set_ylabel("MAE Skill (1 − MAE_model / MAE_persistence)")
    axes[1].set_ylim(non_pers["MAE_skill"].min() - 0.05, non_pers["MAE_skill"].max() + 0.14)
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(fontsize=7.5, loc="upper left", ncol=2)
    fig.suptitle("6. Multi-Protocol Benchmark: Level vs. Delta-Target Models & District-Blocked CV", fontweight="bold", y=1.02)
    plt.tight_layout()
    p6 = figures_dir / "06_protocol_model_comparison.png"
    fig.savefig(p6, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6)

    # 7. State-wise MAE Skill Heatmap
    state_sum = results["state_summary"].copy()
    state_sum = state_sum[state_sum["model"] != "Persistence baseline"]
    piv = state_sum.pivot_table(index="state", columns=["protocol", "model"], values="MAE_skill")
    fig, ax = plt.subplots(figsize=(16, 4.8))
    sns.heatmap(
        piv,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0.0,
        vmin=-0.25,
        vmax=0.35,
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title("7. State-Wise MAE Skill vs. Persistence Across Protocols and Models", fontweight="bold")
    ax.set_xlabel("Protocol × Model")
    ax.set_ylabel("State")
    plt.xticks(rotation=35, ha="right", fontsize=8)
    plt.tight_layout()
    p7 = figures_dir / "07_statewise_skill_heatmap.png"
    fig.savefig(p7, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p7)

    # 8. Level vs. Delta-Target Scatter on Protocol C
    c_eval = results["c_eval_df"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    sns.scatterplot(
        data=c_eval,
        x="target",
        y="pred_hgb_delta",
        hue="state",
        palette=STATE_PALETTE,
        s=14,
        alpha=0.5,
        ax=axes[0],
    )
    lims = [c_eval["target"].min(), c_eval["target"].max()]
    axes[0].plot(lims, lims, "k--", linewidth=1)
    axes[0].set_title("Level View: Observed vs. Predicted Depth (R² ≈ 0.95)", fontweight="bold")
    axes[0].set_xlabel("Observed Next Depth (m bgl)")
    axes[0].set_ylabel("Predicted Next Depth (m bgl)")

    clip_d = c_eval[c_eval["target_delta"].between(-15, 15)]
    sns.scatterplot(
        data=clip_d,
        x="target_delta",
        y="pred_delta_only",
        hue="state",
        palette=STATE_PALETTE,
        s=14,
        alpha=0.5,
        ax=axes[1],
    )
    axes[1].plot([-15, 15], [-15, 15], "k--", linewidth=1)
    axes[1].axhline(0, color="gray", linestyle=":", linewidth=0.8)
    axes[1].axvline(0, color="gray", linestyle=":", linewidth=0.8)
    axes[1].set_title("Change View: Observed Δ vs. Predicted Δ (±15m zoom)", fontweight="bold")
    axes[1].set_xlabel("Observed Quarterly Change Δ (m)")
    axes[1].set_ylabel("Predicted Quarterly Change Δ (m)")
    fig.suptitle("8. Why Level R² Is Misleading: Depth Level vs. Actual Change Prediction (Protocol C)", fontweight="bold", y=1.02)
    plt.tight_layout()
    p8 = figures_dir / "08_delta_target_vs_level_scatter.png"
    fig.savefig(p8, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p8)

    # 9. Uncertainty Quantification: 80% Prediction Intervals on Protocol C
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sample = c_eval.sort_values("pred_hgb_delta").reset_index(drop=True)
    step = max(1, len(sample) // 180)
    sub = sample.iloc[::step].reset_index(drop=True)
    x_idx = np.arange(len(sub))
    axes[0].fill_between(x_idx, sub["pi80_low"], sub["pi80_high"], color="#a6bddb", alpha=0.55, label="80% PI")
    axes[0].plot(x_idx, sub["pred_hgb_delta"], color="#045a8d", linewidth=1.3, label="Median/Point Forecast")
    axes[0].scatter(x_idx, sub["target"], color="#d95f02", s=10, alpha=0.75, label="Observed Target")
    axes[0].set_title("Sorted 80% Prediction Intervals (Protocol C Sample)", fontweight="bold")
    axes[0].set_xlabel("Test Observations (Sorted by Predicted Depth)")
    axes[0].set_ylabel("Groundwater Depth (m bgl)")
    axes[0].legend()

    cov_state = (
        c_eval.groupby("state", as_index=False)
        .agg(coverage=("pi80_covered", "mean"), median_width=("pi80_width", "median"))
    )
    cov_state["coverage_pct"] = cov_state["coverage"] * 100
    sns.barplot(data=cov_state, x="state", y="coverage_pct", palette=STATE_PALETTE, hue="state", legend=False, ax=axes[1])
    axes[1].axhline(80, color="black", linestyle="--", linewidth=1.2, label="Nominal 80%")
    for i, row in cov_state.reset_index(drop=True).iterrows():
        axes[1].text(
            i,
            row["coverage_pct"] + 1.5,
            f"{row['coverage_pct']:.1f}%\n(width={row['median_width']:.2f}m)",
            ha="center",
            fontsize=8.5,
        )
    axes[1].set_ylim(0, 105)
    axes[1].set_title("Empirical 80% PI Coverage & Median Width by State", fontweight="bold")
    axes[1].set_xlabel("State")
    axes[1].set_ylabel("Empirical Coverage (%)")
    axes[1].legend()
    fig.suptitle("9. Uncertainty Quantification via Quantile Gradient Boosting (Protocol C)", fontweight="bold", y=1.02)
    plt.tight_layout()
    p9 = figures_dir / "09_uncertainty_prediction_intervals.png"
    fig.savefig(p9, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p9)

    # 10. Feature Importance & Top Error Districts
    imp_df = results["importance_df"].head(12)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.barplot(data=imp_df, x="importance_mean", y="feature", color="#2b8cbe", ax=axes[0])
    axes[0].set_title("Top-12 Permutation Feature Importances (Delta Target, Protocol C)", fontweight="bold")
    axes[0].set_xlabel("Mean MAE Decrease when Shuffled (m)")
    axes[0].set_ylabel("Feature")

    dist_err = (
        c_eval.groupby(["state", "district"], as_index=False)
        .agg(MAE=("abs_err_hgb_delta", "mean"), n=("target", "count"))
        .query("n >= 5")
        .sort_values("MAE", ascending=False)
        .head(12)
    )
    dist_err["label"] = dist_err["district"] + " (" + dist_err["state"].str[:2] + ")"
    sns.barplot(data=dist_err, x="MAE", y="label", hue="state", palette=STATE_PALETTE, dodge=False, ax=axes[1])
    axes[1].set_title("Top-12 Highest-Error Districts (Protocol C, n≥5)", fontweight="bold")
    axes[1].set_xlabel("Mean Absolute Error (m)")
    axes[1].set_ylabel("District")
    fig.suptitle("10. Model Explainability & Spatial Error Hotspots", fontweight="bold", y=1.02)
    plt.tight_layout()
    p10 = figures_dir / "10_feature_importance_and_error_hotspots.png"
    fig.savefig(p10, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p10)

    # 11. Chhattisgarh District Deep-Dive (25 Districts)
    cg_raw = raw[(raw["state"] == "Chhattisgarh") & raw["water_level"].notna()].copy()
    cg_dist = (
        cg_raw.groupby("district", as_index=False)
        .agg(
            median_depth=("water_level", "median"),
            q25=("water_level", lambda s: s.quantile(0.25)),
            q75=("water_level", lambda s: s.quantile(0.75)),
            n_records=("water_level", "count"),
        )
        .sort_values("median_depth", ascending=True)
    )
    cg_seas = (
        cg_raw[cg_raw["season"].isin(["Pre-Monsoon (Mar-May)", "Post-Monsoon (Oct-Dec)"])]
        .groupby(["district", "season"], as_index=False)["water_level"]
        .median()
        .pivot(index="district", columns="season", values="water_level")
    )
    cg_seas["seasonal_swing"] = (
        cg_seas.get("Pre-Monsoon (Mar-May)", np.nan) - cg_seas.get("Post-Monsoon (Oct-Dec)", np.nan)
    )
    cg_dist = cg_dist.merge(cg_seas[["seasonal_swing"]], on="district", how="left")

    cg_c = c_eval[c_eval["state"] == "Chhattisgarh"]
    cg_err = (
        cg_c.groupby("district", as_index=False)
        .agg(
            mae_persist=("abs_err_persist", "mean"),
            mae_ml=("abs_err_hgb_delta", "mean"),
        )
    )
    cg_dist = cg_dist.merge(cg_err, on="district", how="left")

    fig, axes = plt.subplots(1, 3, figsize=(17, 7), sharey=True)
    y_pos = np.arange(len(cg_dist))

    axes[0].barh(y_pos, cg_dist["median_depth"], color="#1b9e77", alpha=0.85)
    axes[0].errorbar(
        cg_dist["median_depth"],
        y_pos,
        xerr=[
            cg_dist["median_depth"] - cg_dist["q25"],
            cg_dist["q75"] - cg_dist["median_depth"],
        ],
        fmt="none",
        ecolor="#00441b",
        capsize=2,
    )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(cg_dist["district"], fontsize=8.5)
    axes[0].set_title("Median Depth & IQR (m bgl)", fontweight="bold")
    axes[0].set_xlabel("Depth (m bgl)")

    swing_vals = cg_dist["seasonal_swing"].fillna(0)
    bar_colors = ["#d95f02" if v > 0 else "#2b8cbe" for v in swing_vals]
    axes[1].barh(y_pos, swing_vals, color=bar_colors, alpha=0.85)
    axes[1].axvline(0, color="black", linestyle="--", linewidth=0.9)
    axes[1].set_title("Pre- vs. Post-Monsoon Swing (m)", fontweight="bold")
    axes[1].set_xlabel("Pre-Monsoon − Post-Monsoon (m)")

    axes[2].barh(y_pos - 0.18, cg_dist["mae_persist"].fillna(0), height=0.35, color="#969696", label="Persistence")
    axes[2].barh(y_pos + 0.18, cg_dist["mae_ml"].fillna(0), height=0.35, color="#1b9e77", label="Tuned HistGB-MAE (Delta)")
    axes[2].set_title("Protocol C Forecast Error by District", fontweight="bold")
    axes[2].set_xlabel("MAE (m)")
    axes[2].legend(loc="lower right", fontsize=8)

    fig.suptitle(
        "11. Chhattisgarh Primary-Focus Deep Dive: All 25 Districts (Depth, Monsoon Swing & Forecast Error)",
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    p11 = figures_dir / "11_chhattisgarh_district_deepdive.png"
    fig.savefig(p11, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p11)

    return saved
