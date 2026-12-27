"""Interactive Streamlit + Plotly Dashboard for CGWB Groundwater Visualization & Forecasting."""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_prep import build_forecasting_dataset, compute_state_summary, compute_station_summary, load_raw_data
from src.models import CATEGORICAL_FEATURES, ENHANCED_NUMERIC_FEATURES, build_models, _make_ordinal_preprocessor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline


st.set_page_config(
    page_title="CGWB Groundwater Visualization & Forecasting",
    page_icon="💧",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
METRICS_DIR = ROOT / "outputs" / "metrics"
FIGURES_DIR = ROOT / "outputs" / "figures"

STATE_COLORS = {
    "Rajasthan": "#d95f02",
    "Chhattisgarh": "#1b9e77",
    "Jammu & Kashmir": "#7570b3",
    "Tripura": "#e7298a",
}


@st.cache_data
def load_all():
    raw = load_raw_data(DATA_DIR)
    state_sum = compute_state_summary(raw)
    station_sum = compute_station_summary(raw)
    model_data = build_forecasting_dataset(raw)

    summary = pd.read_csv(METRICS_DIR / "model_comparison_summary.csv")
    state_perf = pd.read_csv(METRICS_DIR / "model_comparison_by_state.csv")
    c_eval = pd.read_csv(METRICS_DIR / "protocol_c_predictions_with_intervals.csv")
    imp_df = pd.read_csv(METRICS_DIR / "feature_importance_protocol_c.csv")
    return raw, state_sum, station_sum, model_data, summary, state_perf, c_eval, imp_df


raw, state_sum, station_sum, model_data, summary, state_perf, c_eval, imp_df = load_all()

st.title("CGWB Groundwater Depth Visualization & Forecasting Dashboard")
st.caption(
    "Four Indian States (2021–2024) · Target: Depth to Water in metres below ground level (m bgl; higher = deeper water table)"
)

# Sidebar filters
st.sidebar.header("Global Filters")
all_states = sorted(raw["state"].unique())
selected_states = st.sidebar.multiselect("States", all_states, default=all_states)
if not selected_states:
    selected_states = all_states

raw_f = raw[raw["state"].isin(selected_states)]
st_f = station_sum[station_sum["state"].isin(selected_states)]

# Top KPIs
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Records", f"{len(raw_f):,}")
c2.metric("Monitoring Stations", f"{raw_f['station_id'].nunique():,}")
c3.metric("Districts Covered", f"{raw_f['district'].nunique():,}")
c4.metric("Eligible Forecast Pairs", f"{len(model_data[model_data['state'].isin(selected_states)]):,}")
c5.metric("Median Depth (m bgl)", f"{raw_f['water_level'].median():.2f} m")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Coverage & Distributions",
        "2. Geospatial Well Map",
        "3. Seasonal & Station Inspector",
        "4. Multi-Protocol ML Benchmark",
        "5. Uncertainty & Error Diagnostics",
        "6. Chhattisgarh Deep-Dive",
    ]
)

with tab1:
    st.subheader("State-Level Data Summary (Descriptive, Not Area-Weighted)")
    st.dataframe(state_sum[state_sum["state"].isin(selected_states)], use_container_width=True)

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        ct = pd.crosstab(raw_f["state"], raw_f["year_quarter"]).sort_index(axis=1)
        fig_hm = px.imshow(
            ct,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="YlGnBu",
            title="Sampling Coverage Heatmap (Records per State × Quarter)",
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    with col_b:
        fig_vio = px.violin(
            raw_f.dropna(subset=["water_level"]),
            x="state",
            y="water_level",
            color="state",
            color_discrete_map=STATE_COLORS,
            box=True,
            title="Groundwater Depth Distribution by State (Log Y-Axis)",
        )
        fig_vio.update_yaxes(type="log", title="Depth (m bgl, log scale)")
        st.plotly_chart(fig_vio, use_container_width=True)

with tab2:
    st.subheader("Geospatial Distribution of Monitoring Wells")
    color_metric = st.selectbox(
        "Color wells by:",
        ["median_depth", "depth_range", "net_change_m", "n_obs"],
        format_func=lambda x: {
            "median_depth": "Median Depth (m bgl)",
            "depth_range": "Seasonal/Total Range (Max − Min m)",
            "net_change_m": "Net Change (Last − First m; >0 = Deeper)",
            "n_obs": "Number of Observations",
        }[x],
    )
    map_df = st_f.dropna(subset=["lat", "lon", color_metric]).copy()
    if color_metric == "median_depth":
        map_df["color_val"] = map_df["median_depth"].clip(upper=60)
    else:
        map_df["color_val"] = map_df[color_metric]

    fig_map = px.scatter_geo(
        map_df,
        lat="lat",
        lon="lon",
        color="color_val",
        hover_name="station",
        hover_data={
            "state": True,
            "district": True,
            "median_depth": ":.2f",
            "max_depth": ":.2f",
            "n_obs": True,
            "color_val": False,
        },
        color_continuous_scale="RdYlBu_r" if color_metric == "net_change_m" else "Viridis_r",
        title=f"CGWB Monitoring Stations ({len(map_df):,} wells)",
    )
    fig_map.update_geos(
        fitbounds="locations",
        showcountries=True,
        showcoastlines=True,
        landcolor="rgb(245, 245, 245)",
    )
    fig_map.update_layout(height=600)
    st.plotly_chart(fig_map, use_container_width=True)

with tab3:
    st.subheader("Hydrological Seasonality & Multi-Year Trajectory")
    c_left, c_right = st.columns(2)
    with c_left:
        seas_order = [
            "Winter (Jan-Feb)",
            "Pre-Monsoon (Mar-May)",
            "Monsoon (Jun-Sep)",
            "Post-Monsoon (Oct-Dec)",
        ]
        seas_agg = (
            raw_f.dropna(subset=["water_level", "season"])
            .groupby(["state", "season"], as_index=False)["water_level"]
            .median()
        )
        fig_seas = px.line(
            seas_agg,
            x="season",
            y="water_level",
            color="state",
            color_discrete_map=STATE_COLORS,
            markers=True,
            category_orders={"season": seas_order},
            title="Median Depth Across Hydrological Seasons",
        )
        st.plotly_chart(fig_seas, use_container_width=True)

    with c_right:
        yq_agg = (
            raw_f.dropna(subset=["water_level", "year_quarter"])
            .groupby(["state", "year_quarter"], as_index=False)
            .agg(median=("water_level", "median"), count=("water_level", "count"))
        )
        yq_agg = yq_agg[yq_agg["count"] >= 10].sort_values("year_quarter")
        fig_yq = px.line(
            yq_agg,
            x="year_quarter",
            y="median",
            color="state",
            color_discrete_map=STATE_COLORS,
            markers=True,
            title="Quarterly Median Depth Trajectory (2021–2024, n≥10)",
        )
        st.plotly_chart(fig_yq, use_container_width=True)

    st.markdown("---")
    st.subheader("Station-Level Time-Series Inspector")
    sc1, sc2, sc3 = st.columns(3)
    sel_st_state = sc1.selectbox("Select State", selected_states, key="insp_state")
    dist_opts = sorted(raw[raw["state"] == sel_st_state]["district"].unique())
    sel_dist = sc2.selectbox("Select District", dist_opts, key="insp_dist")
    station_opts = sorted(
        raw[(raw["state"] == sel_st_state) & (raw["district"] == sel_dist)]["station"].unique()
    )
    sel_station = sc3.selectbox("Select Station", station_opts, key="insp_station")

    ts = raw[
        (raw["state"] == sel_st_state)
        & (raw["district"] == sel_dist)
        & (raw["station"] == sel_station)
    ].sort_values("date")
    fig_ts = px.line(
        ts,
        x="date",
        y="water_level",
        markers=True,
        title=f"Observed Groundwater Depth: {sel_station} ({sel_dist}, {sel_st_state})",
        labels={"water_level": "Depth (m bgl)", "date": "Acquisition Date"},
    )
    fig_ts.update_yaxes(autorange="reversed")
    st.plotly_chart(fig_ts, use_container_width=True)

with tab4:
    st.subheader("Multi-Protocol Model Benchmarking (Protocols A, A2, B, C, D-District)")
    st.dataframe(summary.round(3), use_container_width=True)

    b1, b2 = st.columns(2)
    with b1:
        fig_mae = px.bar(
            summary,
            x="protocol",
            y="MAE",
            color="model",
            barmode="group",
            title="Forecast MAE by Evaluation Protocol (Lower = Better)",
        )
        st.plotly_chart(fig_mae, use_container_width=True)
    with b2:
        fig_skill = px.bar(
            summary[summary["model"] != "Persistence baseline"],
            x="protocol",
            y="MAE_skill",
            color="model",
            barmode="group",
            title="MAE Skill vs Persistence (>0 Beats Persistence)",
        )
        fig_skill.add_hline(y=0, line_dash="dash", line_color="black")
        st.plotly_chart(fig_skill, use_container_width=True)

    st.subheader("State-Wise Performance Breakdown")
    sel_proto = st.selectbox("Filter Protocol", sorted(state_perf["protocol"].unique()))
    sp_sub = state_perf[
        (state_perf["protocol"] == sel_proto) & (state_perf["state"].isin(selected_states))
    ]
    fig_sp = px.bar(
        sp_sub[sp_sub["model"] != "Persistence baseline"],
        x="state",
        y="MAE_skill",
        color="model",
        barmode="group",
        title=f"State-Wise MAE Skill vs Persistence ({sel_proto})",
    )
    fig_sp.add_hline(y=0, line_dash="dash", line_color="black")
    st.plotly_chart(fig_sp, use_container_width=True)

with tab5:
    st.subheader("Uncertainty Quantification (80% Prediction Intervals on Protocol C)")
    cov_df = (
        c_eval[c_eval["state"].isin(selected_states)]
        .groupby("state", as_index=False)
        .agg(
            n_test=("target", "count"),
            empirical_coverage_pct=("pi80_covered", lambda s: 100.0 * s.mean()),
            median_pi_width_m=("pi80_width", "median"),
            mae_persist=("abs_err_persist", "mean"),
            mae_rf=("abs_err_rf", "mean"),
            mae_hgb_delta=("abs_err_hgb_delta", "mean"),
        )
    )
    st.dataframe(cov_df.round(3), use_container_width=True)

    u1, u2 = st.columns(2)
    with u1:
        fig_imp = px.bar(
            imp_df.head(12).sort_values("importance_mean"),
            x="importance_mean",
            y="feature",
            orientation="h",
            title="Top-12 Permutation Feature Importances (Delta Target, Protocol C)",
        )
        st.plotly_chart(fig_imp, use_container_width=True)
    with u2:
        clip_c = c_eval[
            c_eval["state"].isin(selected_states) & c_eval["target_delta"].between(-15, 15)
        ]
        fig_delta = px.scatter(
            clip_c,
            x="target_delta",
            y="pred_delta_only",
            color="state",
            color_discrete_map=STATE_COLORS,
            opacity=0.55,
            title="Change Prediction: Observed Δ vs. Predicted Δ (±15m zoom)",
            labels={"target_delta": "Observed Δ (m)", "pred_delta_only": "Predicted Δ (m)"},
        )
        fig_delta.add_shape(type="line", x0=-15, y0=-15, x1=15, y1=15, line=dict(dash="dash", color="black"))
        st.plotly_chart(fig_delta, use_container_width=True)


@st.cache_resource
def fit_cg_forecaster(_model_data: pd.DataFrame):
    """Fit Tuned HistGB-MAE (Delta) + 80% quantile models for live Chhattisgarh forecasting."""
    feat_cols = CATEGORICAL_FEATURES + ENHANCED_NUMERIC_FEATURES
    point_model = build_models(42)["Tuned HistGB-MAE (Delta)"][0]
    point_model.fit(_model_data[feat_cols], _model_data["target_delta"])

    q_low = Pipeline(
        [
            ("prep", _make_ordinal_preprocessor(ENHANCED_NUMERIC_FEATURES)),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=0.10,
                    max_iter=300,
                    learning_rate=0.05,
                    max_leaf_nodes=23,
                    min_samples_leaf=25,
                    l2_regularization=2.0,
                    categorical_features=[0, 1],
                    random_state=42,
                ),
            ),
        ]
    )
    q_high = Pipeline(
        [
            ("prep", _make_ordinal_preprocessor(ENHANCED_NUMERIC_FEATURES)),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=0.90,
                    max_iter=300,
                    learning_rate=0.05,
                    max_leaf_nodes=23,
                    min_samples_leaf=25,
                    l2_regularization=2.0,
                    categorical_features=[0, 1],
                    random_state=42,
                ),
            ),
        ]
    )
    q_low.fit(_model_data[feat_cols], _model_data["target_delta"])
    q_high.fit(_model_data[feat_cols], _model_data["target_delta"])
    return point_model, q_low, q_high, feat_cols


with tab6:
    st.subheader("Chhattisgarh Primary-Focus Deep Dive (25 Districts, 1,399 Wells)")
    cg_raw = raw[(raw["state"] == "Chhattisgarh") & raw["water_level"].notna()].copy()
    cg_stations = station_sum[station_sum["state"] == "Chhattisgarh"].copy()

    cg_dist = (
        cg_raw.groupby("district", as_index=False)
        .agg(
            records=("water_level", "count"),
            stations=("station_id", "nunique"),
            median_depth_m=("water_level", "median"),
            mean_depth_m=("water_level", "mean"),
            max_depth_m=("water_level", "max"),
        )
    )
    cg_seas = (
        cg_raw[cg_raw["season"].isin(["Pre-Monsoon (Mar-May)", "Post-Monsoon (Oct-Dec)"])]
        .groupby(["district", "season"], as_index=False)["water_level"]
        .median()
        .pivot(index="district", columns="season", values="water_level")
    )
    cg_seas["monsoon_swing_m"] = (
        cg_seas.get("Pre-Monsoon (Mar-May)", np.nan) - cg_seas.get("Post-Monsoon (Oct-Dec)", np.nan)
    )
    cg_dist = cg_dist.merge(cg_seas[["monsoon_swing_m"]], on="district", how="left")

    cg_c = c_eval[c_eval["state"] == "Chhattisgarh"]
    cg_err = cg_c.groupby("district", as_index=False).agg(
        persist_MAE=("abs_err_persist", "mean"),
        hgb_delta_MAE=("abs_err_hgb_delta", "mean"),
    )
    cg_dist = cg_dist.merge(cg_err, on="district", how="left").sort_values("median_depth_m", ascending=False)

    cg1, cg2 = st.columns([1.15, 1])
    with cg1:
        st.dataframe(cg_dist.round(3), use_container_width=True, height=420)
    with cg2:
        fig_cg_map = px.scatter_geo(
            cg_stations.dropna(subset=["lat", "lon", "median_depth"]),
            lat="lat",
            lon="lon",
            color="median_depth",
            hover_name="station",
            hover_data={"district": True, "median_depth": ":.2f", "net_change_m": ":.2f", "n_obs": True},
            color_continuous_scale="Viridis_r",
            title="Chhattisgarh Monitoring Wells (Colored by Median Depth m bgl)",
        )
        fig_cg_map.update_geos(fitbounds="locations", showcountries=True, landcolor="rgb(245,245,245)")
        fig_cg_map.update_layout(height=420)
        st.plotly_chart(fig_cg_map, use_container_width=True)

    st.markdown("---")
    st.subheader("Live Next-Quarter Forecaster (Chhattisgarh Wells)")
    cg_md = model_data[model_data["state"] == "Chhattisgarh"].copy()
    cg_dists = sorted(cg_md["district"].unique())
    f_col1, f_col2 = st.columns(2)
    sel_cg_dist = f_col1.selectbox("Chhattisgarh District", cg_dists, key="cg_f_dist")
    cg_st_opts = sorted(cg_md[cg_md["district"] == sel_cg_dist]["station"].unique())
    sel_cg_st = f_col2.selectbox("Monitoring Station", cg_st_opts, key="cg_f_st")

    point_m, q_lo_m, q_hi_m, f_cols = fit_cg_forecaster(model_data)
    st_hist = cg_raw[(cg_raw["district"] == sel_cg_dist) & (cg_raw["station"] == sel_cg_st)].sort_values("date")
    st_rows = cg_md[(cg_md["district"] == sel_cg_dist) & (cg_md["station"] == sel_cg_st)].sort_values("date")

    if not st_rows.empty:
        latest = st_rows.iloc[[-1]].copy()
        cur_val = float(latest["lag_1"].iloc[0])
        pred_delta = float(point_m.predict(latest[f_cols])[0])
        pred_next = cur_val + pred_delta
        lo_next = cur_val + float(q_lo_m.predict(latest[f_cols])[0])
        hi_next = cur_val + float(q_hi_m.predict(latest[f_cols])[0])
        lo_next, hi_next = min(lo_next, hi_next), max(lo_next, hi_next)
        next_dt = pd.to_datetime(latest["next_date"].iloc[0])

        m1, m2, m3 = st.columns(3)
        m1.metric("Latest Observed Depth", f"{cur_val:.2f} m bgl")
        m2.metric("Next-Quarter Forecast", f"{pred_next:.2f} m bgl", delta=f"{pred_delta:+.2f} m")
        m3.metric("80% Quantile Interval", f"[{lo_next:.2f}, {hi_next:.2f}] m")

        fig_fc = go.Figure()
        fig_fc.add_trace(
            go.Scatter(x=st_hist["date"], y=st_hist["water_level"], mode="lines+markers", name="Observed History")
        )
        fig_fc.add_trace(
            go.Scatter(
                x=[next_dt],
                y=[pred_next],
                mode="markers",
                marker=dict(size=12, color="#d95f02"),
                error_y=dict(type="data", symmetric=False, array=[hi_next - pred_next], arrayminus=[pred_next - lo_next]),
                name="Next-Quarter Forecast (80% PI)",
            )
        )
        fig_fc.update_yaxes(autorange="reversed", title="Depth (m bgl)")
        fig_fc.update_layout(title=f"Forecast for {sel_cg_st} ({sel_cg_dist}, Chhattisgarh)")
        st.plotly_chart(fig_fc, use_container_width=True)
