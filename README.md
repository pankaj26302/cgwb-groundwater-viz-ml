# CGWB Groundwater Depth Visualization & Forecasting Project

A complete Data Visualization & Machine Learning project analyzing Central Ground Water Board (CGWB) quarterly manual groundwater depth records (2021–2024) across four Indian states: **Rajasthan, Chhattisgarh, Jammu & Kashmir, and Tripura**.

> **Interpretation Note:** Target is groundwater depth in metres below ground level (**m bgl**). Larger positive values indicate a **deeper** water table (less water within reach), not higher water availability.

---

## Identified Research & Visualization Gaps (vs. Initial Draft)

1. **Zero Geospatial Visualization:** Despite having `Latitude`, `Longitude`, `District`, and `Station` for 3,310 monitoring wells, the original project had no spatial maps of station coverage, depth hotspots, or spatial error.
2. **Missing Seasonal & Temporal Dynamics:** No plots of hydrological seasonality (Pre-Monsoon drawdown vs. Monsoon recharge), quarter-to-quarter depth changes ($\Delta y$), or multi-year state trajectories (2021–2024), nor a sampling coverage heatmap exposing uneven reporting.
3. **Target Formulation Gap (Level vs. Change):** Persistence achieves $R^2 \approx 0.94$ solely because station depths span 0–148 m. Predicting the **level** directly causes tree models to struggle with extrapolation in deep Rajasthan wells and obscures actual change-prediction skill. We introduce **Delta-Target models** ($\widehat{\Delta y} = \hat{y}_{t+1} - y_t$) and MAE-loss tuned HistGradientBoosting.
4. **Untested District-Level Transfer & Short Temporal Window:** Original Protocol A trained on only 8 months (<2022) and tested on 2022–2024, and station holdouts still leaked district context. We add **Protocol A2** (train <2023, test $\ge$2023) and **Protocol D (Unseen Districts)** via spatial group holdouts.
5. **No Uncertainty Quantification or Explainability:** Added **80% Quantile Prediction Intervals** (10th–90th percentile HistGB) with empirical coverage diagnostics, **Permutation Feature Importance**, and **District-level Error Hotspot** analysis.
6. **No Interactive Visualization App:** Built a 5-tab **Streamlit + Plotly** interactive dashboard (`app.py`) alongside 10 publication-grade (300 DPI) static figures (`outputs/figures/`).

---

## Project Structure

```
groundwater-viz-project/
├── data/                         # 4 CGWB state CSVs (CG, JK, RJ, TR)
├── src/
│   ├── data_prep.py              # Cleaning, composite station IDs, lag/delta/seasonal features
│   ├── models.py                 # Protocols A, A2, B, C, D + 7 models + 80% Quantile PIs + PFI
│   └── visualizations.py         # 10 publication-grade 300 DPI figures
├── outputs/
│   ├── figures/                  # 01_... to 10_... PNG charts
│   └── metrics/                  # CSV tables of protocol, state, interval & importance results
├── run_pipeline.py               # End-to-end reproducible runner
├── app.py                        # Interactive 5-tab Streamlit + Plotly dashboard
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Activate environment
source .venv/bin/activate

# 2. Run the full ML + visualization pipeline
MPLCONFIGDIR=/tmp/mpl python run_pipeline.py

# 3. Launch the interactive dashboard
streamlit run app.py
```
