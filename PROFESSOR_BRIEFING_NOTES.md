# Professor Briefing Notes: Project Gaps, Improvements & Defense Guide

**Project:** Groundwater Depth Visualization and Next-Quarter Forecasting across Four Indian States (Primary Focus: **Chhattisgarh**)  
**Dataset:** CGWB Quarterly Manual Groundwater Levels (2021–2024) — 19,541 records, 3,310 stations, 78 districts (8,196 records and 1,399 stations in Chhattisgarh).

---

## 1. Why the Original Project Was Incomplete (Research & Visualization Gaps)

| Gap in Original Draft | Why It Mattered | How We Resolved It |
|---|---|---|
| **No Geospatial Visualization** | Dataset has `Latitude`, `Longitude`, and `District` for 3,310 wells, yet no spatial map existed. | Built static 300 DPI spatial maps (`02_geospatial_station_map.png`) + interactive Plotly well maps in `app.py`. |
| **No Seasonal / Temporal Plots** | Quarterly groundwater levels are driven by monsoon recharge vs. pre-monsoon drawdown, which was invisible. | Added hydrological season comparisons, $\Delta$-depth boxplots, sampling coverage heatmaps, and multi-year trajectories. |
| **Level $R^2$ Illusion** | Persistence gets $R^2 \approx 0.94$ just because wells range from 0–148 m, hiding actual change-prediction skill. | Introduced **Delta-Target models** ($\widehat{\Delta y} = \hat{y}_{t+1} - y_t$) + MAE-loss tuned `HistGradientBoosting` and $\Delta$-vs-$\Delta$ scatter diagnostics. |
| **Short Train Window & District Leakage** | Protocol A trained on only 8 months (`<2022`), and station holdouts still leaked district context. | Added **Protocol A2** (train `<2023`, test `>=2023`) and **Protocol D (Unseen Districts)** spatial block CV. |
| **No Uncertainty or Explainability** | Point forecasts alone give no risk bounds; no feature importance or error-hotspot breakdown existed. | Added **80% Quantile Prediction Intervals**, **Permutation Feature Importance**, and **District Error Hotspots**. |
| **Primary Focus (Chhattisgarh) Buried** | Chhattisgarh has 1,399 wells across 25 districts where ML actually beats persistence strongly, but it wasn't highlighted. | Built a dedicated **Chhattisgarh Deep-Dive** tab in `app.py` (with live station forecaster) + `11_chhattisgarh_district_deepdive.png`. |

---

## 2. Key Results to Present to Your Professor

1. **Chhattisgarh Is Where ML Adds the Most Value:**
   - Chhattisgarh accounts for **8,196 records** across **1,399 stations** and **25 districts** (median depth **4.32 m bgl**).
   - Unlike Rajasthan (deep, heavy-tailed wells up to 148 m where persistence is hard to beat), ML cuts error substantially in Chhattisgarh across every protocol (e.g., Protocol B: Persistence `2.187 m` $\rightarrow$ Gradient Boosting `1.293 m`; Protocol C: Persistence `2.593 m` $\rightarrow$ Random Forest `2.257 m`).
2. **Delta-Target + MAE Tuning Unlocks Strong Gains with $\ge 2$ Years of Training (Protocol A2):**
   - Expanding training from `<2022` (Protocol A, 8 months) to `<2023` (Protocol A2) lifts `Tuned HistGB-MAE (Delta)` from **+4.5%** to **+14.9% MAE skill** over persistence (`2.246 m` vs `2.639 m`).
3. **Unseen Districts (Protocol D) vs. Future Unseen Stations (Protocol C):**
   - Spatial transfer to completely unseen districts works well when seasonal context is shared (`Tuned HistGB-MAE (Delta)` achieves **1.550 m MAE, +27.4% skill**).
   - Combined spatial + future temporal transfer (Protocol C) remains the hardest regime (**+3.4% to +4.4% skill**).
4. **Uncalibrated Quantile Intervals Undercover Future Shifts:**
   - 80% Quantile PIs trained only on 2021 data achieve **30.4% coverage in Chhattisgarh** and **51.9% in Rajasthan**, proving that conformal calibration is required under temporal shift.
5. **What Drives Predictions:**
   - Top permutation features on Protocol C are `lag_1` (0.073), `delta_1` (0.044), `lat` (0.026), and `anomaly_vs_station` (0.025).

---

## 3. Likely Professor Questions & Concise Answers

- **Q: Is 4 states enough, or do you need all-India data?**  
  *A:* For our objective—benchmarking spatial/temporal visualization and forecasting across diverse regimes with a primary focus on Chhattisgarh—19,541 records across 3,310 wells is sufficient. The real bottleneck is temporal length (2021–2024), not state count; Tripura (480 records) is explicitly treated as a small-sample contrast case.
- **Q: Why is $R^2$ ~0.94 even for the Persistence baseline?**  
  *A:* Because between-well depth variance (0 m to 148 m) dominates total variance. That is why we report **MAE in metres**, **MAE Skill vs. Persistence**, and **$\Delta$-prediction scatter plots** (`08_delta_target_vs_level_scatter.png`).
- **Q: Why didn't you include rainfall or pumping data?**  
  *A:* CGWB manual CSVs only record water depth and coordinates. We explicitly document this as a limitation and show how far lagged well history + spatial/seasonal features can go without external covariates.
