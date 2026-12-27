# Next-Quarter Groundwater Depth Visualization and Forecasting at CGWB Monitoring Wells: A Chhattisgarh-Focused Multi-Protocol Study

**Abstract—** Groundwater monitoring data from the Central Ground Water Board (CGWB) are widely used for regional water-resource assessment, yet most forecasting studies evaluate models on random splits that leak station identity or future seasonal context. In this work, we build an end-to-end visualization and forecasting pipeline across 19,541 quarterly manual records (2021–2024) from 3,310 wells in four Indian states—Chhattisgarh, Jammu & Kashmir, Rajasthan, and Tripura—with a primary focus on Chhattisgarh's 25-district network (8,196 records, 1,399 wells). We address five gaps in earlier drafts: (1) geospatial and hydrological-season visualizations, (2) a delta-target ($\Delta y = y_{t+1} - y_t$) formulation with MAE-loss gradient boosting, (3) an expanded chronological split (Protocol A2, training prior to 2023) alongside unseen-station (B, C) and unseen-district (D) holdouts, (4) 80% quantile prediction intervals, and (5) an interactive five-plus-tab dashboard. Across protocols, persistence alone achieves $R^2 \approx 0.94$ due to large cross-well depth differences, making MAE skill the informative metric. In Chhattisgarh, machine learning models consistently outperform persistence across every regime. Overall, tuning `HistGradientBoostingRegressor` on delta targets with MAE loss cuts error by 14.9% in Protocol A2 (2.246 m vs. 2.639 m), 29.9% in Protocol B (1.503 m vs. 2.144 m), and 27.4% in unseen-district transfer (Protocol D: 1.550 m vs. 2.134 m). Under the strictest unseen-station future split (Protocol C), gains narrow to 3.4%–4.4%, and uncalibrated 80% quantile intervals undercover future shifts (30.4% in Chhattisgarh, 51.9% in Rajasthan), underscoring the need for longer training histories and conformal calibration.

**Index Terms—** Groundwater depth forecasting, CGWB, Chhattisgarh, spatial block validation, delta-target gradient boosting, quantile prediction intervals, data visualization.

---

## I. Introduction

Manual monitoring wells operated by the Central Ground Water Board (CGWB) track seasonal fluctuations in India's groundwater table in metres below ground level (m bgl), where larger positive values indicate a deeper water table. Accurate short-term (next-quarter) forecasts support local water budgeting, particularly in states like Chhattisgarh where shallow-to-moderate aquifers (median 4.32 m bgl) respond strongly to monsoon recharge and post-monsoon agricultural extraction.

Standard machine learning (ML) benchmarks in hydrology often evaluate tree ensembles using random train/test splits. When observations from the same well or the same calendar quarter appear in both training and test sets, reported accuracy overstates real-world generalization to new wells or future seasons [1]. Prior drafts of this study established a three-protocol evaluation (Protocols A, B, and C) using default Random Forest and Histogram Gradient Boosting models, but left key visualization, target-formulation, district-transfer, and uncertainty gaps unresolved.

This study completes the pipeline with four contributions:
1. **Geospatial and Hydrological Visualization:** Static (300 DPI) and interactive maps across 3,310 wells, sampling coverage heatmaps, seasonal recharge/drawdown profiles, and a 25-district Chhattisgarh deep dive.
2. **Delta-Target Modeling:** Reformulating the prediction target as quarterly depth change ($\Delta y = y_{t+1} - y_t$) with MAE-loss `HistGradientBoostingRegressor` and comparing against level-target Random Forest, Extra Trees, and Ridge baselines.
3. **Expanded Temporal and District-Blocked Protocols:** Adding Protocol A2 (training $< 2023$, testing $\ge 2023$) and Protocol D (20% unseen-district spatial holdout per state).
4. **Uncertainty and Explainability Diagnostics:** Evaluating 80% quantile prediction intervals and permutation feature importance under Protocol C.

---

## II. Data and Preprocessing

We combine four CGWB quarterly manual CSV files covering January 2021 to August 2024 (19,541 total records; 289 missing water levels; no duplicate station-date pairs). Because station names repeat across districts, each well is uniquely keyed by state, district, station name, and rounded coordinates (`lat`, `lon` to 4 decimal places).

| State | Records | Stations | Districts | Median Depth (m) | Mean Depth (m) |
|---|---:|---:|---:|---:|---:|
| Chhattisgarh | 8,196 | 1,399 | 25 | 4.32 | 5.25 |
| Rajasthan | 8,929 | 1,487 | 34 | 12.13 | 21.91 |
| Jammu & Kashmir | 1,647 | 282 | 11 | 2.92 | 4.45 |
| Tripura | 480 | 142 | 8 | 3.23 | 4.35 |

Observations within each station are sorted chronologically. Each row pairs the current reading (`lag_1`) with the station's next reading (`target`) provided the interval lies between 60 and 150 days (mean 88.3 days, SD 25.0 days). This yields **11,894 eligible forecasting pairs** across **2,524 stations**. Causal predictors computed at prediction time include `lag_1`, `lag_2`, `lag_3`, 4-observation rolling mean and standard deviation, recent changes (`delta_1 = lag_1 - lag_2`, `delta_2 = lag_2 - lag_3`), expanding station anomaly (`lag_1 - expanding_mean`), cyclical month encodings (`month_sin`, `month_cos`), `year`, `month`, `quarter`, `next_month`, `next_quarter`, `lat`, `lon`, `state`, and `district`.

---

## III. Methodology

### A. Models
We compare seven approaches:
1. **Persistence Baseline:** $\hat{y}_{t+1} = y_t$ (`lag_1`).
2. **Ridge Regression (Delta):** L2-regularized linear baseline predicting $\Delta y$.
3. **Random Forest (Level):** 200 trees, `max_depth=18`, `min_samples_leaf=2`, `max_features=0.8`, one-hot encoded categories.
4. **Extra Trees (Level):** 200 randomized trees with the enhanced feature set.
5. **HistGB (Level):** `HistGradientBoostingRegressor` (`max_iter=300`, `learning_rate=0.05`, `max_leaf_nodes=31`, `min_samples_leaf=20`, `l2_regularization=1.0`) with native categorical splits.
6. **HistGB (Delta):** Same configuration trained on `target_delta`, reconstructing $\hat{y}_{t+1} = y_t + \widehat{\Delta y}$.
7. **Tuned HistGB-MAE (Delta):** Trained with `loss="absolute_error"`, `max_iter=400`, `learning_rate=0.03`, `max_leaf_nodes=23`, `min_samples_leaf=30`, and `l2_regularization=5.0`.

### B. Evaluation Protocols and Uncertainty
Five protocols test distinct generalization regimes (B, C, and D repeated across 5 random seeds):
- **Protocol A (Future $\ge 2022$, Seen Stations):** Train on pairs before 1 Jan 2022 (1,539 pairs); test $\ge 2022$ (8,791 pairs).
- **Protocol A2 (Future $\ge 2023$, Seen Stations):** Train before 1 Jan 2023; test $\ge 2023$ (3,310 pairs across 1,498 stations).
- **Protocol B (Unseen Stations, All Dates):** Withhold 20% of stations per state across all dates (~2,376 test pairs, 504 stations).
- **Protocol C (Unseen Stations + Future $\ge 2022$):** Train on non-withheld stations before 2022; test on withheld stations $\ge 2022$ (~1,758 test pairs, 490 stations).
- **Protocol D (Unseen Districts, All Dates):** Withhold 20% of districts per state (~2,324 test pairs, 481 stations) to test spatial transfer across administrative boundaries.

We report MAE, RMSE, $R^2$, Bias, and **MAE Skill** ($1 - \text{MAE}_{\text{model}} / \text{MAE}_{\text{persistence}}$). For Protocol C (split 0), we also fit quantile `HistGradientBoostingRegressor` models ($\alpha = 0.10, 0.90$) on `target_delta` to construct 80% prediction intervals and compute permutation feature importance.

---

## IV. Results

### A. Overall Multi-Protocol Performance

| Protocol | Model | MAE (m) | RMSE (m) | $R^2$ | MAE Skill |
|---|---|---:|---:|---:|---:|
| **A** ($\ge 2022$, seen) | Persistence | 2.451 | 4.731 | 0.940 | 0.000 |
| **A** | Extra Trees (Level) | **2.294** | **4.354** | **0.949** | **+0.064** |
| **A** | Random Forest (Level) | 2.327 | 4.380 | 0.948 | +0.050 |
| **A** | Tuned HistGB-MAE (Delta) | 2.340 | 4.586 | 0.944 | +0.045 |
| **A2** ($\ge 2023$, seen) | Persistence | 2.639 | 5.894 | 0.928 | 0.000 |
| **A2** | **Tuned HistGB-MAE (Delta)** | **2.246** | 5.450 | 0.938 | **+0.149** |
| **A2** | Extra Trees (Level) | 2.466 | 5.360 | 0.940 | +0.066 |
| **B** (unseen stn) | Persistence | 2.144 | 4.120 | 0.948 | 0.000 |
| **B** | **Tuned HistGB-MAE (Delta)** | **1.503** | **3.380** | **0.965** | **+0.299** |
| **B** | Extra Trees (Level) | 1.690 | 3.463 | 0.964 | +0.212 |
| **C** (unseen + $\ge 2022$) | Persistence | 2.451 | 4.561 | 0.940 | 0.000 |
| **C** | **Extra Trees (Level)** | **2.344** | **4.229** | **0.949** | **+0.044** |
| **C** | Random Forest (Level) | 2.367 | 4.261 | 0.948 | +0.034 |
| **C** | Tuned HistGB-MAE (Delta) | 2.368 | 4.439 | 0.943 | +0.034 |
| **D** (unseen dist) | Persistence | 2.134 | 4.418 | 0.821 | 0.000 |
| **D** | **Tuned HistGB-MAE (Delta)** | **1.550** | 3.745 | 0.874 | **+0.274** |
| **D** | Extra Trees (Level) | 1.552 | 3.529 | 0.892 | +0.273 |

### B. Chhattisgarh vs. Regional Benchmarks and Uncertainty
In Protocol C (split 0), Chhattisgarh ($n = 596$) shows clear ML gains over Persistence (`2.318 m` $\rightarrow$ `2.028 m` for Random Forest, `2.195 m` for Tuned HistGB-MAE Delta), as does Jammu & Kashmir ($n = 122$, `1.536 m` $\rightarrow$ `1.292 m`). By contrast, in Rajasthan ($n = 996$), level-based Random Forest degrades relative to Persistence (`2.661 m` vs. `2.538 m`), whereas `Tuned HistGB-MAE (Delta)` still achieves a slight improvement (`2.492 m`).

Uncalibrated 80% quantile prediction intervals trained on 2021 data substantially under-cover future observations in Protocol C: empirical coverage is **30.4% in Chhattisgarh** (median width 1.451 m), **38.5% in Jammu & Kashmir** (1.524 m), **51.9% in Rajasthan** (2.813 m), and **22.2% in Tripura** (1.095 m). Permutation importance on Protocol C ranks `lag_1` (0.0730), `delta_1` (0.0440), `lat` (0.0263), and `anomaly_vs_station` (0.0247) as the strongest predictors.

---

## V. Discussion and Limitations

1. **Training Window Length Drives Delta-Model Skill:** When trained on only 8 months of 2021 data (Protocols A and C), gradient boosting cannot observe a full multi-year cycle, limiting skill to ~3.4%–4.5%. When given two years of history (Protocol A2), `Tuned HistGB-MAE (Delta)` improves by **14.9%** over persistence.
2. **Spatial Transfer vs. Temporal Shift:** Strong performance in Protocol D (+27.4%) demonstrates that models transfer across unseen districts when seasonal conditions overlap, whereas unseen future periods (Protocol C) remain challenging without exogenous weather covariates.
3. **Missing Physical Covariates:** CGWB manual records omit gridded rainfall, temperature, pumping, and aquifer lithology. Incorporating antecedent monsoon rainfall and conformal interval calibration are the most direct next steps.

---

## VI. Conclusion

By adding geospatial and seasonal visualizations, delta-target gradient boosting, expanded temporal and district-blocked protocols, and uncertainty diagnostics, this project transforms an incomplete exploratory notebook into a reproducible groundwater forecasting system. In Chhattisgarh's 25-district monitoring network, ML models consistently beat persistence, and delta-target MAE optimization reduces forecast error by up to 29.9% in spatial holdouts and 14.9% in expanded temporal splits.

---

## References
[1] D. R. Roberts *et al.*, "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure," *Ecography*, vol. 40, no. 8, pp. 913–929, Aug. 2017.  
[2] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, Oct. 2001.  
[3] J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *Ann. Statist.*, vol. 29, no. 5, pp. 1189–1232, Oct. 2001.  
[4] Central Ground Water Board (CGWB), Ministry of Jal Shakti, Government of India, "Quarterly manual groundwater level data for Jammu & Kashmir, Chhattisgarh, Tripura and Rajasthan, 2021–2024."
