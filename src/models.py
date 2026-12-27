"""Forecasting models, multi-protocol evaluation, uncertainty quantification, and diagnostics."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


BASE_NUMERIC_FEATURES = [
    "lat",
    "lon",
    "lag_1",
    "lag_2",
    "lag_3",
    "rolling_mean_4",
    "rolling_std_4",
    "year",
    "month",
    "quarter",
]

ENHANCED_NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + [
    "delta_1",
    "delta_2",
    "anomaly_vs_station",
    "month_sin",
    "month_cos",
    "next_month",
    "next_quarter",
]

CATEGORICAL_FEATURES = ["state_cat", "district_cat"]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute MAE, RMSE, R2, and Bias."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "R2": float(r2_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else np.nan,
        "Bias": float(np.mean(y_pred - y_true)),
    }


def _make_ohe_preprocessor(num_cols: list[str], scale_num: bool = False) -> ColumnTransformer:
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale_num:
        num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", Pipeline(num_steps), num_cols),
        ]
    )


def _make_ordinal_preprocessor(num_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", num_cols),
        ]
    )


def build_models(random_seed: int = 42) -> dict:
    """Return dictionary of model specs: (pipeline, target_mode)."""
    cat_idx = [0, 1]

    ridge_pipe = Pipeline(
        [
            ("prep", _make_ohe_preprocessor(ENHANCED_NUMERIC_FEATURES, scale_num=True)),
            ("model", Ridge(alpha=10.0, random_state=random_seed)),
        ]
    )

    rf_pipe = Pipeline(
        [
            ("prep", _make_ohe_preprocessor(BASE_NUMERIC_FEATURES, scale_num=False)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=18,
                    min_samples_leaf=2,
                    max_features=0.8,
                    random_state=random_seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    et_pipe = Pipeline(
        [
            ("prep", _make_ohe_preprocessor(ENHANCED_NUMERIC_FEATURES, scale_num=False)),
            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=200,
                    max_depth=18,
                    min_samples_leaf=2,
                    max_features=0.8,
                    random_state=random_seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    hgb_level_pipe = Pipeline(
        [
            ("prep", _make_ordinal_preprocessor(BASE_NUMERIC_FEATURES)),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=300,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    categorical_features=cat_idx,
                    random_state=random_seed,
                ),
            ),
        ]
    )

    hgb_delta_pipe = Pipeline(
        [
            ("prep", _make_ordinal_preprocessor(ENHANCED_NUMERIC_FEATURES)),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=300,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    categorical_features=cat_idx,
                    random_state=random_seed,
                ),
            ),
        ]
    )

    hgb_delta_tuned_pipe = Pipeline(
        [
            ("prep", _make_ordinal_preprocessor(ENHANCED_NUMERIC_FEATURES)),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="absolute_error",
                    max_iter=400,
                    learning_rate=0.03,
                    max_leaf_nodes=23,
                    min_samples_leaf=30,
                    l2_regularization=5.0,
                    categorical_features=cat_idx,
                    random_state=random_seed,
                ),
            ),
        ]
    )

    return {
        "Ridge Regression (Delta)": (ridge_pipe, "delta", ENHANCED_NUMERIC_FEATURES),
        "Random Forest (Level)": (rf_pipe, "level", BASE_NUMERIC_FEATURES),
        "Extra Trees (Level)": (et_pipe, "level", ENHANCED_NUMERIC_FEATURES),
        "HistGB (Level)": (hgb_level_pipe, "level", BASE_NUMERIC_FEATURES),
        "HistGB (Delta)": (hgb_delta_pipe, "delta", ENHANCED_NUMERIC_FEATURES),
        "Tuned HistGB-MAE (Delta)": (hgb_delta_tuned_pipe, "delta", ENHANCED_NUMERIC_FEATURES),
    }


def pick_holdout_groups(
    df: pd.DataFrame, group_col: str, frac: float, seed: int
) -> set[str]:
    """Sample a fraction of groups (stations or districts) per state."""
    rng = np.random.default_rng(seed)
    held: set[str] = set()
    for _, part in df.groupby("state"):
        groups = np.sort(part[group_col].unique())
        k = max(1, int(round(len(groups) * frac)))
        if k >= len(groups) and len(groups) > 1:
            k = len(groups) - 1
        held.update(rng.choice(groups, size=k, replace=False))
    return held


def evaluate_split(
    tr: pd.DataFrame,
    te: pd.DataFrame,
    protocol: str,
    repeat: int,
    seed: int = 42,
) -> tuple[list[dict], list[dict], dict[str, np.ndarray]]:
    """Train and evaluate all models on a single (train, test) split."""
    overall_rows: list[dict] = []
    state_rows: list[dict] = []
    preds_map: dict[str, np.ndarray] = {}

    y_te = te["target"].to_numpy()
    lag1_te = te["lag_1"].to_numpy()
    preds_map["Persistence baseline"] = lag1_te

    def _record(model_name: str, y_pred: np.ndarray) -> None:
        overall_rows.append(
            {
                "protocol": protocol,
                "repeat": repeat,
                "model": model_name,
                "n_train": len(tr),
                "n_test": len(te),
                "n_test_stations": int(te["station_id"].nunique()),
                **compute_metrics(y_te, y_pred),
            }
        )
        for st, idx in te.groupby("state").groups.items():
            pos = te.index.get_indexer(idx)
            state_rows.append(
                {
                    "protocol": protocol,
                    "repeat": repeat,
                    "state": st,
                    "model": model_name,
                    "n_test": len(pos),
                    **compute_metrics(y_te[pos], y_pred[pos]),
                }
            )

    _record("Persistence baseline", lag1_te)

    for model_name, (pipe, mode, num_cols) in build_models(random_seed=seed + repeat).items():
        feat_cols = CATEGORICAL_FEATURES + num_cols
        y_tr = tr["target"].to_numpy() if mode == "level" else tr["target_delta"].to_numpy()
        pipe.fit(tr[feat_cols], y_tr)
        raw_pred = pipe.predict(te[feat_cols])
        y_pred = raw_pred if mode == "level" else (lag1_te + raw_pred)
        preds_map[model_name] = y_pred
        _record(model_name, y_pred)

    return overall_rows, state_rows, preds_map


def run_all_protocols(
    model_data: pd.DataFrame,
    output_metrics_dir: Path,
    holdout_frac: float = 0.20,
    n_repeats: int = 5,
    random_seed: int = 42,
) -> dict:
    """Run Protocols A, A-Expanded, B, C, and D (District-blocked) + Uncertainty & Importance."""
    output_metrics_dir = Path(output_metrics_dir)
    output_metrics_dir.mkdir(parents=True, exist_ok=True)

    cutoff_2022 = pd.Timestamp("2022-01-01")
    cutoff_2023 = pd.Timestamp("2023-01-01")

    overall_rows: list[dict] = []
    state_rows: list[dict] = []

    # Protocol A: Chronological < 2022 vs >= 2022 (original)
    tr_a = model_data[(model_data["date"] < cutoff_2022) & (model_data["next_date"] < cutoff_2022)]
    te_a = model_data[model_data["date"] >= cutoff_2022]
    o, s, _ = evaluate_split(tr_a, te_a, "A: future >=2022, seen stations", repeat=0, seed=random_seed)
    overall_rows.extend(o)
    state_rows.extend(s)

    # Protocol A-Expanded: Chronological < 2023 vs >= 2023
    tr_ax = model_data[(model_data["date"] < cutoff_2023) & (model_data["next_date"] < cutoff_2023)]
    te_ax = model_data[model_data["date"] >= cutoff_2023]
    o, s, _ = evaluate_split(
        tr_ax, te_ax, "A2: future >=2023, seen stations", repeat=0, seed=random_seed
    )
    overall_rows.extend(o)
    state_rows.extend(s)

    # Protocols B, C, and D (District-Blocked)
    train_period_ok = (model_data["date"] < cutoff_2022) & (model_data["next_date"] < cutoff_2022)
    c_test_sample_df = None
    c_preds_sample = None
    c_train_sample_df = None

    for rep in range(n_repeats):
        held_stations = pick_holdout_groups(model_data, "station_id", holdout_frac, random_seed + rep)
        is_held_st = model_data["station_id"].isin(held_stations)

        held_districts = pick_holdout_groups(
            model_data, "district", holdout_frac, random_seed + 100 + rep
        )
        is_held_dist = model_data["district"].isin(held_districts)

        splits = {
            "B: unseen stations, all dates": (model_data[~is_held_st], model_data[is_held_st]),
            "C: unseen stations + future >=2022": (
                model_data[~is_held_st & train_period_ok],
                model_data[is_held_st & (model_data["date"] >= cutoff_2022)],
            ),
            "D: unseen districts, all dates": (model_data[~is_held_dist], model_data[is_held_dist]),
        }

        for protocol, (tr, te) in splits.items():
            o, s, preds = evaluate_split(tr, te, protocol, repeat=rep, seed=random_seed)
            overall_rows.extend(o)
            state_rows.extend(s)
            if rep == 0 and protocol == "C: unseen stations + future >=2022":
                c_train_sample_df = tr.copy()
                c_test_sample_df = te.copy()
                c_preds_sample = preds

    all_results = pd.DataFrame(overall_rows)
    all_state = pd.DataFrame(state_rows)

    # Add MAE Skill vs Persistence
    persist_mae = (
        all_results[all_results["model"] == "Persistence baseline"]
        .set_index(["protocol", "repeat"])["MAE"]
        .rename("persistence_MAE")
    )
    all_results = all_results.join(persist_mae, on=["protocol", "repeat"])
    all_results["MAE_skill_vs_persistence"] = 1.0 - all_results["MAE"] / all_results["persistence_MAE"]

    persist_state_mae = (
        all_state[all_state["model"] == "Persistence baseline"]
        .set_index(["protocol", "repeat", "state"])["MAE"]
        .rename("persistence_MAE")
    )
    all_state = all_state.join(persist_state_mae, on=["protocol", "repeat", "state"])
    all_state["MAE_skill_vs_persistence"] = 1.0 - all_state["MAE"] / all_state["persistence_MAE"]

    summary = (
        all_results.groupby(["protocol", "model"], as_index=False)
        .agg(
            n_test=("n_test", "mean"),
            test_stations=("n_test_stations", "mean"),
            MAE=("MAE", "mean"),
            MAE_sd=("MAE", "std"),
            RMSE=("RMSE", "mean"),
            RMSE_sd=("RMSE", "std"),
            R2=("R2", "mean"),
            R2_sd=("R2", "std"),
            Bias=("Bias", "mean"),
            MAE_skill=("MAE_skill_vs_persistence", "mean"),
        )
    )

    state_summary = (
        all_state.groupby(["protocol", "state", "model"], as_index=False)
        .agg(
            n_test=("n_test", "mean"),
            MAE=("MAE", "mean"),
            RMSE=("RMSE", "mean"),
            R2=("R2", "mean"),
            MAE_skill=("MAE_skill_vs_persistence", "mean"),
        )
    )

    # Uncertainty Quantification (80% Prediction Intervals on Protocol C split 0)
    feat_cols = CATEGORICAL_FEATURES + ENHANCED_NUMERIC_FEATURES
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
                    random_state=random_seed,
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
                    random_state=random_seed,
                ),
            ),
        ]
    )
    q_low.fit(c_train_sample_df[feat_cols], c_train_sample_df["target_delta"])
    q_high.fit(c_train_sample_df[feat_cols], c_train_sample_df["target_delta"])

    c_eval_df = c_test_sample_df[
        [
            "station_id",
            "state",
            "district",
            "station",
            "lat",
            "lon",
            "date",
            "next_date",
            "lag_1",
            "target",
            "target_delta",
        ]
    ].copy()
    c_eval_df["pred_rf_level"] = c_preds_sample["Random Forest (Level)"]
    c_eval_df["pred_hgb_delta"] = c_preds_sample["Tuned HistGB-MAE (Delta)"]
    c_eval_df["pred_delta_only"] = c_eval_df["pred_hgb_delta"] - c_eval_df["lag_1"]
    c_eval_df["pi80_low"] = c_eval_df["lag_1"] + q_low.predict(c_test_sample_df[feat_cols])
    c_eval_df["pi80_high"] = c_eval_df["lag_1"] + q_high.predict(c_test_sample_df[feat_cols])
    c_eval_df["pi80_low"] = np.minimum(c_eval_df["pi80_low"], c_eval_df["pi80_high"])
    c_eval_df["pi80_width"] = c_eval_df["pi80_high"] - c_eval_df["pi80_low"]
    c_eval_df["pi80_covered"] = (
        (c_eval_df["target"] >= c_eval_df["pi80_low"])
        & (c_eval_df["target"] <= c_eval_df["pi80_high"])
    )
    c_eval_df["abs_err_persist"] = np.abs(c_eval_df["target"] - c_eval_df["lag_1"])
    c_eval_df["abs_err_rf"] = np.abs(c_eval_df["target"] - c_eval_df["pred_rf_level"])
    c_eval_df["abs_err_hgb_delta"] = np.abs(c_eval_df["target"] - c_eval_df["pred_hgb_delta"])

    # Permutation Feature Importance on Protocol C split 0 (Tuned HistGB-MAE Delta)
    tuned_pipe = build_models(random_seed)["Tuned HistGB-MAE (Delta)"][0]
    tuned_pipe.fit(c_train_sample_df[feat_cols], c_train_sample_df["target_delta"])
    perm = permutation_importance(
        tuned_pipe,
        c_test_sample_df[feat_cols],
        c_test_sample_df["target_delta"],
        n_repeats=8,
        random_state=random_seed,
        scoring="neg_mean_absolute_error",
    )
    importance_df = pd.DataFrame(
        {
            "feature": feat_cols,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    # Save all outputs
    all_results.to_csv(output_metrics_dir / "model_comparison_by_split.csv", index=False)
    summary.to_csv(output_metrics_dir / "model_comparison_summary.csv", index=False)
    state_summary.to_csv(output_metrics_dir / "model_comparison_by_state.csv", index=False)
    c_eval_df.to_csv(output_metrics_dir / "protocol_c_predictions_with_intervals.csv", index=False)
    importance_df.to_csv(output_metrics_dir / "feature_importance_protocol_c.csv", index=False)

    return {
        "summary": summary,
        "state_summary": state_summary,
        "all_results": all_results,
        "c_eval_df": c_eval_df,
        "importance_df": importance_df,
    }
