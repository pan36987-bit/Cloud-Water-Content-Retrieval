"""Recovered regional evaluation from the local journal-supplement script.

Function algorithms are unchanged. Module paths/configuration and comments were
separated; source hashes/ranges are recorded in provenance. High-gradient results
are diagnostics, not an extra published table in the selected RS article.
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

OUTPUT_DIR = "results/boundary"
ZE_THRESHOLD_DBZ = -40.0
BOUNDARY_WIDTH_M = 90.0
GRADIENT_PERCENTILE = 75.0
USE_NONZERO_GRADIENT_PERCENTILE_IF_THRESHOLD_ZERO = False
BOUNDARY_CSV_NAME = "boundary_region_evaluation.csv"
BOUNDARY_XLSX_NAME = "boundary_region_evaluation.xlsx"
GRADIENT_CSV_NAME = "gradient_region_evaluation.csv"
GRADIENT_XLSX_NAME = "gradient_region_evaluation.xlsx"
BOUNDARY_REGION_ORDER = ["Near-boundary", "Cloud interior"]
GRADIENT_REGION_ORDER = ["High-gradient transition", "Low-/moderate-gradient"]


def default_column_config() -> Dict[str, object]:
    return {
        "profile_id": [
            "profile_id",
            "ProfileID",
            "profile",
            "time",
            "Time",
            "datetime",
        ],
        "time": ["time", "Time", "datetime", "Datetime", "timestamp"],
        "height": [
            "height",
            "Height",
            "height_m",
            "Height_m",
            "height_km",
            "Height_km",
        ],
        "height_unit": "m",
        "Ze": ["Ze", "ZE", "Reflectivity", "reflectivity", "radar_reflectivity", "dBZ"],
        "y_true": [
            "y_true",
            "target",
            "Target",
            "IWC_true",
            "LWC_true",
            "IWC_true_mg",
            "LWC_true_mg",
            "truth",
            "reference",
        ],
        "y_pred": ["pred_mg", "y_pred", "prediction", "pred", "predicted"],
        "y_pred_rf": [
            "y_pred_rf",
            "rf_pred",
            "RF_pred",
            "pred_rf",
            "RandomForest_pred",
        ],
        "y_pred_proposed": [
            "y_pred_proposed",
            "proposed_pred",
            "pred_proposed",
            "y_pred_model",
            "model_pred",
        ],
        "merge_keys": ["profile_id", "height_m", "Ze", "y_true"],
    }


def ensure_output_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_prediction_file(path: str) -> pd.DataFrame:
    if not path:
        raise ValueError(
            "Input file path is empty. Please set IWC_FILE/LWC_FILE or pass valid paths."
        )
    if not os.path.exists(path):
        raise FileNotFoundError(f"Prediction file not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    raise ValueError(
        f"Unsupported file format: {path}. Only csv/xlsx/xls are supported."
    )


def _as_list(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value]
    raise TypeError(f"Unsupported config item type: {type(value)}")


def _find_first_existing_column(
    df: pd.DataFrame, candidates: Sequence[str]
) -> Optional[str]:
    columns = list(df.columns)
    for col in candidates:
        if col in columns:
            return col
    lower_map = {str(col).strip().lower(): col for col in columns}
    for col in candidates:
        key = str(col).strip().lower()
        if key in lower_map:
            return lower_map[key]
    return None


def _require_column(
    df: pd.DataFrame, candidates: Sequence[str], field_name: str
) -> str:
    found = _find_first_existing_column(df, candidates)
    if found is None:
        raise KeyError(
            f"Missing required column for '{field_name}'. Candidates={list(candidates)}. Available columns={list(df.columns)}"
        )
    return found


def standardize_columns(df: pd.DataFrame, config: Dict[str, object]) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError("Input dataframe is empty.")
    profile_candidates = _as_list(config.get("profile_id"))
    time_candidates = _as_list(config.get("time"))
    height_candidates = _as_list(config.get("height"))
    ze_candidates = _as_list(config.get("Ze"))
    true_candidates = _as_list(config.get("y_true"))
    rf_candidates = _as_list(config.get("y_pred_rf"))
    proposed_candidates = _as_list(config.get("y_pred_proposed"))
    profile_col = _find_first_existing_column(df, profile_candidates)
    if profile_col is None:
        profile_col = _find_first_existing_column(df, time_candidates)
    if profile_col is None:
        raise KeyError(
            f"Missing profile identifier column. profile_id candidates={profile_candidates}, time candidates={time_candidates}, available columns={list(df.columns)}"
        )
    height_col = _require_column(df, height_candidates, "height")
    ze_col = _require_column(df, ze_candidates, "Ze")
    true_col = _require_column(df, true_candidates, "y_true")
    rf_col = _require_column(df, rf_candidates, "y_pred_rf")
    proposed_col = _require_column(df, proposed_candidates, "y_pred_proposed")
    out = pd.DataFrame()
    out["profile_id"] = df[profile_col].astype(str)
    out["height_m"] = pd.to_numeric(df[height_col], errors="coerce")
    out["Ze"] = pd.to_numeric(df[ze_col], errors="coerce")
    out["y_true"] = pd.to_numeric(df[true_col], errors="coerce")
    out["y_pred_rf"] = pd.to_numeric(df[rf_col], errors="coerce")
    out["y_pred_proposed"] = pd.to_numeric(df[proposed_col], errors="coerce")
    height_unit = str(config.get("height_unit", "m")).strip().lower()
    if height_unit not in {"m", "km"}:
        raise ValueError(f"Unsupported height_unit: {height_unit}. Use 'm' or 'km'.")
    if height_unit == "km":
        out["height_m"] = out["height_m"] * 1000.0
    return out


def standardize_prediction_file(
    df: pd.DataFrame, config: Dict[str, object], pred_output_col: str
) -> pd.DataFrame:
    if pred_output_col not in {"y_pred_rf", "y_pred_proposed"}:
        raise ValueError("pred_output_col must be 'y_pred_rf' or 'y_pred_proposed'.")
    if df is None or df.empty:
        raise ValueError("Input dataframe is empty.")
    profile_candidates = _as_list(config.get("profile_id"))
    time_candidates = _as_list(config.get("time"))
    height_candidates = _as_list(config.get("height"))
    ze_candidates = _as_list(config.get("Ze"))
    true_candidates = _as_list(config.get("y_true"))
    pred_candidates = _as_list(config.get("y_pred"))
    profile_col = _find_first_existing_column(df, profile_candidates)
    if profile_col is None:
        profile_col = _find_first_existing_column(df, time_candidates)
    if profile_col is None:
        raise KeyError(
            f"Missing profile identifier column. profile_id candidates={profile_candidates}, time candidates={time_candidates}, available columns={list(df.columns)}"
        )
    height_col = _require_column(df, height_candidates, "height")
    ze_col = _require_column(df, ze_candidates, "Ze")
    true_col = _require_column(df, true_candidates, "y_true")
    pred_col = _require_column(df, pred_candidates, pred_output_col)
    out = pd.DataFrame()
    out["profile_id"] = df[profile_col].astype(str)
    out["height_m"] = pd.to_numeric(df[height_col], errors="coerce")
    out["Ze"] = pd.to_numeric(df[ze_col], errors="coerce")
    out["y_true"] = pd.to_numeric(df[true_col], errors="coerce")
    out[pred_output_col] = pd.to_numeric(df[pred_col], errors="coerce")
    height_unit = str(config.get("height_unit", "m")).strip().lower()
    if height_unit not in {"m", "km"}:
        raise ValueError(f"Unsupported height_unit: {height_unit}. Use 'm' or 'km'.")
    if height_unit == "km":
        out["height_m"] = out["height_m"] * 1000.0
    return out


def _prepare_merge_frame(df: pd.DataFrame, merge_keys: Sequence[str]) -> pd.DataFrame:
    work = df.copy()
    for col in merge_keys:
        if col not in work.columns:
            raise KeyError(f"Merge key '{col}' is missing from standardized dataframe.")
        if pd.api.types.is_numeric_dtype(work[col].dtype):
            work[col] = np.round(pd.to_numeric(work[col], errors="coerce"), 10)
        else:
            work[col] = work[col].astype(str)
    return work


def load_and_merge_prediction_pair(
    rf_path: str, proposed_path: str, config: Dict[str, object]
) -> pd.DataFrame:
    df_rf = standardize_prediction_file(
        load_prediction_file(rf_path), config, pred_output_col="y_pred_rf"
    )
    df_prop = standardize_prediction_file(
        load_prediction_file(proposed_path), config, pred_output_col="y_pred_proposed"
    )
    merge_keys = _as_list(
        config.get("merge_keys", ["profile_id", "height_m", "Ze", "y_true"])
    )
    left = _prepare_merge_frame(df_rf, merge_keys)
    right = _prepare_merge_frame(df_prop, merge_keys)
    merged = left.merge(
        right[merge_keys + ["y_pred_proposed"]],
        on=merge_keys,
        how="inner",
        validate="one_to_one",
    )
    if merged.empty:
        raise RuntimeError(
            "Failed to merge RF and proposed prediction files. Please check whether they use the same test samples and the same merge keys."
        )
    return merged


def regression_metrics(
    y_true: Iterable[float], y_pred: Iterable[float]
) -> Dict[str, float]:
    y_true_arr = np.asarray(list(y_true), dtype=np.float64)
    y_pred_arr = np.asarray(list(y_pred), dtype=np.float64)
    mask = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    y_true_arr = y_true_arr[mask]
    y_pred_arr = y_pred_arr[mask]
    n = int(y_true_arr.size)
    if n == 0:
        return {"N": 0, "MAE": np.nan, "RMSE": np.nan, "R2": np.nan, "Corr": np.nan}
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    if n < 2:
        r2 = np.nan
        corr = np.nan
    else:
        try:
            r2 = float(r2_score(y_true_arr, y_pred_arr))
        except Exception:
            r2 = np.nan
        std_true = float(np.std(y_true_arr))
        std_pred = float(np.std(y_pred_arr))
        if std_true == 0.0 or std_pred == 0.0:
            corr = np.nan
        else:
            corr_val = np.corrcoef(y_true_arr, y_pred_arr)[0, 1]
            corr = float(corr_val) if np.isfinite(corr_val) else np.nan
    return {"N": n, "MAE": mae, "RMSE": rmse, "R2": r2, "Corr": corr}


def add_cloud_geometry(df: pd.DataFrame, ze_threshold: float = -40.0) -> pd.DataFrame:
    required_cols = ["profile_id", "height_m", "Ze"]
    for col in required_cols:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' is required for add_cloud_geometry().")
    work = df.copy()
    geom_rows: List[Dict[str, object]] = []
    for profile_id, sub in work.groupby("profile_id", sort=False):
        valid = np.isfinite(sub["height_m"].to_numpy(np.float64)) & np.isfinite(
            sub["Ze"].to_numpy(np.float64)
        )
        if not np.any(valid):
            geom_rows.append(
                {
                    "profile_id": profile_id,
                    "cloud_base_m": np.nan,
                    "cloud_top_m": np.nan,
                }
            )
            continue
        sub_valid = sub.loc[valid, ["height_m", "Ze"]]
        cloud_mask = sub_valid["Ze"].to_numpy(np.float64) >= ze_threshold
        if not np.any(cloud_mask):
            geom_rows.append(
                {
                    "profile_id": profile_id,
                    "cloud_base_m": np.nan,
                    "cloud_top_m": np.nan,
                }
            )
            continue
        cloud_heights = sub_valid.loc[cloud_mask, "height_m"].to_numpy(np.float64)
        geom_rows.append(
            {
                "profile_id": profile_id,
                "cloud_base_m": float(np.min(cloud_heights)),
                "cloud_top_m": float(np.max(cloud_heights)),
            }
        )
    geom_df = pd.DataFrame(geom_rows)
    work = work.merge(geom_df, on="profile_id", how="left")
    return work


def add_boundary_region(
    df: pd.DataFrame, boundary_width_m: float = 90.0
) -> pd.DataFrame:
    required_cols = ["height_m", "cloud_base_m", "cloud_top_m"]
    for col in required_cols:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' is required for add_boundary_region().")
    work = df.copy()
    h = work["height_m"].to_numpy(np.float64)
    base = work["cloud_base_m"].to_numpy(np.float64)
    top = work["cloud_top_m"].to_numpy(np.float64)
    valid_geometry = np.isfinite(h) & np.isfinite(base) & np.isfinite(top)
    inside = valid_geometry & (h >= base) & (h <= top)
    dist_base = np.abs(h - base)
    dist_top = np.abs(h - top)
    dist_boundary = np.minimum(dist_base, dist_top)
    dist_boundary[~inside] = np.nan
    region = np.full(len(work), np.nan, dtype=object)
    region[inside & (dist_boundary <= boundary_width_m)] = "Near-boundary"
    region[inside & (dist_boundary > boundary_width_m)] = "Cloud interior"
    work["inside_cloud_layer"] = inside
    work["dist_to_boundary_m"] = dist_boundary
    work["boundary_region"] = region
    return work


def add_ze_vertical_gradient(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = ["profile_id", "height_m", "Ze"]
    for col in required_cols:
        if col not in df.columns:
            raise KeyError(
                f"Column '{col}' is required for add_ze_vertical_gradient()."
            )
    work = df.copy()
    work["dZe_dh"] = np.nan
    work["abs_dZe_dh"] = np.nan
    for _, sub in work.groupby("profile_id", sort=False):
        idx = sub.index.to_numpy()
        sub_local = sub.loc[idx, ["height_m", "Ze"]].copy()
        valid = np.isfinite(sub_local["height_m"].to_numpy(np.float64)) & np.isfinite(
            sub_local["Ze"].to_numpy(np.float64)
        )
        if valid.sum() < 2:
            continue
        valid_idx = sub_local.index[valid]
        ordered = sub_local.loc[valid_idx].sort_values("height_m")
        grouped = ordered.groupby("height_m", sort=True, as_index=False)["Ze"].mean()
        if len(grouped) < 2:
            continue
        h_unique = grouped["height_m"].to_numpy(np.float64)
        ze_unique = grouped["Ze"].to_numpy(np.float64)
        if np.any(np.diff(h_unique) <= 0):
            continue
        grad_unique = np.gradient(ze_unique, h_unique)
        grad_map = pd.Series(
            grad_unique, index=grouped["height_m"].to_numpy(np.float64)
        )
        grad_values = ordered["height_m"].map(grad_map).to_numpy(np.float64)
        work.loc[ordered.index, "dZe_dh"] = grad_values
        work.loc[ordered.index, "abs_dZe_dh"] = np.abs(grad_values)
    return work


def summarize_gradient_distribution(
    df: pd.DataFrame, target_name: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if "abs_dZe_dh" not in df.columns:
        raise KeyError(
            "Column 'abs_dZe_dh' is required for summarize_gradient_distribution()."
        )
    grad = pd.to_numeric(df["abs_dZe_dh"], errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    valid = grad.dropna()
    zero_mask = valid == 0.0
    summary_rows = [
        {"Target": target_name, "Metric": "count", "Value": float(valid.count())},
        {
            "Target": target_name,
            "Metric": "mean",
            "Value": float(valid.mean()) if not valid.empty else np.nan,
        },
        {
            "Target": target_name,
            "Metric": "std",
            "Value": float(valid.std()) if not valid.empty else np.nan,
        },
        {
            "Target": target_name,
            "Metric": "min",
            "Value": float(valid.min()) if not valid.empty else np.nan,
        },
        {
            "Target": target_name,
            "Metric": "25%",
            "Value": float(valid.quantile(0.25)) if not valid.empty else np.nan,
        },
        {
            "Target": target_name,
            "Metric": "50%",
            "Value": float(valid.quantile(0.5)) if not valid.empty else np.nan,
        },
        {
            "Target": target_name,
            "Metric": "75%",
            "Value": float(valid.quantile(0.75)) if not valid.empty else np.nan,
        },
        {
            "Target": target_name,
            "Metric": "90%",
            "Value": float(valid.quantile(0.9)) if not valid.empty else np.nan,
        },
        {
            "Target": target_name,
            "Metric": "95%",
            "Value": float(valid.quantile(0.95)) if not valid.empty else np.nan,
        },
        {
            "Target": target_name,
            "Metric": "99%",
            "Value": float(valid.quantile(0.99)) if not valid.empty else np.nan,
        },
        {
            "Target": target_name,
            "Metric": "max",
            "Value": float(valid.max()) if not valid.empty else np.nan,
        },
        {
            "Target": target_name,
            "Metric": "zero_count",
            "Value": float(zero_mask.sum()),
        },
        {
            "Target": target_name,
            "Metric": "zero_ratio",
            "Value": float(zero_mask.mean()) if not valid.empty else np.nan,
        },
        {
            "Target": target_name,
            "Metric": "nonzero_count",
            "Value": float((valid > 0.0).sum()),
        },
    ]
    quantile_rows = []
    for q in [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
        quantile_rows.append(
            {
                "Target": target_name,
                "Quantile": q,
                "abs_dZe_dh": float(valid.quantile(q)) if not valid.empty else np.nan,
            }
        )
    return (pd.DataFrame(summary_rows), pd.DataFrame(quantile_rows))


def add_gradient_region(
    df: pd.DataFrame, percentile: float = 75.0, use_nonzero_if_zero: bool = False
) -> Tuple[pd.DataFrame, float, str]:
    if "abs_dZe_dh" not in df.columns:
        raise KeyError("Column 'abs_dZe_dh' is required for add_gradient_region().")
    work = df.copy()
    abs_grad = work["abs_dZe_dh"].to_numpy(np.float64)
    valid = np.isfinite(abs_grad)
    if not np.any(valid):
        work["gradient_region"] = np.nan
        return (work, np.nan, "all_valid")
    valid_grad = abs_grad[valid]
    threshold = float(np.nanpercentile(valid_grad, percentile))
    threshold_source = "all_valid"
    if use_nonzero_if_zero and (not np.isfinite(threshold) or threshold <= 0.0):
        nonzero_grad = valid_grad[valid_grad > 0.0]
        if nonzero_grad.size > 0:
            threshold = float(np.nanpercentile(nonzero_grad, percentile))
            threshold_source = "nonzero_valid"
    region = np.full(len(work), np.nan, dtype=object)
    region[valid & (abs_grad >= threshold)] = "High-gradient transition"
    region[valid & (abs_grad < threshold)] = "Low-/moderate-gradient"
    work["gradient_region"] = region
    return (work, threshold, threshold_source)


def evaluate_by_region(
    df: pd.DataFrame, region_col: str, target_name: str
) -> pd.DataFrame:
    required_cols = [region_col, "y_true", "y_pred_rf", "y_pred_proposed"]
    for col in required_cols:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' is required for evaluate_by_region().")
    region_series = df[region_col]
    common_valid = (
        region_series.notna()
        & np.isfinite(df["y_true"].to_numpy(np.float64))
        & np.isfinite(df["y_pred_rf"].to_numpy(np.float64))
        & np.isfinite(df["y_pred_proposed"].to_numpy(np.float64))
    )
    work = df.loc[common_valid].copy()
    rows: List[Dict[str, object]] = []
    if region_col == "boundary_region":
        region_order = BOUNDARY_REGION_ORDER
    elif region_col == "gradient_region":
        region_order = GRADIENT_REGION_ORDER
    else:
        region_order = list(pd.unique(work[region_col]))
    model_map = {"Baseline RF": "y_pred_rf", "Proposed method": "y_pred_proposed"}
    for region in region_order:
        sub = work.loc[work[region_col] == region]
        y_true = sub["y_true"].to_numpy(np.float64)
        for model_name, pred_col in model_map.items():
            metrics = regression_metrics(y_true, sub[pred_col].to_numpy(np.float64))
            rows.append(
                {
                    "Target": target_name,
                    "Region": region,
                    "Model": model_name,
                    "N": int(metrics["N"]),
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "R2": metrics["R2"],
                    "Corr": metrics["Corr"],
                }
            )
    return pd.DataFrame(rows)


def compute_region_summary(
    df: pd.DataFrame,
    region_col: str,
    target_name: str,
    valid_label: str,
    region_order: Sequence[str],
) -> pd.DataFrame:
    required_cols = [region_col, "y_true", "y_pred_rf", "y_pred_proposed"]
    for col in required_cols:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' is required for compute_region_summary().")
    common_valid = (
        df[region_col].notna()
        & np.isfinite(df["y_true"].to_numpy(np.float64))
        & np.isfinite(df["y_pred_rf"].to_numpy(np.float64))
        & np.isfinite(df["y_pred_proposed"].to_numpy(np.float64))
    )
    work = df.loc[common_valid].copy()
    total = int(len(work))
    rows: List[Dict[str, object]] = []
    for region in region_order:
        n_region = int((work[region_col] == region).sum())
        ratio = float(n_region / total) if total > 0 else np.nan
        rows.append(
            {
                "Target": target_name,
                "Evaluation": valid_label,
                "Region": region,
                "N_region": n_region,
                "N_valid_total": total,
                "Ratio": ratio,
            }
        )
    return pd.DataFrame(rows)


def format_results_for_paper(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    out["N"] = out["N"].fillna(0).astype(int)
    out["MAE"] = out["MAE"].map(lambda x: f"{x:.4f}" if pd.notna(x) else "NaN")
    out["RMSE"] = out["RMSE"].map(lambda x: f"{x:.4f}" if pd.notna(x) else "NaN")
    out["R2"] = out["R2"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "NaN")
    out["Corr"] = out["Corr"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "NaN")
    return out


def format_summary_for_display(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    out["N_region"] = out["N_region"].fillna(0).astype(int)
    out["N_valid_total"] = out["N_valid_total"].fillna(0).astype(int)
    out["Ratio"] = out["Ratio"].map(
        lambda x: f"{100.0 * x:.2f}%" if pd.notna(x) else "NaN"
    )
    return out


def format_gradient_diagnostics_for_display(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    if "Metric" in out.columns:
        out["Value"] = out["Value"].map(lambda x: f"{x:.6e}" if pd.notna(x) else "NaN")
    if "Quantile" in out.columns:
        out["Quantile"] = out["Quantile"].map(lambda x: f"{x:.2f}")
        out["abs_dZe_dh"] = out["abs_dZe_dh"].map(
            lambda x: f"{x:.6e}" if pd.notna(x) else "NaN"
        )
    return out


def _print_table(title: str, df: pd.DataFrame) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)
    if df.empty:
        print("No valid samples or no rows generated.")
        return
    print(df.to_string(index=False))


def save_results_with_excel_sheets(
    raw_df: pd.DataFrame,
    formatted_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    csv_path: str,
    xlsx_path: str,
    extra_sheets: Optional[Dict[str, pd.DataFrame]] = None,
) -> None:
    formatted_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        formatted_df.to_excel(writer, sheet_name="formatted_for_paper", index=False)
        raw_df.to_excel(writer, sheet_name="raw_values", index=False)
        summary_df.to_excel(writer, sheet_name="region_summary", index=False)
        if extra_sheets:
            for sheet_name, sheet_df in extra_sheets.items():
                sheet_df.to_excel(writer, sheet_name=sheet_name[:31], index=False)


def run_single_target_evaluation(
    config: Dict[str, object],
    target_name: str,
    ze_threshold: float,
    boundary_width_m: float,
    gradient_percentile: float,
    use_nonzero_gradient_percentile_if_zero: bool = False,
    file_path: Optional[str] = None,
    rf_path: Optional[str] = None,
    proposed_path: Optional[str] = None,
) -> Dict[str, object]:
    if file_path:
        df_raw = load_prediction_file(file_path)
        df_std = standardize_columns(df_raw, config)
    elif rf_path and proposed_path:
        df_std = load_and_merge_prediction_pair(
            rf_path=rf_path, proposed_path=proposed_path, config=config
        )
    else:
        raise ValueError(
            f"{target_name}: please provide either file_path, or both rf_path and proposed_path."
        )
    df_boundary = add_cloud_geometry(df_std, ze_threshold=ze_threshold)
    df_boundary = add_boundary_region(df_boundary, boundary_width_m=boundary_width_m)
    boundary_results = evaluate_by_region(
        df_boundary, region_col="boundary_region", target_name=target_name
    )
    boundary_summary = compute_region_summary(
        df_boundary,
        region_col="boundary_region",
        target_name=target_name,
        valid_label="Valid in-cloud samples",
        region_order=BOUNDARY_REGION_ORDER,
    )
    df_gradient = add_ze_vertical_gradient(df_std)
    gradient_diag_summary, gradient_diag_quantiles = summarize_gradient_distribution(
        df_gradient, target_name
    )
    df_gradient, gradient_threshold, gradient_threshold_source = add_gradient_region(
        df_gradient,
        percentile=gradient_percentile,
        use_nonzero_if_zero=use_nonzero_gradient_percentile_if_zero,
    )
    gradient_results = evaluate_by_region(
        df_gradient, region_col="gradient_region", target_name=target_name
    )
    gradient_summary = compute_region_summary(
        df_gradient,
        region_col="gradient_region",
        target_name=target_name,
        valid_label="Valid gradient samples",
        region_order=GRADIENT_REGION_ORDER,
    )
    return {
        "boundary_results": boundary_results,
        "boundary_summary": boundary_summary,
        "gradient_results": gradient_results,
        "gradient_summary": gradient_summary,
        "gradient_threshold": gradient_threshold,
        "gradient_threshold_source": gradient_threshold_source,
        "gradient_diag_summary": gradient_diag_summary,
        "gradient_diag_quantiles": gradient_diag_quantiles,
    }


def run_all_evaluations(
    iwc_path: Optional[str],
    lwc_path: Optional[str],
    config_iwc: Dict[str, object],
    config_lwc: Dict[str, object],
    iwc_rf_path: Optional[str] = None,
    iwc_proposed_path: Optional[str] = None,
    lwc_rf_path: Optional[str] = None,
    lwc_proposed_path: Optional[str] = None,
    output_dir: str = OUTPUT_DIR,
    ze_threshold: float = ZE_THRESHOLD_DBZ,
    boundary_width_m: float = BOUNDARY_WIDTH_M,
    gradient_percentile: float = GRADIENT_PERCENTILE,
    use_nonzero_gradient_percentile_if_zero: bool = USE_NONZERO_GRADIENT_PERCENTILE_IF_THRESHOLD_ZERO,
) -> Dict[str, object]:
    ensure_output_dir(output_dir)
    iwc_out = run_single_target_evaluation(
        config=config_iwc,
        target_name="IWC",
        ze_threshold=ze_threshold,
        boundary_width_m=boundary_width_m,
        gradient_percentile=gradient_percentile,
        use_nonzero_gradient_percentile_if_zero=use_nonzero_gradient_percentile_if_zero,
        file_path=iwc_path,
        rf_path=iwc_rf_path,
        proposed_path=iwc_proposed_path,
    )
    lwc_out = run_single_target_evaluation(
        config=config_lwc,
        target_name="LWC",
        ze_threshold=ze_threshold,
        boundary_width_m=boundary_width_m,
        gradient_percentile=gradient_percentile,
        use_nonzero_gradient_percentile_if_zero=use_nonzero_gradient_percentile_if_zero,
        file_path=lwc_path,
        rf_path=lwc_rf_path,
        proposed_path=lwc_proposed_path,
    )
    boundary_raw = pd.concat(
        [iwc_out["boundary_results"], lwc_out["boundary_results"]], ignore_index=True
    )
    boundary_summary_raw = pd.concat(
        [iwc_out["boundary_summary"], lwc_out["boundary_summary"]], ignore_index=True
    )
    gradient_raw = pd.concat(
        [iwc_out["gradient_results"], lwc_out["gradient_results"]], ignore_index=True
    )
    gradient_summary_raw = pd.concat(
        [iwc_out["gradient_summary"], lwc_out["gradient_summary"]], ignore_index=True
    )
    boundary_formatted = format_results_for_paper(boundary_raw)
    gradient_formatted = format_results_for_paper(gradient_raw)
    boundary_csv_path = os.path.join(output_dir, BOUNDARY_CSV_NAME)
    boundary_xlsx_path = os.path.join(output_dir, BOUNDARY_XLSX_NAME)
    gradient_csv_path = os.path.join(output_dir, GRADIENT_CSV_NAME)
    gradient_xlsx_path = os.path.join(output_dir, GRADIENT_XLSX_NAME)
    save_results_with_excel_sheets(
        raw_df=boundary_raw,
        formatted_df=boundary_formatted,
        summary_df=boundary_summary_raw,
        csv_path=boundary_csv_path,
        xlsx_path=boundary_xlsx_path,
    )
    save_results_with_excel_sheets(
        raw_df=gradient_raw,
        formatted_df=gradient_formatted,
        summary_df=gradient_summary_raw,
        csv_path=gradient_csv_path,
        xlsx_path=gradient_xlsx_path,
        extra_sheets={
            "iwc_grad_diag_summary": iwc_out["gradient_diag_summary"],
            "iwc_grad_diag_quantiles": iwc_out["gradient_diag_quantiles"],
            "lwc_grad_diag_summary": lwc_out["gradient_diag_summary"],
            "lwc_grad_diag_quantiles": lwc_out["gradient_diag_quantiles"],
        },
    )
    _print_table(
        "IWC boundary evaluation results",
        format_results_for_paper(iwc_out["boundary_results"]),
    )
    _print_table(
        "LWC boundary evaluation results",
        format_results_for_paper(lwc_out["boundary_results"]),
    )
    _print_table(
        "IWC gradient evaluation results",
        format_results_for_paper(iwc_out["gradient_results"]),
    )
    _print_table(
        "LWC gradient evaluation results",
        format_results_for_paper(lwc_out["gradient_results"]),
    )
    print(
        f"\nIWC high-gradient threshold: {iwc_out['gradient_threshold']:.6e} dBZ m^-1 (source={iwc_out['gradient_threshold_source']})"
    )
    print(
        f"LWC high-gradient threshold: {lwc_out['gradient_threshold']:.6e} dBZ m^-1 (source={lwc_out['gradient_threshold_source']})"
    )
    _print_table(
        "Boundary region sample ratios",
        format_summary_for_display(boundary_summary_raw),
    )
    _print_table(
        "Gradient region sample ratios",
        format_summary_for_display(gradient_summary_raw),
    )
    _print_table(
        "IWC gradient diagnostics",
        format_gradient_diagnostics_for_display(iwc_out["gradient_diag_summary"]),
    )
    _print_table(
        "IWC gradient quantiles",
        format_gradient_diagnostics_for_display(iwc_out["gradient_diag_quantiles"]),
    )
    _print_table(
        "LWC gradient diagnostics",
        format_gradient_diagnostics_for_display(lwc_out["gradient_diag_summary"]),
    )
    _print_table(
        "LWC gradient quantiles",
        format_gradient_diagnostics_for_display(lwc_out["gradient_diag_quantiles"]),
    )
    print("\nSaved files:")
    print(f"- {boundary_csv_path}")
    print(f"- {boundary_xlsx_path}")
    print(f"- {gradient_csv_path}")
    print(f"- {gradient_xlsx_path}")
    return {
        "boundary_raw": boundary_raw,
        "boundary_summary_raw": boundary_summary_raw,
        "gradient_raw": gradient_raw,
        "gradient_summary_raw": gradient_summary_raw,
        "boundary_csv_path": boundary_csv_path,
        "boundary_xlsx_path": boundary_xlsx_path,
        "gradient_csv_path": gradient_csv_path,
        "gradient_xlsx_path": gradient_xlsx_path,
        "iwc_gradient_threshold": iwc_out["gradient_threshold"],
        "lwc_gradient_threshold": lwc_out["gradient_threshold"],
        "iwc_gradient_threshold_source": iwc_out["gradient_threshold_source"],
        "lwc_gradient_threshold_source": lwc_out["gradient_threshold_source"],
    }
