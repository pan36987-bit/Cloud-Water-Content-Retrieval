"""Train, predict and evaluate independent LWC/IWC retrieval models."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split

from analysis.metrics import height_metrics, metrics
from data_processing.features import build_features
from data_processing.observations import read_csv
from models.stacking import ProfileStacking, ResidualRefinement


def save_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2, default=str, allow_nan=False), encoding="utf-8"
    )


def read_retrieval(path, target, require_target=True):
    """Read a prepared CSV and validate its units, coordinates and finite values."""
    df = read_csv(path).sort_values(["datetime", "Height_km"]).reset_index(drop=True)
    columns = ["Height_km", "TEMP", "RELH", "Reflectivity"] + (
        [target] if require_target else []
    )
    if not np.isfinite(df[columns].to_numpy()).all():
        raise ValueError("Non-finite input; run QC first.")
    if df.duplicated(["datetime", "Height_km"]).any():
        raise ValueError("Duplicate time-height points.")
    if not df.TEMP.between(173.15, 323.15).all():
        raise ValueError("Temperature must be Kelvin, after documented QC.")
    if not df.RELH.between(0, 100).all():
        raise ValueError("Humidity must be percent after QC.")
    if require_target and (df[target] < 0).any():
        raise ValueError("Negative targets.")
    return df


def make_split(df, seed=42, scheme="profile_random", purge_hours=0):
    """Split complete profiles and record temporal separation between subsets."""
    keys = np.array(sorted(df.datetime.astype(str).unique()))
    if len(keys) < 8:
        raise ValueError("At least 8 complete profiles required.")
    if scheme == "profile_random":
        tr, te = train_test_split(keys, test_size=0.2, random_state=seed)
    elif scheme == "chronological":
        n = int(len(keys) * 0.8)
        tr, te = keys[:n], keys[n:]
        cutoff = pd.Timestamp(te[0]) - pd.Timedelta(hours=purge_hours)
        tr = np.array([g for g in tr if pd.Timestamp(g) < cutoff])
    else:
        raise ValueError("Unknown split scheme.")
    groups = df.datetime.astype(str).to_numpy()
    if set(tr) & set(te):
        raise ValueError("Profile leakage.")
    train = np.flatnonzero(np.isin(groups, tr))
    test = np.flatnonzero(np.isin(groups, te))
    from data_processing.observations import nearest_indices

    train_time = np.sort(pd.DatetimeIndex(tr).as_unit("ns").asi8)
    test_time = pd.DatetimeIndex(te).as_unit("ns").asi8
    distances = (
        np.abs(test_time - train_time[nearest_indices(train_time, test_time)]) / 1e9
    )
    audit = {
        "scheme": scheme,
        "seed": seed,
        "train_profiles": sorted(tr.tolist()),
        "test_profiles": sorted(te.tolist()),
        "N_train": len(train),
        "N_test": len(test),
        "minimum_train_test_time_separation_s": float(distances.min()),
        "test_profiles_with_training_profile_within_60s": int((distances <= 60).sum()),
        "limitation": "A random profile split does not ensure independent weather events.",
    }
    return train, test, audit


def fit_model(df, train_idx, cfg, output):
    """Fit one configured retrieval model using only the selected training rows."""
    method = cfg["method"]
    variant = cfg.get("variant", "paper")
    x, names = build_features(
        df,
        variant=variant,
        vse=cfg.get("vse", True),
        geometry=cfg.get("geometry", False),
        sources=cfg.get("sources"),
    )
    scale = cfg.get("log_scale", 1000.0)
    if scale not in (1.0, 1000.0):
        raise ValueError("log_scale must be documented as 1 or 1000.")
    y = np.log1p(df[cfg["target"]].to_numpy() * scale)
    groups = df.datetime.astype(str).to_numpy()
    tr = train_idx
    seed = cfg.get("seed", 42)
    quick = cfg.get("quick", False)
    if method == "pas":
        model = ProfileStacking(
            variant, seed, cfg.get("folds", 3), quick, cfg.get("ridge_alpha", 1.0)
        )
    elif method == "mlr":
        model = LinearRegression()
    elif method == "ridge":
        model = Ridge(alpha=1.0)
    elif method in ["rf", "et"]:
        cls = RandomForestRegressor if method == "rf" else ExtraTreesRegressor
        model = cls(
            n_estimators=20 if quick else 300,
            max_depth=20,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=seed,
            n_jobs=1,
        )
        if variant == "local" and method == "rf":
            from models.local_settings import RF_SMALL_PARAMS

            model = cls(**dict(RF_SMALL_PARAMS, n_estimators=20 if quick else 120))
    elif method == "hgb":
        model = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_depth=10,
            max_iter=20 if quick else 300,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        )
    elif method in ["mlp", "lstm"]:
        from models.neural import NeuralRegressor

        model = NeuralRegressor(method, epochs=2 if quick else 100, seed=seed)
    else:
        raise ValueError("Unknown model method.")
    if method == "pas":
        model.fit(x[tr], y[tr], groups[tr])
    elif method in ["mlp", "lstm"]:
        model.fit(x[tr], y[tr], groups[tr])
    else:
        model.fit(x[tr], y[tr])

    def pred(xx, gg):
        return model.predict(xx, gg) if method in ["mlp", "lstm"] else model.predict(xx)

    refinement = None
    if cfg.get("refinement") == "rf_candidate":
        if not cfg.get("reconstruction_acknowledged"):
            raise ValueError("RF VCR is a candidate with unresolved settings.")
        settings = cfg["refinement_settings"]
        refinement = ResidualRefinement(**settings, seed=seed)
        # Article Eq. (32): training residual from the fitted PAS. In-sample
        # residual training is preserved explicitly, not described as nested OOF.
        refinement.fit(x[tr], y[tr], pred(x[tr], groups[tr]))
    elif cfg.get("refinement") == "local_cnn":
        if variant != "local":
            raise ValueError("Local CNN belongs only to the recovered variant.")
        import torch

        from models import local_vcr

        torch.manual_seed(seed)
        torch.set_num_threads(1)
        local_vcr.VCR_EPOCHS = 2 if quick else 18
        initial = pred(x, groups)
        xseq = np.column_stack([initial, x])
        refinement = local_vcr.train_vcr(df, xseq, y, tr, str(output))
    return {"model": model, "refinement": refinement, "config": cfg, "features": names}


def predict_bundle(bundle, df):
    """Predict complete input profiles and return water content in g m-3."""
    cfg = bundle["config"]
    method = cfg["method"]
    x, names = build_features(
        df,
        variant=cfg.get("variant", "paper"),
        vse=cfg.get("vse", True),
        geometry=cfg.get("geometry", False),
        sources=cfg.get("sources"),
    )
    if names != bundle["features"]:
        raise ValueError("Feature schema differs from fitted model.")
    groups = df.datetime.astype(str).to_numpy()
    initial = (
        bundle["model"].predict(x, groups)
        if method in ["mlp", "lstm"]
        else bundle["model"].predict(x)
    )
    if cfg.get("refinement") == "rf_candidate":
        initial = bundle["refinement"].predict(df, x, initial)
    elif cfg.get("refinement") == "local_cnn":
        from models.local_vcr import predict_vcr

        initial = predict_vcr(
            df,
            bundle["refinement"],
            np.column_stack([initial, x]),
            initial,
            np.arange(len(df)),
        )
    return np.maximum(np.expm1(initial), 0) / cfg.get("log_scale", 1000.0)


def evaluate_output(df, pred, target, output):
    """Save aligned point predictions and physical-space evaluation metrics."""
    output = Path(output)
    result = df[["datetime", "Height_km", "TEMP", "RELH", "Reflectivity"]].copy()
    result["reference_g_m3"] = df[target].to_numpy()
    result["prediction_g_m3"] = pred
    result.to_csv(output / "predictions.csv", index=False)
    score = metrics(result.reference_g_m3, result.prediction_g_m3)
    save_json(output / "metrics.json", dict(score, unit="g m-3", target=target))
    height_metrics(result, target).to_csv(output / "height_metrics.csv", index=False)
    print(target, score, flush=True)
    return score


def train(config_path):
    """Run the configured split, training, serialization and held-out evaluation."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if cfg.get("target_unit") != "g_m3":
        raise ValueError("Prepared CSV targets must explicitly be in g_m3.")
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=False)
    df = read_retrieval(cfg["input"], cfg["target"])
    if cfg.get("max_profiles"):
        keys = df.datetime.unique()[: cfg["max_profiles"]]
        df = df[df.datetime.isin(keys)].reset_index(drop=True)
    tr, te, audit = make_split(
        df,
        cfg.get("seed", 42),
        cfg.get("split", "profile_random"),
        cfg.get("purge_hours", 0),
    )
    save_json(out / "split.json", audit)
    bundle = fit_model(df, tr, cfg, out)
    joblib.dump(bundle, out / "model.joblib")
    test = df.iloc[te].reset_index(drop=True)
    score = evaluate_output(test, predict_bundle(bundle, test), cfg["target"], out)
    if hasattr(bundle["model"], "fold_audit_"):
        save_json(out / "stacking_folds.json", bundle["model"].fold_audit_)
    clean_cfg = {k: v for k, v in cfg.items() if k not in ["input", "output"]}
    save_json(
        out / "run.json",
        {
            "config": clean_cfg,
            "input_file": Path(cfg["input"]).name,
            "input_sha256": hashlib.sha256(Path(cfg["input"]).read_bytes()).hexdigest(),
            "python": platform.python_version(),
            "dependencies": {
                p: importlib.metadata.version(p)
                for p in [
                    "numpy",
                    "pandas",
                    "scipy",
                    "scikit-learn",
                    "joblib",
                    "xarray",
                    "netCDF4",
                    "matplotlib",
                ]
            },
            "feature_names": bundle["features"],
            "status": "small_real_data_validation"
            if cfg.get("quick")
            else "new_run_not_original_published_results",
        },
    )
    return bundle, score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--config", required=True)
    pr = sub.add_parser("predict")
    pr.add_argument("--model", required=True)
    pr.add_argument("--input", required=True)
    pr.add_argument("--output", required=True)
    pr.add_argument("--evaluate", action="store_true")
    a = p.parse_args()
    if a.command == "train":
        train(a.config)
    else:
        bundle = joblib.load(a.model)
        target = bundle["config"]["target"]
        df = read_retrieval(a.input, target, require_target=a.evaluate)
        out = Path(a.output)
        out.mkdir(parents=True, exist_ok=False)
        pred = predict_bundle(bundle, df)
        if a.evaluate:
            evaluate_output(df, pred, target, out)
        else:
            result = df[["datetime", "Height_km"]].copy()
            result["prediction_g_m3"] = pred
            result.to_csv(out / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
