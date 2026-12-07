"""Metrics on unfiltered physical values; water-content output is g m-3."""

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score


def metrics(reference, prediction):
    y, p = np.asarray(reference, dtype=float), np.asarray(prediction, dtype=float)
    if y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError(
            "Metric inputs must have equal shape and contain only finite values."
        )
    if y.size == 0:
        raise ValueError("No evaluation samples.")
    return {
        "N": int(y.size),
        "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
        "MAE": float(mean_absolute_error(y, p)),
        "R2": float(r2_score(y, p)) if y.size > 1 and np.var(y) > 0 else None,
        "Corr": float(np.corrcoef(y, p)[0, 1])
        if y.size > 1 and np.std(y) > 0 and np.std(p) > 0
        else None,
    }


def height_metrics(frame, target):
    rows = []
    edges = [0, 3, 6, 9, 12] if target == "IWC" else [0, 2, 4, 6, 12]
    for low, high in zip(edges[:-1], edges[1:]):
        d = frame[frame.Height_km.ge(low) & frame.Height_km.lt(high)]
        if len(d):
            rows.append(
                {
                    "height_low_km": low,
                    "height_high_km": high,
                    **metrics(d.reference_g_m3, d.prediction_g_m3),
                }
            )
    import pandas as pd

    return pd.DataFrame(rows)
