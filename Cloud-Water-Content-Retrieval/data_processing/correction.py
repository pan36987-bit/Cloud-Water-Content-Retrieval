"""Article Eqs. (1)--(5), reconstructed with fold-local height-mean bias.

RF settings, fold count and unseen-height fallback must be supplied explicitly:
the journal does not specify them. No settings are taken from a thesis.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold


class ThermodynamicCorrection:
    """Fit mean height bias and state-dependent RF residual for T and RH."""

    def __init__(self, rf_parameters, seed=42):
        self.rf_parameters, self.seed = rf_parameters, seed

    def _bias(self, h, variable):
        levels, values = self.bias_[variable]
        from .observations import nearest_indices

        # The article defines the bias at height levels, not 100-m bins.
        # Nearest fitted level at an unseen height is an explicit runtime choice.
        return values[nearest_indices(levels, np.asarray(h))]

    def fit(self, pairs):
        self.bias_, self.models_ = {}, {}
        self.training_profiles_ = sorted(pairs.datetime.astype(str).unique().tolist())
        for variable in ["TEMP", "RELH"]:
            p = pairs.dropna(subset=[variable, variable + "_RS", "height_m"])
            if len(p) == 0:
                raise ValueError(f"No valid pairs for {variable}")
            delta = p[variable] - p[variable + "_RS"]
            bias = (
                pd.Series(delta.to_numpy())
                .groupby(p.height_m.to_numpy())
                .mean()
                .sort_index()
            )
            self.bias_[variable] = (bias.index.to_numpy(), bias.to_numpy())
            raw = p[variable].to_numpy()
            xb = raw - self._bias(p.height_m, variable)
            model = RandomForestRegressor(
                **self.rf_parameters, random_state=self.seed, n_jobs=1
            )
            model.fit(np.column_stack([p.height_m, raw, xb]), p[variable + "_RS"] - xb)
            self.models_[variable] = model
        return self

    def predict(self, frame):
        out = frame.copy()
        for variable in ["TEMP", "RELH"]:
            raw = out[variable].to_numpy()
            xb = raw - self._bias(out.height_m, variable)
            valid = np.isfinite(np.column_stack([out.height_m, raw, xb])).all(axis=1)
            value = np.full(len(out), np.nan)
            value[valid] = xb[valid] + self.models_[variable].predict(
                np.column_stack([out.height_m, raw, xb])[valid]
            )
            out[variable] = value
        # No clipping to improve scores: subsequent QC removes out-of-range values.
        return out


def grouped_evaluation(pairs, folds=3, **kwargs):
    """Out-of-fold evaluation; both height bias AND RF fit only on training folds."""
    from analysis.metrics import metrics

    p = pairs.dropna(subset=["TEMP", "TEMP_RS", "RELH", "RELH_RS"]).reset_index(
        drop=True
    )
    groups = p.datetime.astype(str).to_numpy()
    cv = GroupKFold(n_splits=folds)
    prediction = p.copy()
    audit = []
    for fold, (tr, va) in enumerate(cv.split(p, groups=groups)):
        model = ThermodynamicCorrection(**kwargs).fit(p.iloc[tr])
        prediction.loc[va, ["TEMP", "RELH"]] = model.predict(p.iloc[va])[
            ["TEMP", "RELH"]
        ].to_numpy()
        audit.append(
            {
                "fold": fold,
                "train_profiles": sorted(set(groups[tr])),
                "validation_profiles": sorted(set(groups[va])),
            }
        )
    rows = []
    for var in ["TEMP", "RELH"]:
        for stage, pred in [("before", p[var]), ("after_oof", prediction[var])]:
            rows.append(
                {"variable": var, "stage": stage, **metrics(p[var + "_RS"], pred)}
            )
    return pd.DataFrame(rows), prediction, audit
