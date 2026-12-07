"""Grouped out-of-fold tree stacking; published and recovered local variants."""

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from . import local_settings


class ProfileStacking:
    def __init__(self, variant="paper", seed=42, folds=3, quick=False, ridge_alpha=1.0):
        self.variant, self.seed, self.folds, self.quick, self.ridge_alpha = (
            variant,
            seed,
            folds,
            quick,
            ridge_alpha,
        )

    def _templates(self):
        if self.variant == "paper":
            # Eq. (21) is explicit. Remaining RF settings inherit the Table 2
            # baseline here, an author-unconfirmed reconstruction choice.
            return [
                RandomForestRegressor(
                    n_estimators=10 if self.quick else n,
                    max_depth=d,
                    min_samples_leaf=5,
                    max_features="sqrt",
                    random_state=self.seed,
                    n_jobs=1,
                )
                for n, d in [(100, 10), (200, 15), (300, 20), (400, 25), (500, 30)]
            ]
        params = [
            dict(local_settings.RF_STRONG_PARAMS),
            dict(local_settings.ET_STRONG_PARAMS),
            dict(local_settings.HGB_PARAMS),
        ]
        for p in params:
            p["random_state"] = self.seed
        if self.quick:
            params[0]["n_estimators"] = params[1]["n_estimators"] = 10
            params[2]["max_iter"] = 20
        return [
            RandomForestRegressor(**params[0]),
            ExtraTreesRegressor(**params[1]),
            HistGradientBoostingRegressor(**params[2]),
        ]

    def fit(self, x, y, groups):
        self.fold_audit_ = []
        self.base_templates_ = self._templates()
        oof = np.full((len(y), len(self.base_templates_)), np.nan)
        for fold, (tr, va) in enumerate(GroupKFold(self.folds).split(x, y, groups)):
            self.fold_audit_.append(
                {
                    "fold": fold,
                    "train_profiles": sorted(set(groups[tr])),
                    "validation_profiles": sorted(set(groups[va])),
                }
            )
            assert not set(groups[tr]) & set(groups[va])
            for j, template in enumerate(self.base_templates_):
                model = clone(template).fit(x[tr], y[tr])
                oof[va, j] = model.predict(x[va])
        if not np.isfinite(oof).all():
            raise ValueError("Incomplete OOF predictions.")
        self.meta_ = Ridge(alpha=self.ridge_alpha).fit(oof, y)
        self.oof_prediction_ = self.meta_.predict(oof)
        self.bases_ = [clone(m).fit(x, y) for m in self.base_templates_]
        return self

    def predict(self, x):
        return self.meta_.predict(np.column_stack([m.predict(x) for m in self.bases_]))


class ResidualRefinement:
    """Candidate RF VCR from Eqs. (31)--(32), NOT recovered final VCR settings.

    Depth, tree count and smoothing window require author confirmation. Smoothing
    is a centred mean in log space. This choice is explicitly unverified.
    """

    def __init__(self, trees=100, depth=6, window=3, seed=42):
        if window < 1 or window % 2 != 1:
            raise ValueError("VCR window must be positive and odd.")
        self.window = window
        self.model = RandomForestRegressor(
            n_estimators=trees,
            max_depth=depth,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=1,
        )

    def fit(self, x, y, initial):
        self.model.fit(x, y - initial)
        return self

    def predict(self, df, x, initial):
        import pandas as pd

        result = initial + self.model.predict(x)
        for _, ids in df.groupby("datetime", sort=False).indices.items():
            ids = np.asarray(ids)[np.argsort(df.Height_km.to_numpy()[ids])]
            result[ids] = (
                pd.Series(result[ids])
                .rolling(self.window, center=True, min_periods=1)
                .mean()
            )
        return result
