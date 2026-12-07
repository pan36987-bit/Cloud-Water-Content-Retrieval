"""Scientific invariants: units, thresholds, leakage boundaries, reload and features."""

import numpy as np
import pandas as pd
import pytest

from data_processing.correction import grouped_evaluation
from data_processing.features import build_features
from data_processing.observations import convert, match_nearest
from experiments.retrieval import make_split
from models.stacking import ProfileStacking


def fixture():
    """Synthetic plumbing fixture, never used as a scientific result."""
    t = pd.date_range("2025-01-01", periods=20, freq="h", tz="UTC")
    h = np.tile([0.3, 0.6, 0.9, 1.2], 20)
    df = pd.DataFrame(
        {
            "datetime": np.repeat(t, 4),
            "Height_km": h,
            "height_m": h * 1000,
            "TEMP": 280 - h * 5,
            "RELH": 60 + h,
            "Reflectivity": -30 + h * 2,
            "IWC": 0.01 + h * 0.001,
        }
    )
    return df


def test_physical_units():
    assert convert([1], "kg m-3", "water")[0] == 1000
    assert convert([1], "mg m-3", "water")[0] == 0.001
    assert convert([0.8], "1", "humidity")[0] == 80
    assert convert([0], "degC", "temperature")[0] == 273.15
    with pytest.raises(ValueError):
        convert([1], "unknown", "water")


def test_both_matching_thresholds_are_inclusive():
    t = pd.Timestamp("2025-01-01", tz="UTC")
    ref = pd.DataFrame({"datetime": [t] * 3, "height_m": [100, 100, 100]})
    for seconds, height, accepted in [
        (60, 130, True),
        (60.001, 130, False),
        (60, 130.001, False),
    ]:
        pred = pd.DataFrame(
            {
                "datetime": [t + pd.Timedelta(seconds=seconds)],
                "height_m": [height],
                "v": [1.0],
            }
        )
        result = match_nearest(ref, pred, ["v"])
        assert result.v.notna().all() == accepted


def test_features_never_use_target_or_another_profile():
    df = fixture()
    x, names = build_features(df, geometry=True)
    changed = df.copy()
    changed["IWC"] = 999
    np.testing.assert_array_equal(x, build_features(changed, geometry=True)[0])
    changed = df.copy()
    changed.loc[4:, "TEMP"] += 100
    np.testing.assert_array_equal(x[:4], build_features(changed, geometry=True)[0][:4])
    a, n = build_features(df, sources=["Ze", "RH", "H"])
    assert not any("T" in k and "Ze" not in k for k in n)
    assert x.shape == (80, 21)


def test_grouped_split_and_stacking():
    df = fixture()
    tr, te, audit = make_split(df)
    groups = df.datetime.astype(str).to_numpy()
    assert not set(groups[tr]) & set(groups[te])
    x, _ = build_features(df)
    m = ProfileStacking(quick=True).fit(
        x[tr], np.log1p(df.IWC.to_numpy()[tr] * 1000), groups[tr]
    )
    assert all(
        not set(f["train_profiles"]) & set(f["validation_profiles"])
        for f in m.fold_audit_
    )
    assert np.isfinite(m.predict(x[te])).all()


def test_correction_bias_is_fitted_inside_each_fold():
    df = fixture()
    df["TEMP_RS"] = df.TEMP - 2
    df["RELH_RS"] = df.RELH - 5
    table, pred, audit = grouped_evaluation(df, rf_parameters={"n_estimators": 10})
    assert all(
        not set(f["train_profiles"]) & set(f["validation_profiles"]) for f in audit
    )
    assert table.loc[table.stage == "after_oof", "RMSE"].max() < 1e-9


def test_rs_gradient_endpoints_and_two_gate_profile():
    df = fixture().iloc[:4].copy()
    df["Height_km"] = [0.0, 1.0, 2.0, 4.0]
    df["Reflectivity"] = [0.0, 1.0, 4.0, 16.0]
    x, names = build_features(df, variant="paper")
    np.testing.assert_allclose(x[:, names.index("dZEdh")], [1.0, 2.0, 5.0, 6.0])
    short = df.iloc[:2].copy()
    x, names = build_features(short, variant="paper")
    np.testing.assert_allclose(x[:, names.index("dZEdh")], [1.0, 1.0])


def test_recovered_rs_boundary_definition():
    from analysis.recovered_regions import add_boundary_region, add_cloud_geometry

    frame = pd.DataFrame(
        {
            "profile_id": ["a"] * 7,
            "height_m": [0.0, 60.0, 90.0, 91.0, 120.0, 200.0, 300.0],
            "Ze": [-30.0] * 7,
            "y_true": [0.01] * 7,
            "y_pred_rf": [0.02] * 7,
            "y_pred_proposed": [0.01] * 7,
        }
    )
    region = add_boundary_region(
        add_cloud_geometry(frame, ze_threshold=-40), boundary_width_m=90
    )
    assert region.boundary_region.tolist() == [
        "Near-boundary",
        "Near-boundary",
        "Near-boundary",
        "Cloud interior",
        "Cloud interior",
        "Cloud interior",
        "Near-boundary",
    ]
