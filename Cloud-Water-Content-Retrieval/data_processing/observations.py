"""Metadata-driven Cloudnet readers and nearest-neighbour collocation.

Reconstructed from article Sections 2.2--2.4. No interpolation of observations.
Input units must be declared by the NetCDF file or by the sounding CLI.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

KEYS = ["datetime", "height_m"]


def convert(values, unit, quantity):
    """Convert documented source units to K, %, m, dBZ, or g m-3."""
    u = str(unit).strip().lower().replace("³", "3").replace("−", "-").replace("**", "^")
    u = u.replace(" ", "").replace("^", "")
    factors = {
        "water": {
            "kgm-3": 1000.0,
            "kg/m3": 1000.0,
            "gm-3": 1.0,
            "g/m3": 1.0,
            "mgm-3": 0.001,
            "mg/m3": 0.001,
        },
        "height": {"m": 1.0, "km": 1000.0},
        "humidity": {"1": 100.0, "%": 1.0, "percent": 1.0},
        "reflectivity": {"dbz": 1.0},
    }
    a = np.asarray(values, dtype=float)
    if quantity == "temperature":
        if u in ("k", "kelvin"):
            return a
        if u in ("c", "degc", "degree_celsius", "degrees_celsius", "°c"):
            return a + 273.15
    elif u in factors[quantity]:
        return a * factors[quantity][u]
    raise ValueError(
        f"Unsupported {quantity} unit {unit!r}; do not infer units from magnitude."
    )


def nearest_indices(source, query):
    """Return nearest indices in a sorted array; ties choose the earlier/lower item."""
    source = np.asarray(source)
    query = np.asarray(query)
    if len(source) == 0:
        raise ValueError("Empty matching coordinate.")
    if np.any(source[1:] < source[:-1]):
        raise ValueError("Matching coordinates must be sorted.")
    hi = np.clip(np.searchsorted(source, query), 0, len(source) - 1)
    lo = np.maximum(hi - 1, 0)
    return np.where(np.abs(query - source[lo]) <= np.abs(source[hi] - query), lo, hi)


def read_grid(path, variables, statuses=None, stride=1, reference_times=None):
    """Read a daily time-height product, retaining native time and MSL height."""
    with xr.open_dataset(path) as ds:
        if not np.issubdtype(ds.time.dtype, np.datetime64):
            raise ValueError("Time must decode using its CF units.")
        if reference_times is not None:
            native = pd.DatetimeIndex(ds.time.values).as_unit("ns").asi8
            query = pd.DatetimeIndex(reference_times).as_unit("ns").asi8
            ds = ds.isel(time=np.unique(nearest_indices(native, query)))
        elif stride != 1:
            ds = ds.isel(time=slice(None, None, int(stride)))
        hname = "height" if "height" in ds else "range"
        h = convert(ds[hname].values, ds[hname].attrs.get("units"), "height")
        if hname == "range":
            if "altitude" not in ds:
                raise ValueError("Range needs station altitude for MSL height.")
            h = h + float(
                convert(ds.altitude.values, ds.altitude.attrs.get("units"), "height")
            )
        times = pd.to_datetime(ds.time.values, utc=True)
        data = {
            "datetime": np.repeat(times, len(h)),
            "height_m": np.tile(h, len(times)),
        }
        for column, (candidates, quantity) in variables.items():
            name = next((n for n in candidates if n in ds), None)
            if name is None:
                raise ValueError(f"{Path(path).name}: no variable among {candidates}")
            value = ds[name].transpose("time", ds[hname].dims[0]).values
            value = convert(value, ds[name].attrs.get("units"), quantity)
            if statuses and column in statuses:
                flag = column.lower() + "_retrieval_status"
                if flag not in ds:
                    raise ValueError(f"Requested status QC but {flag} is missing.")
                value = np.where(
                    np.isin(ds[flag].values, statuses[column]), value, np.nan
                )
            data[column] = value.ravel()
        meta = {
            "file": Path(path).name,
            "attrs": ds.attrs,
            "variables": {n: v.attrs for n, v in ds.variables.items()},
            "height_reference": "mean sea level",
            "output_units": "m, K, %, dBZ, g m-3",
        }
    return pd.DataFrame(data), meta


def read_sounding(path, temperature_unit="K", height_unit="km"):
    """Read the recovered UWYO monthly XLSX convention (one sheet per launch)."""
    parts = []
    for sheet, df in pd.read_excel(path, sheet_name=None).items():
        required = {"datetime", "HGHT", "TEMP", "RELH"}
        if not required <= set(df):
            continue
        out = pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    df.datetime.astype(str), format="%Y%m%d%H%M%S", utc=True
                ),
                "height_m": convert(
                    pd.to_numeric(df.HGHT, errors="coerce"), height_unit, "height"
                ),
                "TEMP": convert(
                    pd.to_numeric(df.TEMP, errors="coerce"),
                    temperature_unit,
                    "temperature",
                ),
                "RELH": pd.to_numeric(df.RELH, errors="coerce"),
            }
        )
        parts.append(out)
    if not parts:
        raise ValueError("No sounding profile sheets with the expected columns.")
    return pd.concat(parts, ignore_index=True).dropna(subset=["height_m"])


def match_nearest(
    reference, predictor, columns, time_tolerance_s=60, height_tolerance_m=30
):
    """Match to native predictor profiles, applying BOTH tolerances without interpolation."""
    ref = reference.copy().reset_index(drop=True)
    pred = predictor.sort_values(KEYS)
    pt = pd.DatetimeIndex(pred.datetime.unique()).sort_values()
    rt = pd.DatetimeIndex(ref.datetime)
    ti = nearest_indices(pt.as_unit("ns").asi8, rt.as_unit("ns").asi8)
    matched_times = pt[ti]
    dt = np.abs((matched_times - rt).total_seconds().to_numpy())
    out = ref.copy()
    for col in columns:
        out[col] = np.nan
    dh = np.full(len(ref), np.nan)
    # Work once per predictor profile; retain distances for the audit.
    for time, ids in (
        pd.Series(np.arange(len(ref))).groupby(matched_times).groups.items()
    ):
        ids = np.asarray(ids)
        p = pred[pred.datetime == time].sort_values("height_m")
        h = p.height_m.to_numpy()
        hi = nearest_indices(h, ref.height_m.to_numpy()[ids])
        dh[ids] = np.abs(h[hi] - ref.height_m.to_numpy()[ids])
        valid = (dt[ids] <= time_tolerance_s) & (dh[ids] <= height_tolerance_m)
        out.loc[ids[valid], columns] = p.iloc[hi[valid]][columns].to_numpy()
    out["match_dt_s"] = dt
    out["match_dh_m"] = dh
    return out


def quality_control(df, target):
    """Apply article Section 2.3.4 and non-negative physical target checks."""
    out = df.copy()
    counts = {"input": len(out)}
    checks = [
        (
            "finite",
            np.isfinite(out[["height_m", "TEMP", "RELH", "Reflectivity", target]]).all(
                axis=1
            ),
        ),
        ("nonnegative_target", out[target] >= 0),
        ("temperature_173_15_to_323_15_K", out.TEMP.between(173.15, 323.15)),
        ("humidity_0_to_100_percent", out.RELH.between(0, 100)),
        ("reflectivity_at_least_minus40_dBZ", out.Reflectivity >= -40),
    ]
    for name, mask in checks:
        out = out.loc[mask.reindex(out.index)].copy()
        counts[name] = len(out)
    out["Height_km"] = out.height_m / 1000
    if out.duplicated(KEYS).any():
        raise ValueError("Duplicate target coordinates need explicit resolution.")
    return out.sort_values(KEYS).reset_index(drop=True), counts


def read_csv(path):
    out = pd.read_csv(path)
    out["datetime"] = pd.to_datetime(out.datetime, utc=True)
    return out
