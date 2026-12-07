"""Recovered local feature implementation. See provenance/file_mapping.csv.

The local variant uses 11 base columns, clipping and a -35 dBZ geometry
threshold. It differs from the published four-variable baseline.
"""

import numpy as np
import pandas as pd

CLIP_ZE = True
ZE_CLIP_RANGE = (-45.0, 25.0)
VW_WINDOW = 7
ZE_CLOUD_THRESHOLD = -35.0


# Recovered from ggggg.py, lines 216-219
def clip_ze(ze):
    if not CLIP_ZE:
        return ze
    return np.clip(ze, ZE_CLIP_RANGE[0], ZE_CLIP_RANGE[1])


# Recovered from ggggg.py, lines 455-477
def build_base_features(df: pd.DataFrame):
    h = df["Height_km"].to_numpy(np.float64)
    t = df["TEMP"].to_numpy(np.float64)
    rh = df["RELH"].to_numpy(np.float64)
    ze = clip_ze(df["Reflectivity"].to_numpy(np.float64))

    tC = t - 273.15
    rhf = rh / 100.0
    zlin = np.power(10.0, ze / 10.0)

    X = np.column_stack(
        [
            ze,
            t,
            rh,
            h,
            ze * ze,
            np.log1p(np.maximum(zlin, 0.0)),
            ze * h,
            ze * tC,
            ze * rhf,
            tC * h,
            rhf * h,
        ]
    ).astype(np.float64)

    cols = [
        "Ze",
        "T",
        "RH",
        "H",
        "Ze2",
        "log1pZlin",
        "ZeH",
        "ZeTC",
        "ZeRHf",
        "TC_H",
        "RHf_H",
    ]
    return X, cols


# Recovered from ggggg.py, lines 479-513
def build_vs_features(df: pd.DataFrame):
    key = df["datetime"].astype(str).values
    h = df["Height_km"].to_numpy(np.float64)
    t = df["TEMP"].to_numpy(np.float64)
    rh = df["RELH"].to_numpy(np.float64)
    ze = clip_ze(df["Reflectivity"].to_numpy(np.float64))

    dTdh = np.zeros(len(df), dtype=np.float64)
    dRHdh = np.zeros(len(df), dtype=np.float64)
    dZEdh = np.zeros(len(df), dtype=np.float64)

    df_idx = np.arange(len(df))
    for k in np.unique(key):
        ids = df_idx[key == k]
        if ids.size < 3:
            continue
        order = np.argsort(h[ids])
        ids2 = ids[order]
        hh = h[ids2]

        def central_grad(arr):
            out = np.zeros_like(arr, dtype=np.float64)
            dh = np.maximum(hh[2:] - hh[:-2], 1e-6)
            out[1:-1] = (arr[2:] - arr[:-2]) / dh
            out[0] = out[1]
            out[-1] = out[-2]
            return out

        dTdh[ids2] = central_grad(t[ids2])
        dRHdh[ids2] = central_grad(rh[ids2])
        dZEdh[ids2] = central_grad(ze[ids2])

    Xvs = np.column_stack([dTdh, dRHdh, dZEdh, np.abs(dZEdh)]).astype(np.float64)
    cols = ["dTdh", "dRHdh", "dZEdh", "abs_dZEdh"]
    return Xvs, cols


# Recovered from ggggg.py, lines 515-531
def _rolling_stats_1d(arr, window):
    n = len(arr)
    w = int(window)
    half = w // 2
    mean = np.zeros(n, dtype=np.float64)
    sd = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        x = arr[lo:hi]
        x = x[np.isfinite(x)]
        if x.size == 0:
            mean[i] = 0.0
            sd[i] = 0.0
        else:
            mean[i] = float(np.mean(x))
            sd[i] = float(np.std(x))
    return mean, sd


# Recovered from ggggg.py, lines 533-561
def build_vw_features(df: pd.DataFrame, window=7):
    key = df["datetime"].astype(str).values
    h = df["Height_km"].to_numpy(np.float64)
    t = df["TEMP"].to_numpy(np.float64)
    rh = df["RELH"].to_numpy(np.float64)
    ze = clip_ze(df["Reflectivity"].to_numpy(np.float64))

    mZe = np.zeros(len(df))
    sZe = np.zeros(len(df))
    mT = np.zeros(len(df))
    sT = np.zeros(len(df))
    mRH = np.zeros(len(df))
    sRH = np.zeros(len(df))

    df_idx = np.arange(len(df))
    for k in np.unique(key):
        ids = df_idx[key == k]
        if ids.size < 2:
            continue
        order = np.argsort(h[ids])
        ids2 = ids[order]

        mean, sd = _rolling_stats_1d(ze[ids2], window)
        mZe[ids2], sZe[ids2] = mean, sd
        mean, sd = _rolling_stats_1d(t[ids2], window)
        mT[ids2], sT[ids2] = mean, sd
        mean, sd = _rolling_stats_1d(rh[ids2], window)
        mRH[ids2], sRH[ids2] = mean, sd

    Xvw = np.column_stack([mZe, sZe, mT, sT, mRH, sRH]).astype(np.float64)
    cols = [
        "vw_Ze_mean",
        "vw_Ze_std",
        "vw_T_mean",
        "vw_T_std",
        "vw_RH_mean",
        "vw_RH_std",
    ]
    return Xvw, cols


# Recovered from ggggg.py, lines 563-585
def build_profile_rel_features(df: pd.DataFrame):
    key = df["datetime"].astype(str).values
    h = df["Height_km"].to_numpy(np.float64)
    ze = clip_ze(df["Reflectivity"].to_numpy(np.float64))

    h_rel = np.zeros(len(df), dtype=np.float64)
    ze_anom = np.zeros(len(df), dtype=np.float64)

    df_idx = np.arange(len(df))
    for k in np.unique(key):
        ids = df_idx[key == k]
        if ids.size < 2:
            continue
        hh = h[ids]
        z = ze[ids]
        hmin, hmax = float(np.min(hh)), float(np.max(hh))
        denom = max(hmax - hmin, 1e-6)
        h_rel[ids] = (hh - hmin) / denom
        ze_anom[ids] = z - float(np.mean(z))

    Xpr = np.column_stack([h_rel, ze_anom]).astype(np.float64)
    cols = ["h_rel_profile", "Ze_anom_profile"]
    return Xpr, cols


# Recovered from ggggg.py, lines 587-646
def build_pgf(df: pd.DataFrame):
    key = df["datetime"].astype(str).values
    h = df["Height_km"].to_numpy(np.float64)
    ze = clip_ze(df["Reflectivity"].to_numpy(np.float64))
    t = df["TEMP"].to_numpy(np.float64)
    rh = df["RELH"].to_numpy(np.float64)

    cloud_base = np.zeros(len(df), dtype=np.float64)
    cloud_top = np.zeros(len(df), dtype=np.float64)
    thickness = np.zeros(len(df), dtype=np.float64)
    dist2base = np.zeros(len(df), dtype=np.float64)
    dist2top = np.zeros(len(df), dtype=np.float64)

    prof_ze_mean = np.zeros(len(df), dtype=np.float64)
    prof_ze_max = np.zeros(len(df), dtype=np.float64)
    prof_t_mean = np.zeros(len(df), dtype=np.float64)
    prof_rh_mean = np.zeros(len(df), dtype=np.float64)

    df_idx = np.arange(len(df))
    for k in np.unique(key):
        ids = df_idx[key == k]
        if ids.size < 2:
            continue
        order = np.argsort(h[ids])
        ids2 = ids[order]
        hh = h[ids2]
        zz = ze[ids2]
        tt = t[ids2]
        rr = rh[ids2]

        mask_cloud = zz >= ZE_CLOUD_THRESHOLD
        if np.any(mask_cloud):
            base = float(hh[np.argmax(mask_cloud)])
            top = float(hh[len(hh) - 1 - np.argmax(mask_cloud[::-1])])
        else:
            base = float(np.min(hh))
            top = float(np.max(hh))
        thick = max(top - base, 0.0)

        cloud_base[ids2] = base
        cloud_top[ids2] = top
        thickness[ids2] = thick
        dist2base[ids2] = hh - base
        dist2top[ids2] = top - hh

        prof_ze_mean[ids2] = float(np.mean(zz))
        prof_ze_max[ids2] = float(np.max(zz))
        prof_t_mean[ids2] = float(np.mean(tt))
        prof_rh_mean[ids2] = float(np.mean(rr))

    Xpgf = np.column_stack(
        [
            cloud_base,
            cloud_top,
            thickness,
            dist2base,
            dist2top,
            prof_ze_mean,
            prof_ze_max,
            prof_t_mean,
            prof_rh_mean,
        ]
    ).astype(np.float64)

    cols = [
        "cloud_base_km",
        "cloud_top_km",
        "cloud_thickness_km",
        "dist2base_km",
        "dist2top_km",
        "prof_Ze_mean",
        "prof_Ze_max",
        "prof_T_mean",
        "prof_RH_mean",
    ]
    return Xpgf, cols


# Recovered from ggggg.py, lines 648-661
def build_features(
    df: pd.DataFrame, use_vw=True, use_vs=True, use_rel=True, use_pgf=False
):
    Xb, cb = build_base_features(df)
    Xs = [Xb]
    cols = cb[:]

    if use_vs:
        Xvs, cvs = build_vs_features(df)
        Xs.append(Xvs)
        cols += cvs
    if use_vw:
        Xvw, cvw = build_vw_features(df, window=VW_WINDOW)
        Xs.append(Xvw)
        cols += cvw
    if use_rel:
        Xpr, cpr = build_profile_rel_features(df)
        Xs.append(Xpr)
        cols += cpr
    if use_pgf:
        Xpgf, cpgf = build_pgf(df)
        Xs.append(Xpgf)
        cols += cpgf

    return np.concatenate(Xs, axis=1), cols
