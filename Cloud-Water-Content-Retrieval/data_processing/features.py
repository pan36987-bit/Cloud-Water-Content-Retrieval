"""Published VSE/geometry equations with explicit source-variable dependencies.

Paper branch: four native predictors, no undocumented reflectivity clipping.
Local branch: recovered 11-column base and historical clipping/geometry.
"""

import numpy as np

from . import local_features


def paper_features(df, vse=True, geometry=False):
    """Construct article Eqs. (6), (14)--(20), (25)--(29).

    Interior central differences and boundary forward/backward differences follow
    Section 2.5.2 of the user-selected RS article. Heights are km.
    Only observed, valid gates in each input table define the local neighbourhood.
    """
    base = df[["Reflectivity", "TEMP", "RELH", "Height_km"]].to_numpy(float)
    names = ["Ze", "T", "RH", "H"]
    dependency = [{"Ze"}, {"T"}, {"RH"}, {"H"}]
    blocks = [base]
    n = len(df)
    extra = np.zeros((n, 12))
    geom = np.zeros((n, 5))
    for _, ids in df.groupby("datetime", sort=False).indices.items():
        ids = np.asarray(ids)
        ids = ids[np.argsort(df.Height_km.to_numpy()[ids])]
        h = df.Height_km.to_numpy()[ids]
        z, t, rh = base[ids, :3].T
        gradients = []
        for a in [z, t, rh]:
            g = np.zeros(len(ids))
            if len(ids) >= 3:
                g[1:-1] = (a[2:] - a[:-2]) / np.maximum(h[2:] - h[:-2], 1e-6)
            if len(ids) >= 2:
                g[0] = (a[1] - a[0]) / max(h[1] - h[0], 1e-6)
                g[-1] = (a[-1] - a[-2]) / max(h[-1] - h[-2], 1e-6)
            gradients.append(g)
        extra[ids, :4] = np.column_stack([*gradients, np.abs(gradients[0])])
        for j, a in enumerate([z, t, rh]):
            for i in range(len(a)):
                window = a[max(0, i - 3) : min(len(a), i + 4)]
                extra[ids[i], 4 + 2 * j : 6 + 2 * j] = [window.mean(), window.std()]
        extra[ids, 10] = (h - h.min()) / max(h.max() - h.min(), 1e-6)
        extra[ids, 11] = z - z.mean()
        cloud = z >= -40
        if np.any(cloud):
            hb, ht = h[cloud].min(), h[cloud].max()
            geom[ids] = np.column_stack(
                [
                    np.full(len(h), hb),
                    np.full(len(h), ht),
                    np.full(len(h), ht - hb),
                    h - hb,
                    ht - h,
                ]
            )
    if vse:
        blocks.append(extra)
        names += [
            "dZEdh",
            "dTdh",
            "dRHdh",
            "abs_dZEdh",
            "vw_Ze_mean",
            "vw_Ze_std",
            "vw_T_mean",
            "vw_T_std",
            "vw_RH_mean",
            "vw_RH_std",
            "h_rel_profile",
            "Ze_anom_profile",
        ]
        dependency += [
            {"Ze"},
            {"T"},
            {"RH"},
            {"Ze"},
            {"Ze"},
            {"Ze"},
            {"T"},
            {"T"},
            {"RH"},
            {"RH"},
            {"H"},
            {"Ze"},
        ]
    if geometry:
        blocks.append(geom)
        names += [
            "cloud_base_km",
            "cloud_top_km",
            "cloud_thickness_km",
            "dist2base_km",
            "dist2top_km",
        ]
        dependency += [{"Ze", "H"}] * 5
    return np.column_stack(blocks), names, dependency


def build_features(df, variant="paper", vse=True, geometry=False, sources=None):
    """Remove all descendants of excluded source variables, without using labels."""
    if df.duplicated(["datetime", "Height_km"]).any():
        raise ValueError("Repeated time-height coordinates make gradients ambiguous.")
    if variant == "paper":
        x, names, deps = paper_features(df, vse, geometry)
    elif variant == "local":
        x, names = local_features.build_features(
            df, use_vw=vse, use_vs=vse, use_rel=vse, use_pgf=geometry
        )
        mapping = {
            "Ze": {"Ze"},
            "T": {"T"},
            "RH": {"RH"},
            "H": {"H"},
            "Ze2": {"Ze"},
            "log1pZlin": {"Ze"},
            "ZeH": {"Ze", "H"},
            "ZeTC": {"Ze", "T"},
            "ZeRHf": {"Ze", "RH"},
            "TC_H": {"T", "H"},
            "RHf_H": {"RH", "H"},
        }
        deps = []
        for name in names:
            if name in mapping:
                deps.append(mapping[name])
            elif name in ["h_rel_profile"]:
                deps.append({"H"})
            elif name.startswith(("cloud_", "dist2")):
                deps.append({"Ze", "H"})
            elif "RH" in name:
                deps.append({"RH"})
            elif "T" in name and "Ze" not in name:
                deps.append({"T"})
            else:
                deps.append({"Ze"})
    else:
        raise ValueError("variant must be paper or local")
    allowed = set(sources or ["Ze", "T", "RH", "H"])
    mask = [d <= allowed for d in deps]
    x = x[:, mask]
    if x.shape[1] == 0:
        raise ValueError("No features retained.")
    if not np.isfinite(x).all():
        raise ValueError("Features contain non-finite values; check input QC.")
    return x, [n for n, keep in zip(names, mask) if keep]
