"""Unfiltered scatter-density, preselected profile and height-metric plots."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .metrics import metrics

plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 10,
        "axes.linewidth": 0.8,
        "figure.dpi": 120,
        "savefig.dpi": 220,
        "svg.fonttype": "none",
    }
)


def export(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)


def scatter(frame, path, target):
    y = frame.reference_g_m3.to_numpy()
    p = frame.prediction_g_m3.to_numpy()
    score = metrics(y, p)
    lo = min(0, y.min(), p.min())
    hi = max(y.max(), p.max()) * 1.03
    fig, ax = plt.subplots(figsize=(4.6, 4.0), layout="constrained")
    image = ax.hexbin(y, p, gridsize=45, mincnt=1, bins="log", cmap="viridis")
    ax.plot([lo, hi], [lo, hi], color="#222222", linewidth=1.0, linestyle="--")
    ax.set(
        xlim=(lo, hi),
        ylim=(lo, hi),
        xlabel=f"Cloudnet {target} (g m$^{{-3}}$)",
        ylabel=f"Predicted {target} (g m$^{{-3}}$)",
    )
    ax.text(
        0.04,
        0.96,
        f"N = {len(y)}\nRMSE = {score['RMSE']:.4g}\n$R^2$ = {score['R2']:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
    )
    fig.colorbar(image, ax=ax, label="Sample count (log scale)")
    export(fig, path)


def profiles(frame, path, target):
    """First three chronological profiles with >=3 gates; selection ignores errors."""
    keys = sorted(k for k, p in frame.groupby("datetime") if len(p) >= 3)[:3]
    if not keys:
        return
    fig, axes = plt.subplots(
        1,
        len(keys),
        figsize=(3.25 * len(keys), 4.4),
        squeeze=False,
        layout="constrained",
    )
    for ax, key in zip(axes[0], keys):
        p = frame[frame.datetime == key].sort_values("Height_km")
        # Do not draw interpolating-looking lines across large missing-height gaps.
        ax.plot(
            p.reference_g_m3, p.Height_km, "o", ms=3, color="#222222", label="Cloudnet"
        )
        ax.plot(
            p.prediction_g_m3,
            p.Height_km,
            "o",
            ms=3,
            color="#5A76A8",
            label="Prediction",
        )
        for _, section in p.groupby((p.Height_km.diff() > 0.15).cumsum()):
            ax.plot(section.reference_g_m3, section.Height_km, color="#222222", lw=1.0)
            ax.plot(section.prediction_g_m3, section.Height_km, color="#5A76A8", lw=1.0)
        ax.set(xlabel=f"{target} (g m$^{{-3}}$)", ylabel="Height above MSL (km)")
        ax.set_title(str(key)[:19], fontsize=9)
        ax.legend(frameon=False, fontsize=8, loc="best")
    export(fig, path)
    Path(path).with_suffix(".selection.txt").write_text(
        "First three chronological held-out profiles with >=3 observed gates; not selected by fit.\n"
        + "\n".join(map(str, keys)),
        encoding="utf-8",
    )


def height_plot(table, path):
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.5), sharey=True, layout="constrained")
    h = (table.height_low_km + table.height_high_km) / 2
    for ax, name in zip(axes, ["MAE", "RMSE", "R2", "Corr"]):
        ax.plot(table[name], h, "o-", color="#5A76A8", ms=4, lw=1.5)
        ax.set_xlabel(name + (" (g m$^{-3}$)" if name in ["MAE", "RMSE"] else ""))
    axes[0].set_ylabel("Height above MSL (km)")
    export(fig, path)


def boundary(frame):
    """Article boundary definition on the available valid matched gates only."""
    from .metrics import metrics

    parts = []
    for _, df in frame.groupby("datetime", sort=False):
        cloud = df[df.Reflectivity >= -40].copy()
        if cloud.empty:
            continue
        low, high = cloud.Height_km.min(), cloud.Height_km.max()
        cloud["region"] = np.where(
            np.minimum(cloud.Height_km - low, high - cloud.Height_km) <= 0.090000001,
            "near_boundary",
            "interior",
        )
        parts.append(cloud)
    result = pd.concat(parts)
    return pd.DataFrame(
        [
            {"region": r, **metrics(g.reference_g_m3, g.prediction_g_m3)}
            for r, g in result.groupby("region")
        ]
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--target", choices=["IWC", "LWC"], required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    frame = pd.read_csv(a.input)
    out = Path(a.output)
    out.mkdir(exist_ok=True, parents=True)
    scatter(frame, out / "scatter", a.target)
    profiles(frame, out / "profiles", a.target)
    from .metrics import height_metrics

    h = height_metrics(frame, a.target)
    height_plot(h, out / "height_metrics")
    boundary(frame).to_csv(out / "boundary_metrics.csv", index=False)


if __name__ == "__main__":
    main()
