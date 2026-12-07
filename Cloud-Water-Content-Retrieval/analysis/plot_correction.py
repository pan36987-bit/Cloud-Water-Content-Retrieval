"""Plot real paired/OOF thermodynamic validation, retaining all finite pairs."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .metrics import metrics
from .plot_results import export


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    root = Path(a.input)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    before = (
        pd.read_csv(root / "pairs.csv")
        .dropna(subset=["TEMP", "RELH", "TEMP_RS", "RELH_RS"])
        .reset_index(drop=True)
    )
    after = pd.read_csv(root / "oof.csv")
    if len(before) != len(after):
        raise ValueError("Pair population differs.")
    fig, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained")
    for row, (var, unit) in enumerate([("TEMP", "K"), ("RELH", "%")]):
        for col, (stage, d) in enumerate([("Before", before), ("After (OOF)", after)]):
            ax = axes[row, col]
            y = d[var + "_RS"]
            pred = d[var]
            score = metrics(y, pred)
            ax.hexbin(y, pred, gridsize=40, mincnt=1, bins="log", cmap="viridis")
            lo = min(y.min(), pred.min())
            hi = max(y.max(), pred.max())
            ax.plot([lo, hi], [lo, hi], "--", color="#222222", lw=1)
            ax.set(xlabel=f"Radiosonde {var} ({unit})", ylabel=f"MWR {var} ({unit})")
            ax.text(
                0.03,
                0.97,
                f"{stage}\nN={score['N']}\nRMSE={score['RMSE']:.3f}",
                transform=ax.transAxes,
                va="top",
                fontsize=9,
            )
    export(fig, out / "scatter")
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, (var, unit) in zip(axes, [("TEMP", "K"), ("RELH", "%")]):
        for label, df, column, color in [
            ("Radiosonde", before, var + "_RS", "#222222"),
            ("MWR before", before, var, "#C96A6A"),
            ("MWR OOF", after, var, "#5A76A8"),
        ]:
            bins = (df.height_m / 200).round() * 200
            g = df.groupby(bins)[column].mean()
            ax.plot(g.values, g.index / 1000, label=label, color=color, lw=1.5)
        ax.set(xlabel=f"{var} ({unit})", ylabel="Height above MSL (km)")
        ax.legend(frameon=False, fontsize=8)
    export(fig, out / "mean_profiles")


if __name__ == "__main__":
    main()
