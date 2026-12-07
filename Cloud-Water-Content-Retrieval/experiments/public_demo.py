"""Rebuild the public example CSVs from the bundled real raw NetCDF subsets."""

import argparse
from pathlib import Path

import pandas as pd

from data_processing.observations import match_nearest, quality_control, read_grid

from .prepare import MWR, RADAR, json_write


def prepare(input_dir, output):
    root = Path(input_dir)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    data = {}
    for kind in ["iwc", "lwc", "radar", "mwr"]:
        files = list((root / kind).glob("*.nc"))
        if len(files) != 1:
            raise ValueError("Expected one bundled subset per product.")
        variables = (
            {kind.upper(): ([kind], "water")}
            if kind in ["iwc", "lwc"]
            else RADAR
            if kind == "radar"
            else MWR
        )
        data[kind], _ = read_grid(
            files[0], variables, statuses={"IWC": [1, 3]} if kind == "iwc" else None
        )
    audit = []
    for target in ["IWC", "LWC"]:
        d = data[target.lower()].dropna(subset=[target])
        d = match_nearest(d, data["mwr"], ["TEMP", "RELH"]).drop(
            columns=["match_dt_s", "match_dh_m"]
        )
        d = match_nearest(d, data["radar"], ["Reflectivity"])
        d, counts = quality_control(d, target)
        keys = sorted(d.datetime.unique())[:40]
        d = d[d.datetime.isin(keys)][
            [
                "datetime",
                "height_m",
                "Height_km",
                "TEMP",
                "RELH",
                "Reflectivity",
                target,
            ]
        ]
        d.to_csv(out / f"lindenberg_{target.lower()}.csv", index=False)
        audit.append(
            {
                "target": target,
                **counts,
                "retained": len(d),
                "profiles": d.datetime.nunique(),
                "thermodynamic_correction": False,
            }
        )
    json_write(out / "qc.json", audit)
    print(pd.DataFrame(audit).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="sample_data/raw")
    p.add_argument("--output", default="data/processed/public_demo")
    a = p.parse_args()
    prepare(a.input, a.output)


if __name__ == "__main__":
    main()
