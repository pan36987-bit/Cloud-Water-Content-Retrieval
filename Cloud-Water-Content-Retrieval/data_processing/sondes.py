"""Prepare the explicit UWYO-derived monthly workbook convention from a CSV."""

import argparse
from pathlib import Path

import pandas as pd

from .observations import convert


def prepare(input_csv, output, temperature_unit, height_unit):
    df = pd.read_csv(input_csv)
    required = ["datetime", "HGHT", "TEMP", "RELH"]
    if not set(required) <= set(df):
        raise ValueError("CSV needs datetime, HGHT, TEMP and RELH.")
    text = df.datetime.astype(str)
    df["datetime"] = (
        pd.to_datetime(text, format="%Y%m%d%H%M%S", utc=True)
        if text.str.fullmatch(r"\d{14}").all()
        else pd.to_datetime(text, utc=True)
    )
    df["HGHT"] = (
        convert(pd.to_numeric(df.HGHT, errors="raise"), height_unit, "height") / 1000
    )
    df["TEMP"] = convert(
        pd.to_numeric(df.TEMP, errors="raise"), temperature_unit, "temperature"
    )
    out = Path(output)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for time, g in df.groupby("datetime"):
            g = g.copy()
            g["datetime"] = g.datetime.dt.strftime("%Y%m%d%H%M%S")
            g.to_excel(writer, sheet_name=time.strftime("%Y%m%d%H%M%S"), index=False)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--temperature-unit", choices=["C", "K"], required=True)
    p.add_argument("--height-unit", choices=["m", "km"], required=True)
    a = p.parse_args()
    print(prepare(a.input, a.output, a.temperature_unit, a.height_unit))


if __name__ == "__main__":
    main()
