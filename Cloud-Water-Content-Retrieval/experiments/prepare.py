"""CLI stages for raw extraction, radiosonde correction, and collocation/QC."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from data_processing.correction import ThermodynamicCorrection, grouped_evaluation
from data_processing.observations import (
    match_nearest,
    quality_control,
    read_csv,
    read_grid,
    read_sounding,
)

MWR = {
    "TEMP": (["temperature", "air_temperature"], "temperature"),
    "RELH": (["relative_humidity"], "humidity"),
}
RADAR = {"Reflectivity": (["Zh", "Z", "Ze"], "reflectivity")}


def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def find_daily(directory, day, pattern="*.nc"):
    files = [
        p
        for p in Path(directory).rglob(pattern)
        if p.name.startswith(day.replace("-", ""))
    ]
    if len(files) != 1:
        raise ValueError(
            f"{day}: expected one {pattern} file in {directory}, got {len(files)}"
        )
    return files[0]


def extract(config):
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=False)
    meta = []
    manifest = []
    sounding = None
    if cfg.get("sounding_files"):
        sounding = pd.concat(
            [
                read_sounding(
                    p, cfg["sounding_temperature_unit"], cfg["sounding_height_unit"]
                )
                for p in cfg["sounding_files"]
            ],
            ignore_index=True,
        )
        sounding.to_csv(out / "sounding.csv", index=False)
    for day in cfg["days"]:
        reference_times = []
        if sounding is not None:
            reference_times = list(
                sounding.loc[
                    sounding.datetime.dt.strftime("%Y-%m-%d") == day, "datetime"
                ].unique()
            )
        for target in cfg.get("targets", []):
            p = find_daily(cfg["directories"][target.lower()], day)
            status = (
                {target: cfg["iwc_statuses"]}
                if target == "IWC" and cfg.get("iwc_statuses")
                else None
            )
            df, m = read_grid(
                p,
                {target: ([target.lower()], "water")},
                statuses=status,
                stride=cfg.get("profile_stride", 1),
            )
            df.to_csv(out / f"{day}_{target}.csv", index=False)
            reference_times += list(df.datetime.unique())
            meta.append(m)
            manifest.append(
                {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            )
        for name, variables in [("mwr", MWR), ("radar", RADAR)]:
            if name not in cfg["directories"]:
                continue
            p = find_daily(
                cfg["directories"][name], day, cfg.get(name + "_pattern", "*.nc")
            )
            df, m = read_grid(p, variables, reference_times=reference_times or None)
            df.to_csv(out / f"{day}_{name}.csv", index=False)
            meta.append(m)
            manifest.append(
                {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            )
        print("extracted", day, flush=True)
    for p in cfg.get("sounding_files", []):
        p = Path(p)
        manifest.append(
            {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        )
    json_write(out / "metadata.json", meta)
    json_write(out / "inputs.json", manifest)
    # Sanitized scientific settings: local directory paths are deliberately omitted.
    json_write(
        out / "selection.json",
        {
            k: v
            for k, v in cfg.items()
            if k not in ["output", "directories", "sounding_files"]
        },
    )


def correction(input_dir, output, settings_file):
    settings = json.loads(Path(settings_file).read_text(encoding="utf-8"))
    if not settings.get("unspecified_settings_acknowledged"):
        raise ValueError(
            "RS does not supply exact correction hyperparameters; acknowledge the explicit runtime choices."
        )
    folds = settings["folds"]
    params = settings["rf_parameters"]
    seed = settings["seed"]
    root = Path(input_dir)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    sounding = read_csv(root / "sounding.csv")
    parts = []
    for p in sorted(root.glob("*_mwr.csv")):
        day = p.name[:10]
        snd = sounding[sounding.datetime.dt.strftime("%Y-%m-%d") == day].copy()
        snd = snd.rename(columns={"TEMP": "TEMP_RS", "RELH": "RELH_RS"})
        if len(snd):
            parts.append(match_nearest(snd, read_csv(p), ["TEMP", "RELH"]))
    pairs = pd.concat(parts, ignore_index=True).dropna(
        subset=["TEMP", "RELH", "TEMP_RS", "RELH_RS"]
    )
    if pairs.datetime.nunique() < folds:
        raise ValueError("Not enough independent radiosonde launches for grouped CV.")
    table, oof, audit = grouped_evaluation(
        pairs, folds=folds, rf_parameters=params, seed=seed
    )
    model = ThermodynamicCorrection(rf_parameters=params, seed=seed).fit(pairs)
    joblib.dump(model, out / "correction.joblib")
    table.to_csv(out / "metrics.csv", index=False)
    pairs.to_csv(out / "pairs.csv", index=False)
    oof.to_csv(out / "oof.csv", index=False)
    json_write(out / "folds.json", audit)
    json_write(out / "settings.json", settings)
    print(table.to_string(index=False), flush=True)


def match(input_dir, correction_model, output, time_s=60, height_m=30):
    root = Path(input_dir)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    # Only load artifacts generated locally by this repository.
    model = joblib.load(correction_model)
    summary = []
    parts = {}
    for p in sorted(root.glob("*_mwr.csv")):
        day = p.name[:10]
        mwr = model.predict(read_csv(p))
        radar = read_csv(root / f"{day}_radar.csv")
        for target in ["IWC", "LWC"]:
            src = root / f"{day}_{target}.csv"
            if not src.exists():
                continue
            df = read_csv(src)
            # Discard only invalid target gates before matching; no row sampling.
            df = df.dropna(subset=[target])
            df = match_nearest(df, mwr, ["TEMP", "RELH"], time_s, height_m)
            df = df.rename(columns={"match_dt_s": "mwr_dt_s", "match_dh_m": "mwr_dh_m"})
            df = match_nearest(df, radar, ["Reflectivity"], time_s, height_m)
            df = df.rename(
                columns={"match_dt_s": "radar_dt_s", "match_dh_m": "radar_dh_m"}
            )
            clean, counts = quality_control(df, target)
            clean["site"] = json.loads((root / "selection.json").read_text())["site"]
            if set(clean.datetime.astype(str)) & set(model.training_profiles_):
                raise ValueError(
                    "Correction fitting profiles overlap the retrieval profiles."
                )
            parts.setdefault(target, []).append(clean)
            summary.append({"day": day, "target": target, **counts})
            print(
                day,
                target,
                "valid points",
                len(clean),
                "profiles",
                clean.datetime.nunique(),
                flush=True,
            )
    for target, frames in parts.items():
        result = (
            pd.concat(frames, ignore_index=True)
            .sort_values(["datetime", "height_m"])
            .reset_index(drop=True)
        )
        if result.empty:
            raise ValueError(f"No valid {target} samples after strict matching.")
        result.to_csv(out / f"{target}.csv", index=False)
    json_write(
        out / "qc.json",
        {
            "time_tolerance_s": time_s,
            "height_tolerance_m": height_m,
            "counts": summary,
            "correction_sha256": hashlib.sha256(
                Path(correction_model).read_bytes()
            ).hexdigest(),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--config", required=True)
    p = sub.add_parser("correct")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument(
        "--settings",
        required=True,
        help="Explicit RS reconstruction settings; not historical publication parameters.",
    )
    p = sub.add_parser("match")
    p.add_argument("--input", required=True)
    p.add_argument("--correction", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--time-s", type=float, default=60)
    p.add_argument("--height-m", type=float, default=30)
    a = parser.parse_args()
    if a.command == "extract":
        extract(a.config)
    elif a.command == "correct":
        correction(a.input, a.output, a.settings)
    else:
        match(a.input, a.correction, a.output, a.time_s, a.height_m)


if __name__ == "__main__":
    main()
