"""Apply a fixed Lindenberg model to independent sites, with no fitting calls."""

import argparse
import hashlib
from pathlib import Path

import joblib

from .retrieval import evaluate_output, predict_bundle, read_retrieval, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--site", choices=["munich", "juelich"], required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    model = Path(a.model)
    before = hashlib.sha256(model.read_bytes()).hexdigest()
    bundle = joblib.load(model)
    target = bundle["config"]["target"]
    df = read_retrieval(a.input, target)
    if "site" not in df or set(df.site) != {a.site}:
        raise ValueError("Unexpected evaluation site.")
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    evaluate_output(df, predict_bundle(bundle, df), target, out)
    after = hashlib.sha256(model.read_bytes()).hexdigest()
    assert before == after
    save_json(
        out / "transfer.json",
        {
            "training_site": "lindenberg",
            "evaluation_site": a.site,
            "model_sha256": before,
            "refitting": False,
            "input_file": Path(a.input).name,
        },
    )


if __name__ == "__main__":
    main()
