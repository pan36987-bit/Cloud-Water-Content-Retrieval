"""Shared-split baseline comparisons, module ablations and source ablations."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .retrieval import save_json, train


def run(config, output, kind, quick):
    base = json.loads(Path(config).read_text(encoding="utf-8"))
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    cases = {}
    if kind == "comparison":
        for method in ["mlr", "rf", "et", "hgb", "mlp", "lstm"]:
            cases[method] = dict(
                base, method=method, vse=False, geometry=False, refinement=None
            )
    elif kind == "modules":
        cases = {
            "rf": dict(base, method="rf", vse=False, geometry=False, refinement=None),
            "rf_vse": dict(
                base, method="rf", vse=True, geometry=False, refinement=None
            ),
            "pas_vse": dict(
                base, method="pas", vse=True, geometry=False, refinement=None
            ),
            "pas_geometry": dict(
                base, method="pas", vse=True, geometry=True, refinement=None
            ),
            "rf_vcr_candidate": dict(base, method="pas", vse=True, geometry=True),
        }
    elif kind == "sources":
        groups = {
            "all": ["Ze", "T", "RH", "H"],
            "without_T": ["Ze", "RH", "H"],
            "without_RH": ["Ze", "T", "H"],
            "without_H": ["Ze", "T", "RH"],
            "without_Ze": ["T", "RH", "H"],
            "only_H": ["H"],
            "only_Ze": ["Ze"],
        }
        cases = {name: dict(base, sources=sources) for name, sources in groups.items()}
    else:
        cases = {
            "local_scale_1": dict(
                base, variant="local", method="pas", log_scale=1.0, refinement=None
            ),
            "local_scale_1000": dict(
                base, variant="local", method="pas", log_scale=1000.0, refinement=None
            ),
            "chronological_6h_purge": dict(base, split="chronological", purge_hours=6),
        }
    rows = []
    expected = None
    for name, cfg in cases.items():
        cfg.update(quick=quick, output=str(root / name))
        cpath = root / (name + ".json")
        save_json(cpath, cfg)
        _, score = train(cpath)
        split = json.loads((root / name / "split.json").read_text())
        if expected is None:
            expected = split
        elif kind != "sensitivity" and split != expected:
            raise AssertionError("Experiments do not share exactly the same split.")
        rows.append({"experiment": name, "quick": quick, **score})
        pd.DataFrame(rows).to_csv(root / "summary.csv", index=False)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument(
        "--kind",
        choices=["comparison", "modules", "sources", "sensitivity"],
        required=True,
    )
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    print(run(a.config, a.output, a.kind, a.quick).to_string(index=False))


if __name__ == "__main__":
    main()
