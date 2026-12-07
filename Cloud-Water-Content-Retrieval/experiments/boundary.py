"""Compare baseline and proposed predictions using the recovered RS regional evaluation."""

import argparse
import hashlib
from pathlib import Path

from analysis.recovered_regions import (
    default_column_config,
    run_single_target_evaluation,
)

from .retrieval import save_json


def evaluate(target, baseline, proposed, output, gradient_diagnostics=False):
    cfg = default_column_config()
    cfg.update(
        height_unit="km",
        profile_id=["datetime", "profile_id"],
        height=["Height_km", "height_km"],
        Ze=["Reflectivity", "Ze"],
        y_true=["reference_g_m3", target + "_true_mg"],
        y_pred=["prediction_g_m3", "pred_mg"],
    )
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    result = run_single_target_evaluation(
        cfg,
        target,
        -40.0,
        90.0,
        75.0,
        False,
        rf_path=str(baseline),
        proposed_path=str(proposed),
    )
    result["boundary_results"].to_csv(out / "boundary_metrics.csv", index=False)
    result["boundary_summary"].to_csv(out / "boundary_population.csv", index=False)
    if gradient_diagnostics:
        for field in [
            "gradient_results",
            "gradient_summary",
            "gradient_diag_summary",
            "gradient_diag_quantiles",
        ]:
            result[field].to_csv(out / (field + ".csv"), index=False)
    save_json(
        out / "provenance.json",
        {
            "target": target,
            "value_unit": "g m-3",
            "threshold_dbz": -40.0,
            "boundary_width_m": 90.0,
            "implementation": "recovered local journal-supplement functions; no thesis method used",
            "baseline_file": Path(baseline).name,
            "baseline_sha256": hashlib.sha256(Path(baseline).read_bytes()).hexdigest(),
            "proposed_file": Path(proposed).name,
            "proposed_sha256": hashlib.sha256(Path(proposed).read_bytes()).hexdigest(),
            "gradient_diagnostics": gradient_diagnostics,
            "gradient_threshold": result["gradient_threshold"]
            if gradient_diagnostics
            else None,
            "gradient_scope": "local diagnostic, not a published table"
            if gradient_diagnostics
            else None,
        },
    )
    print(result["boundary_results"].to_string(index=False), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=["IWC", "LWC"], required=True)
    p.add_argument("--baseline", required=True)
    p.add_argument("--proposed", required=True)
    p.add_argument(
        "--value-unit",
        choices=["g_m3"],
        required=True,
        help="Explicit assertion after tracing source units, including misleading historical *_mg columns.",
    )
    p.add_argument("--output", required=True)
    p.add_argument("--gradient-diagnostics", action="store_true")
    a = p.parse_args()
    evaluate(a.target, a.baseline, a.proposed, a.output, a.gradient_diagnostics)


if __name__ == "__main__":
    main()
