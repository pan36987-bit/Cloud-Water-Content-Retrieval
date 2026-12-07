# Cloud Water Content Retrieval

Research code for *A Vertically Structured Machine Learning Approach for Cloud
Liquid and Ice Water Content Profiling*, Remote Sensing 18(13), 2177 (2026).
[Article and citation](https://doi.org/10.3390/rs18132177).

## About the Article

The workflow estimates liquid water content (LWC) and ice water content (IWC)
from radar reflectivity, microwave-radiometer temperature and relative humidity,
and height. It includes radiosonde correction, vertical structure features,
profile-aware stacking, vertical refinement, ablations and cross-site evaluation.
Cloudnet retrieval products provide the reference values.

## Repository Structure

```text
data_processing/    Observation readers, correction, matching, QC and features
models/             Stacking, refinement and optional neural baselines
experiments/        Preparation, training, ablation and cross-site entry points
analysis/           Metrics, plots and boundary-region evaluation
configs/            Separate IWC/LWC, data and correction settings
notebooks/          Retrieval.ipynb: real-data demonstration
sample_data/        Small attributed Cloudnet example and source manifest
figures/            One example plot
tests/              Scientific unit and leakage checks
provenance/         Source attribution, file mapping and parameter origins
data/               Locally downloaded and generated data (ignored by Git)
results/            Generated models, predictions and metrics (ignored by Git)
```

## Requirements

Tested with Python 3.13.9 on Windows x64 (CPU). Run commands from the repository root.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install `requirements-neural.txt` only for neural baselines or the historical CNN.

## Quick Example

The bundled observations need no external downloads. Start with a fresh output
directory; commands refuse to overwrite previous experiments.

```bash
python -m experiments.public_demo
python -m experiments.retrieval train --config configs/demo_iwc.json
python -m experiments.retrieval train --config configs/demo_lwc.json
python -m experiments.execute_notebook
```

Training writes models, predictions and metrics to `results/`. Plot predictions with:

```bash
python -m analysis.plot_results --input results/demo_iwc/predictions.csv --target IWC --output results/demo_iwc/figures
```

![Small real-data IWC demonstration](figures/example_iwc.png)

This example uses uncorrected thermodynamics and is a demonstration, not an
annual paper result. The notebook shows both targets, metrics and vertical profiles.

## Data and Full Workflow

Download Cloudnet products for Lindenberg, Munich and Juelich from
[ACTRIS Cloudnet](https://cloudnet.fmi.fi/). See [data preparation](data/README.md)
for directories, sounding inputs and units. Data files and model weights for the
annual experiment are not bundled. Edit the small-validation date/profile settings
in `configs/*_data.json` and the target configs before a larger experiment.

```bash
# Read January correction observations and fit the radiosonde correction.
python -m experiments.prepare extract --config configs/correction_data.json
python -m experiments.prepare correct --input data/processed/correction_raw --output results/correction --settings configs/correction_model.json

# Read retrieval observations, apply correction, match and quality-control.
python -m experiments.prepare extract --config configs/lindenberg_data.json
python -m experiments.prepare match --input data/processed/lindenberg_raw --correction results/correction/correction.joblib --output data/processed/lindenberg

# Construct features, train, predict and evaluate each target independently.
python -m experiments.retrieval train --config configs/iwc.json
python -m experiments.retrieval train --config configs/lwc.json

# Compare models and run module/input ablations on a shared split.
python -m experiments.suite --config configs/iwc.json --output results/comparison --kind comparison --quick
python -m experiments.suite --config configs/iwc.json --output results/modules --kind modules --quick
python -m experiments.suite --config configs/iwc.json --output results/sources --kind sources --quick

# Prepare an independent site and apply the fixed Lindenberg model.
python -m experiments.prepare extract --config configs/munich_data.json
python -m experiments.prepare match --input data/processed/munich_raw --correction results/correction/correction.joblib --output data/processed/munich
python -m experiments.cross_site --model results/iwc_paper_candidate/model.joblib --input data/processed/munich/IWC.csv --site munich --output results/iwc_munich
```

Use the LWC config and distinct output directories for LWC. Use
`configs/juelich_data.json` and `--site juelich` for Juelich. Remove `--quick`
to use full model settings; the supplied data selection is still small.

## Reproducibility

The RS article defines the main method. Missing correction/PAS/VCR settings are
explicit reconstructions, not a recovered final annual training snapshot. The
RF-VCR candidate and the recovered historical RF/ET/HGB plus CNN branch remain
separate. [Parameter origins](provenance/RS_PARAMETER_SOURCES.csv) identify these choices.

Small real-data processing, both targets, comparisons, ablations, transfer and
the notebook have been executed. All eight rounded rows of paper Table 11 were
recomputed from historical predictions; this does not verify upstream training.
Full annual reproduction remains incomplete. Historical water-unit labels and
MWR instrument provenance differ from the article and still require confirmation.
Profile grouping prevents shared profiles across splits; random splitting can
still share temporally adjacent weather conditions.

## Tests and Attribution

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
python -m ruff check .
```

Original source notices are retained in `provenance/`. The real example has its
own [CC BY 4.0 attribution](sample_data/README.md); no code licence is assigned.
For questions, use the repository issue tracker.
