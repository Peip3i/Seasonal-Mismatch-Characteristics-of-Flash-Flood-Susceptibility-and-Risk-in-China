# Code for "Seasonal Mismatch Characteristics of Flash Flood Susceptibility and Risk in China"

This repository contains the code used for the GRL study "Seasonal Mismatch Characteristics of Flash Flood Susceptibility and Risk in China". It is a code-only public release. The required input data are not redistributed in this GitHub repository; please refer to the manuscript Availability Statement for the relevant download links and source addresses and prepare the local inputs accordingly.

## Contents

- `codes/`: Python scripts for flash flood susceptibility, flash flood risk, zonal area statistics, and risk-susceptibility mismatch processing
- `notebooks/`: model-building, SHAP analysis, and robustness-check notebooks
- `config/`: example workflow configuration
- `requirements.txt`: Python dependencies

## Workflow

The main scripts are:

```bash
python codes/01_predict_monthly_FFS.py
python codes/02_build_monthly_FFR.py
python codes/03_compute_mismatch_12m.py
python codes/04_compute_area_stats.py
python codes/05_compute_mismatch_zonal_stats.py
```

Here, FFS denotes flash flood susceptibility and FFR denotes flash flood risk. These scripts cover monthly FFS prediction, population-exposure-integrated monthly FFR construction, zonal area statistics for classified rasters, and risk-susceptibility mismatch analysis.

The repository also includes the following notebooks:

- `notebooks/01_model_building.ipynb`: random-forest model building and evaluation
- `notebooks/06_shap_analysis.ipynb`: SHAP-based model interpretation
- `notebooks/07_robustness_checks.ipynb`: robustness checks for mismatch results using weighted arithmetic-mean and harmonic-mean alternatives

## Local execution

Keep `config/workflow.example.json` as the public template. To run the workflow locally, copy it to `config/workflow.local.json` and replace all placeholder paths with your own private local paths.

The scripts do not use `workflow.example.json` directly. They require `config/workflow.local.json` or an explicit `--config` path.

`notebooks/07_robustness_checks.ipynb` does not parse `workflow.example.json` automatically. The added `robustness_checks` block in the example configuration is provided as a path template so the same local inputs can be copied into the notebook's first code cell before execution.

## Environment

This code package was tested on Windows with Python 3.10, `rasterio 1.4.3`, `fiona 1.10.1`, and `scikit-learn 1.6.1`.
