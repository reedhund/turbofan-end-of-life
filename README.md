# Predicting Turbofan Engines Near End of Life

COMP-6630-D01 final project. This repository reproduces a comparison of current sensor readings with ten-cycle sensor means and slopes for a warning of 30 or fewer remaining simulated cycles in NASA C-MAPSS FD001.

## Run the experiment

Use Python 3.12. From the repository root:

```text
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS/Linux), then run:

```text
python -m pip install -r analysis/requirements.txt
python analysis/run_experiment.py select
python analysis/run_experiment.py test
python analysis/summarize_errors.py
```

The `select` step reads only the training file, uses five-fold engine-grouped validation, and saves the selected settings. The `test` step evaluates those fixed settings on one endpoint from each of 100 independent test engines. See [analysis/README.md](analysis/README.md) for the exact design, settings, outputs, and alternative output directories.

## Main results

| Model | Inputs | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Logistic regression | Current | 0.947 | 0.720 | 0.818 |
| Logistic regression | Current + history | 0.900 | 0.720 | 0.800 |
| Random forest | Current | 0.947 | 0.720 | 0.818 |
| Random forest | Current + history | 0.947 | 0.720 | 0.818 |

History improved grouped validation F1 but did not improve F1 on the official test endpoints. The result concerns this simulated dataset and fixed warning threshold; it does not establish real-world maintenance performance.

## Included files

- `analysis/`: experiment code, pinned dependencies, saved settings, fold metrics, endpoint predictions, and error analysis.
- `data/`: the exact public NASA FD001 train/test/RUL files, original data readme, and provenance with SHA-256 hashes.
- `SHA256SUMS.txt`: checksums for this package.

The scripts verify the original dataset bytes. Preserve the NASA files' line endings. Git attributes mark these files as binary to prevent automatic newline conversion.

## Data citation

A. Saxena and K. Goebel (2008), *Turbofan Engine Degradation Simulation Data Set*, NASA Ames Prognostics Data Repository. [NASA dataset repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).

The data consists of public simulations. No employer records or private operational data are included.
