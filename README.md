# Code for "Efficient Adaptive Shapley Explanations for Time Series"

Anonymous code release for the submission. It contains the explanation code,
the trained 1D-CNN checkpoints, and the scripts that produce the paper's tables.
Raw datasets are not included; they are downloaded from the UCR archive.

Tested with Python 3.12 (see `requirements.txt`).

## Setup

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Data and models

    python data/download_ucr.py        # downloads ECG200, FordA, Wafer
    for d in ECG200 Wafer FordA; do python training/train.py --dataset $d; done   # optional retraining

Trained checkpoints are already in `models/saved/` (ECG200, FordA, Wafer),
so retraining is optional.

## Layout

| Folder | Content |
|---|---|
| `data/` | dataset download, preprocessing, loaders |
| `models/` | 1D-CNN and saved checkpoints |
| `training/` | training script |
| `explanations/` | KernelSHAP solver, adaptive refinement, baselines, evaluation |
| `results/` | result CSVs used in the paper and the scripts that analyse them |

## Which script produces what

| Paper part | Scripts |
|---|---|
| Paired-sampling KernelSHAP solver | `explanations/paired_kernelshap.py`, `explanations/validate_paired_kernelshap.py` |
| Designs 1, 2, 3 (FordA) | `explanations/forda_resolvability_v1.py`, `forda_resolvability_v2.py`, `forda_resolvability_v3_10step.py` |
| Statistics for Designs 1-3 (BH correction, paired bootstrap) | `results/_mc_designs12.py`, `results/_mc_design3_core.py`, `results/_mc_raw_means.py` |
| Baseline comparison on three datasets | `explanations/ecg200_baselines.py`, `forda_baselines.py`, `wafer_baselines.py`, `forda_adaptive_fair.py` |
| Shape-matched faithfulness (deletion / insertion) | `explanations/faithfulness_shape_matched.py`, `faithfulness_20pct_check.py` |
| Noise calibration | `explanations/ecg200_calibration.py`, `explanations/wafer_calibration.py`, `results/_ecg200_calibration_fit.py`, `results/_wafer_calibration_fit.py` |
| Budget and resolution study | `explanations/kscaled_pooled.py`, `explanations/ksweep_pooled.py` |
| Table values | `python explanations/paper_tables.py results` (writes `results/paper_tables.tex`) |

The per-sample score files used by the tables are in `results/*.csv`, so the
tables can be regenerated without rerunning the explanations.

## Notes

- Explanation runs are the expensive part (reference explanations use 200,000 coalitions).
- Random seeds are set inside each script.
