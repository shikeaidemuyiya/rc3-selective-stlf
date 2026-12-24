# RC3: Risk-Controlled Selective Short-Term Load Forecasting

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25584938.svg)](https://doi.org/10.5281/zenodo.25584938)

Archived releases (latest v1.0.4): **DOI [10.5281/zenodo.25584938](https://doi.org/10.5281/zenodo.25584938)** (concept DOI, all versions; v1.0.4: 10.5281/zenodo.25585944; v1.0.3: 10.5281/zenodo.25585523; v1.0.2: 10.5281/zenodo.25585155; v1.0.1: 10.5281/zenodo.25584939)

Code, frozen result tables and figures for the manuscript **"Risk-Controlled Selective Short-Term Load Forecasting with Regime-Conditional Conformal Calibration"** (Wei Peng, Hao Jiang, Jiaqi Li, Yunjie Gao, He Wang, Shiqi Huang; Harbin Institute of Information Technology).

RC3 is a selective-forecasting layer: a difficulty score (relative quantile width `q_width`, out-of-fold error predictor `err_pred`, or volatility) is aggregated per decision block (12 h at H=1, 24 h at H=24); blocks are grouped by household × regime (Mondrian); a Learn-Then-Test procedure on a fixed score grid (binomial lower-tail p-values with Holm correction) selects the largest threshold whose accepted-set risk is certified at level α with probability ≥ 1−δ; blocks that cannot be certified are abstained and routed to a fallback (seasonal naive, persistence, q90).

## Repository layout

```
scripts/            analysis code (see below)
results/tables/     frozen CSV result tables (M1-M5, incl. ablations, cost, fallback, drift, stats, multi-seed, CQR-gate baseline)
results/figures/    figures (PNG)
results/FREEZE_M4.json   SHA-256 manifest of the frozen M4 artefacts
paper/              manuscript PDF and cover letter of the submission
CITATION.cff        citation metadata
.zenodo.json        Zenodo deposition metadata
```

Scripts:

| script | purpose |
|---|---|
| `data.py` | dataset loading/preprocessing (UCI ML Repo ID 235 and 321; London LCL smart meter) |
| `models.py`, `train.py` | DLinear / TCN / LSTM point and quantile heads |
| `m1.py` | window difficulty scores, out-of-fold error predictor, gate AUROC |
| `m2.py` | UCI235 LTT grouping study (single household) |
| `m3.py`, `m3_data.py` | multi-household grid (420 quantile-head models), RC3 + baselines, ablations, cost, fallback |
| `m4.py` | drift, end-to-end fallback, bootstrap/Wilcoxon/DM tests, figures, SHA-256 freeze |
| `m5_robust.py` | multi-seed replication (seeds 43-44), stride-12 H=24 remedy, cal40 remedy, summaries |
| `m5_cqgate.py` | CQR-style width-quantile gate baseline (`cqr_gate`, `cqr_gate_grouped`) |
| `build_submission.py` | builds the submission manuscript (Markdown → docx/pdf/tex via pandoc) from the M5 draft |
| `rc3.py` | LTT, Holm, empirical thresholds, online ACI layer |
| `sysutil.py` | CPU affinity / process priority helper |

## Data

All datasets are public and are **not** redistributed here:
- UCI Machine Learning Repository ID 235 (Individual Household Electric Power Consumption)
- UCI Machine Learning Repository ID 321 (Electricity Load Diagrams 2011–2014)
- London Smart Meter (Low Carbon London / LCL) data

Place the raw files under `data/` as expected by `data.py` (hourly resampling to the 17,544 h window 2012-01-01 01:00 to 2014-01-01 00:00 for the multi-household study).

## Reproducing the results

Environment: Python 3.12, PyTorch 2.14 (CUDA 12.6), scikit-learn, NumPy/SciPy, pandas 3.1, matplotlib; single workstation (Intel i9-12900, 64 GB RAM, NVIDIA RTX A5000 24 GB).

```bash
python scripts/m1.py --stage all        # UCI235 difficulty scores, OOF error predictor
python scripts/m2.py                    # UCI235 LTT study
python scripts/m3_data.py               # household selection (London 40, UCI321 30)
python scripts/m3.py --stage all        # multi-household training/eval (seed 42)
python scripts/m5_robust.py --stage seeds --seeds 43,44
python scripts/m5_robust.py --stage stride24 --seeds 42,43,44
python scripts/m5_robust.py --stage cal40 --seeds 42,43,44
python scripts/m5_cqgate.py             # CQR-style width gate baseline
python scripts/m4.py --stage all        # drift, fallback, stats, figures, freeze manifest
python scripts/m5_robust.py --stage summary --seeds 42,43,44
```

Seeds: UCI235 uses 42-46 (5 seeds); the multi-household grid uses 42-44 (3 seeds). Tables quoted in the paper are in `results/tables/` (e.g. `m3_main_results.csv`, `m5_multiseed_summary.csv`, `m5_h24_stride12_summary.csv`, `m5_cal40_summary.csv`, `m5_cqgate_results.csv`).

## Notes

- Model checkpoints (`runs/`) and raw data are not included (several GB); they are available from the corresponding author on reasonable request.
- No license file is included yet; the authors will add one.
- Corresponding author: Wei Peng (weipeng@hrbiit.edu.cn), ORCID 0009-0007-7094-6466.
