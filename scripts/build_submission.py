"""Build the AJSE submission manuscript (Markdown -> docx/pdf/tex via pandoc) from the frozen M5 draft.

Inputs : AJSE_2027/21_M5_论文初稿_v1.md (v1 draft), results tables (numbers already in the draft).
Outputs: submission/manuscript.md, submission/manuscript.docx, submission/manuscript.pdf, submission/manuscript.tex,
         submission/cover_letter.md, submission/cover_letter.docx
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"D:\trae-workspace\projects\ajse-selective-forecasting")
AJSE = Path(r"C:\Users\B525\Documents\Trae-CN\temp_20261221_04\AJSE_2027")
SUB = Path(r"C:\Users\B525\Documents\Trae-CN\temp_20261221_04\submission")
SUB.mkdir(parents=True, exist_ok=True)
(SUB / "figures").mkdir(exist_ok=True)

AUTHORS_EN = "Wei Peng, Hao Jiang, Jiaqi Li, Yunjie Gao, He Wang, Shiqi Huang"
TITLE = "Risk-Controlled Selective Short-Term Load Forecasting with Regime-Conditional Conformal Calibration"

FRONT = f"""# {TITLE}

**Authors:** {AUTHORS_EN}

**Affiliation:** Harbin Institute of Information Technology, Harbin 150025, China

**Corresponding author:** Wei Peng (魏鹏), e-mail: weipeng@hrbiit.edu.cn, ORCID: 0009-0007-7094-6466

**E-mails:** weipeng@hrbiit.edu.cn (Wei Peng); jianghao@hrbiit.edu.cn (Hao Jiang); lijiaqihxc@163.com (Jiaqi Li); hxcgaoyunjie@163.com (Yunjie Gao); wh059872@163.com (He Wang); chuyunmu1124@163.com (Shiqi Huang)

**ORCID:** Wei Peng 0009-0007-7094-6466.

---

"""

DECLARATIONS = """## Declarations

**Ethics approval and consent to participate.** Not applicable (public, anonymized datasets; no human subjects).

**Consent for publication.** Not applicable.

**Data availability.** All datasets are public: UCI Machine Learning Repository ID 235 (Individual Household Electric Power Consumption) and ID 321 (Electricity Load Diagrams 2011–2014); London Smart Meter (LCL) data via the UK Power Networks / Low Carbon London open data portal. The processed splits, prediction caches, frozen result tables and figures, and the sha256 freeze manifest are available from the corresponding author on reasonable request and will be deposited in a public repository upon acceptance.

**Code availability.** The analysis code (data preparation, model definitions, training, RC3 calibration, evaluation and statistical tests) is available from the corresponding author on reasonable request and will be deposited in a public repository upon acceptance.

**Use of AI-assisted technologies.** The authors confirm that all data and results reported in this manuscript are real and come from the experiments described in the paper. AI-assisted tools were used for figure and table generation and for language polishing. The authors reviewed and edited all content and take full responsibility for the manuscript.

**Funding.** The authors received no specific funding for this work.

**Competing interests.** The authors declare no competing interests.

**Authors' contributions.** Wei Peng: conceptualization, methodology, software, validation, writing—original draft. Hao Jiang: methodology, formal analysis, data curation, writing—review and editing. Jiaqi Li: software, investigation, visualization. Yunjie Gao: validation, resources, writing—review and editing. He Wang: data curation, formal analysis. Shiqi Huang: investigation, visualization, writing—review and editing. All authors read and approved the final manuscript.

**Acknowledgments.** Not applicable.

---

"""

TABLES = """## Tables

**Table 1.** Datasets and experimental configuration.

| Dataset | Type / resolution | Period (hourly window) | Households | Split | Backbones / seeds / runs | Difficulty score |
|---|---|---|---|---|---|---|
| UCI235 (D1) | Single household, 1 min to 1 h | 2006-12 to 2010-11 | 1 | 60/20/20 | DLinear, TCN, LSTM / 5 seeds / 90 runs | err_pred (primary), q_width, disagree, ens_var, vol |
| London LCL (D2) | Smart meter, 30 min to 1 h | 2012-01-01 01:00 to 2014-01-01 00:00 (17,544 h) | 40 | 55/25/20 | DLinear, TCN, LSTM / seed 42 / 240 runs | q_width |
| UCI321 (D3) | 370 clients, 15 min to 1 h | same 17,544 h window | 30 | 55/25/20 | DLinear, TCN, LSTM / seed 42 / 180 runs | q_width |

L=168; H in {1, 24}; blocks: 12 h (H=1, about 365 calibration and 292 test blocks per household) and 24 h (H=24, about 183 and 146); n_min=30; n_min,total=100 (UCI235) or 80 per household; m=30 grid (q05-q95); delta=0.10 primary (0.05 sensitivity); alpha in {0.05, 0.10, 0.15, 0.20}; tau in {0.10, 0.20, 0.30, 0.40}.

**Table 2.** Main results: acceptance (acc), test block risk (risk) and household-level exceedance rate (exc) at delta=0.10. Entries are means over three seeds (42-44), three backbones and all households; seed SD <= 0.02 for acceptance, risk and exceedance ("always" has no alpha). The two CQR-style width-gate rows are single-seed (42): the threshold is the (1-alpha)-quantile of calibration block widths (accept the narrowest 1-alpha fraction), with no risk calibration and no LTT.

| Method | London H=1 tau=40%, alpha=0.10 | London H=1 tau=40%, alpha=0.20 | London H=24 tau=40%, alpha=0.20 | UCI321 H=24 tau=10%, alpha=0.10 | UCI321 H=24 tau=10%, alpha=0.20 | UCI321 H=1 tau=10%, alpha=0.10 |
|---|---|---|---|---|---|---|
| RC3 | 0.451 / 0.045 / 0.053 | 0.676 / 0.097 / 0.067 | 0.247 / 0.124 / 0.056 | 0.324 / 0.057 / 0.052 | 0.671 / 0.071 / 0.019 | 0.835 / 0.016 / 0.000 |
| Empirical household | 0.687 / 0.093 / 0.308 | 0.825 / 0.141 / 0.192 | 0.560 / 0.193 / 0.311 | 0.677 / 0.068 / 0.133 | 0.806 / 0.090 / 0.059 | 0.887 / 0.019 / 0.007 |
| Empirical pooled | 0.736 / 0.106 / 0.386 | 0.947 / 0.190 / 0.361 | 0.751 / 0.231 / 0.589 | 0.855 / 0.128 / 0.370 | 0.962 / 0.139 / 0.207 | 0.945 / 0.023 / 0.030 |
| Global-LTT | 0.712 / 0.099 / 0.350 | 0.947 / 0.190 / 0.361 | 0.689 / 0.212 / 0.506 | 0.749 / 0.118 / 0.307 | 0.962 / 0.139 / 0.207 | 0.945 / 0.023 / 0.030 |
| CAP online | 0.704 / 0.103 / 0.400 | 0.843 / 0.154 / 0.214 | 0.644 / 0.231 / 0.606 | 0.549 / 0.269 / 0.544 | 0.684 / 0.249 / 0.352 | 0.935 / 0.038 / 0.067 |
| Always accept | 1.000 / 0.220 / - | 1.000 / 0.220 / - | 1.000 / 0.317 / - | 1.000 / 0.150 / - | 1.000 / 0.150 / - | 1.000 / 0.034 / - |
| CQR-style width gate (cqr_gate) | 0.884 / 0.166 / 0.617 | 0.785 / 0.134 / 0.242 | 0.788 / 0.263 / 0.592 | 0.845 / 0.134 / 0.400 | 0.759 / 0.128 / 0.211 | 0.897 / 0.024 / 0.033 |
| CQR-style width gate, grouped (cqr_gate_grouped) | 0.879 / 0.169 / 0.625 | 0.780 / 0.141 / 0.258 | 0.783 / 0.262 / 0.592 | 0.847 / 0.135 / 0.400 | 0.766 / 0.129 / 0.200 | 0.883 / 0.023 / 0.044 |

**Table 3.** Ablations on London H=1, tau=40%, delta=0.10: acceptance / risk / household exceedance / worst-group exceedance.

| Variant | alpha=0.10 | alpha=0.20 |
|---|---|---|
| main (q_width, 12 h, m=30, household x regime, parent fallback) | 0.447 / 0.047 / 0.058 / 0.358 | 0.677 / 0.094 / 0.058 / 0.408 |
| nofb (small groups abstain) | 0.299 / 0.028 / 0.033 / 0.058 | 0.466 / 0.071 / 0.042 / 0.100 |
| hh_only (household grouping only) | 0.524 / 0.054 / 0.033 / 0.417 | 0.738 / 0.110 / 0.100 / 0.467 |
| block24 (24 h blocks) | 0.426 / 0.042 / 0.058 / 0.158 | 0.680 / 0.087 / 0.050 / 0.225 |
| m10 (grid m=10) | 0.475 / 0.046 / 0.075 / 0.375 | 0.677 / 0.094 / 0.058 / 0.417 |
| score_vol (volatility score) | 0.316 / 0.044 / 0.025 / 0.258 | 0.536 / 0.087 / 0.033 / 0.258 |

**Table 4.** Expected decision cost C(rho) = rho * acc * risk + (1 - acc) for rho = c_FA / c_AB (H=1, tau=40%).

| Dataset | Method | rho=1 | rho=2 | rho=5 | rho=10 | rho=20 | rho=50 |
|---|---|---|---|---|---|---|---|
| UCI235 | always-accept | 0.329 | 0.659 | 1.647 | 3.293 | 6.586 | 16.47 |
| UCI235 | oracle optimum | 0.332 | 0.606 | 0.803 | 0.867 | 0.911 | 0.925 |
| UCI235 | RC3 alpha=0.10 | 0.913 | 0.919 | 0.938 | 0.969 | 1.032 | 1.219 |
| UCI235 | RC3 alpha=0.15 | 0.730 | 0.765 | 0.869 | 1.042 | 1.389 | 2.429 |
| UCI235 | RC3 alpha=0.20 | 0.703 | 0.755 | 0.911 | 1.171 | 1.691 | 3.252 |
| UCI235 | empirical global alpha=0.10 | 0.765 | 0.784 | 0.839 | 0.932 | 1.117 | 1.671 |
| London | always-accept | 0.210 | 0.419 | 1.048 | 2.095 | 4.190 | 10.47 |
| London | oracle optimum | 0.220 | 0.352 | 0.499 | 0.595 | 0.671 | 0.744 |
| London | RC3 alpha=0.10 | 0.561 | 0.577 | 0.625 | 0.705 | 0.866 | 1.346 |
| London | RC3 alpha=0.15 | 0.458 | 0.498 | 0.615 | 0.811 | 1.203 | 2.379 |
| London | RC3 alpha=0.20 | 0.385 | 0.446 | 0.628 | 0.931 | 1.538 | 3.359 |
| London | empirical household alpha=0.10 | 0.364 | 0.425 | 0.608 | 0.914 | 1.526 | 3.363 |

**Table 5.** End-to-end fallback: block-level nMAE of the model (all blocks), of each fallback on all blocks, and of the RC3 + persistence system (net change relative to always-accept).

| Dataset | H | tau | Model (all) | Naive | Persist | q90 | RC3 a=0.10 acc / accepted err / system (persist) / net | RC3 a=0.20 acc / accepted err / system (persist) / net |
|---|---|---|---|---|---|---|---|---|
| UCI235 | 1 | 40% | 0.359 | 0.536 | 0.405 | 0.784 | 0.093 / 0.249 / 0.399 / +0.040 | 0.349 / 0.292 / 0.387 / +0.028 |
| UCI235 | 24 | 40% | 0.464 | 0.545 | 0.412 | 1.087 | 0.000 / - / 0.412 / -0.052 | 0.058 / 0.318 / 0.410 / -0.054 |
| London | 1 | 40% | 0.298 | 0.459 | 0.355 | 0.595 | 0.447 / 0.203 / 0.339 / +0.041 | 0.677 / 0.235 / 0.326 / +0.028 |
| London | 24 | 40% | 0.378 | 0.468 | 0.367 | 0.807 | 0.084 / 0.234 / 0.366 / -0.012 | 0.242 / 0.269 / 0.365 / -0.014 |
| UCI321 | 1 | 10% | 0.048 | 0.074 | 0.082 | 0.087 | 0.835 / 0.045 / 0.052 / +0.005 | 0.881 / 0.045 / 0.051 / +0.003 |
| UCI321 | 24 | 10% | 0.074 | 0.075 | 0.082 | 0.134 | 0.326 / 0.058 / 0.075 / +0.002 | 0.680 / 0.061 / 0.069 / -0.005 |

**Table 6.** Drift and failure boundary (alpha=0.10, delta=0.10, main tau; seed 42): risk by test quarter (Q1-Q4) and exceedance rate under full calibration, single-quarter calibration and cross-household mismatched calibration.

| Dataset | H | RC3 risk Q1 / Q2 / Q3 / Q4 | Always-accept risk Q1-Q4 | Full cal: acc / risk / exc | Quarter cal: acc / risk / exc | Mismatched hh: acc / risk / exc |
|---|---|---|---|---|---|---|
| UCI235 | 1 | 0.034 / 0.059 / 0.107 / 0.085 | 0.253 / 0.372 / 0.380 / 0.312 | 0.093 / 0.067 / 0.000 | 0.000 / - / 0.000 | - |
| London | 1 | 0.039 / 0.049 / 0.052 / 0.060 | 0.190 / 0.235 / 0.232 / 0.220 | 0.447 / 0.047 / 0.058 | 0.203-0.274 / 0.028-0.043 / 0.008-0.025 | 0.480 / 0.101 / 0.233 |
| London | 24 | 0.041 / 0.058 / 0.043 / 0.072 | 0.274 / 0.336 / 0.340 / 0.326 | 0.084 / 0.055 / 0.025 | 0.000 / - / 0.000 | 0.039 / 0.248 / 0.050 |
| UCI321 | 24 | 0.037 / 0.015 / 0.020 / 0.163 | 0.143 / 0.083 / 0.120 / 0.257 | 0.326 / 0.055 / 0.056 | 0.000 / - / 0.000 | 0.247 / 0.120 / 0.122 |
| UCI321 | 1 | 0.011 / 0.004 / 0.015 / 0.042 | 0.018 / 0.014 / 0.031 / 0.071 | 0.835 / 0.017 / 0.000 | 0.594-0.783 / 0.014-0.018 / 0.000 | 0.743 / 0.023 / 0.033 |

**Table 7.** Seed replication of RC3 on the multi-household grid (seeds 42 / 43 / 44; all 420 quantile-head models retrained per seed; entries acc / risk / exceedance at delta=0.10).

| Setting | Acceptance (42 / 43 / 44) | Risk (42 / 43 / 44) | Exceedance (42 / 43 / 44) |
|---|---|---|---|
| London H=1 tau=40%, alpha=0.10 | 0.447 / 0.451 / 0.456 | 0.047 / 0.045 / 0.044 | 0.058 / 0.042 / 0.058 |
| London H=1 tau=40%, alpha=0.20 | 0.677 / 0.675 / 0.677 | 0.094 / 0.101 / 0.096 | 0.058 / 0.075 / 0.067 |
| London H=24 tau=40%, alpha=0.10 | 0.084 / 0.095 / 0.085 | 0.053 / 0.051 / 0.045 | 0.025 / 0.008 / 0.000 |
| London H=24 tau=40%, alpha=0.20 | 0.242 / 0.242 / 0.258 | 0.117 / 0.119 / 0.137 | 0.042 / 0.058 / 0.067 |
| UCI321 H=1 tau=10%, alpha=0.10 | 0.835 / 0.829 / 0.841 | 0.017 / 0.015 / 0.015 | 0.000 / 0.000 / 0.000 |
| UCI321 H=1 tau=10%, alpha=0.20 | 0.881 / 0.882 / 0.876 | 0.019 / 0.019 / 0.018 | 0.000 / 0.000 / 0.000 |
| UCI321 H=24 tau=10%, alpha=0.10 | 0.326 / 0.320 / 0.328 | 0.057 / 0.060 / 0.052 | 0.056 / 0.044 / 0.056 |
| UCI321 H=24 tau=10%, alpha=0.20 | 0.680 / 0.684 / 0.648 | 0.076 / 0.073 / 0.064 | 0.022 / 0.022 / 0.011 |

**Table 8.** H=24 power remedies for RC3 (3-seed means, delta=0.10): standard (cal 25% / test 20%, 24 h issuance), stride-12 (24 h forecast issued every 12 h, one decision block per issued forecast) and cal40 (cal 40% / test 5%).

| Dataset | tau | alpha | Setting | acc | risk | exceed | abstain |
|---|---|---|---|---|---|---|---|
| London | 40% | 0.10 | standard | 0.088 | 0.049 | 0.011 | 0.869 |
| London | 40% | 0.10 | stride-12 | 0.121 | 0.056 | 0.019 | 0.831 |
| London | 40% | 0.10 | cal40 | 0.118 | 0.044 | 0.019 | 0.844 |
| London | 40% | 0.20 | standard | 0.247 | 0.124 | 0.056 | 0.672 |
| London | 40% | 0.20 | stride-12 | 0.290 | 0.125 | 0.067 | 0.536 |
| London | 40% | 0.20 | cal40 | 0.254 | 0.101 | 0.039 | 0.664 |
| UCI321 | 10% | 0.10 | standard | 0.324 | 0.057 | 0.052 | 0.570 |
| UCI321 | 10% | 0.10 | stride-12 | 0.422 | 0.064 | 0.070 | 0.415 |
| UCI321 | 10% | 0.10 | cal40 | 0.328 | 0.170 | 0.267 | 0.496 |
| UCI321 | 10% | 0.20 | standard | 0.671 | 0.071 | 0.019 | 0.252 |
| UCI321 | 10% | 0.20 | stride-12 | 0.690 | 0.076 | 0.030 | 0.185 |
| UCI321 | 10% | 0.20 | cal40 | 0.621 | 0.142 | 0.181 | 0.219 |

---

"""

FIGURES = """## Figures

![**Fig. 1.** Risk-coverage: test block risk versus acceptance rate for RC3 and baselines over the alpha grid (left: London H=1, tau=40%; right: UCI321 H=24, tau=10%; mean over households and backbones).](figures/fig_m3_risk_coverage.png)

![**Fig. 2.** Per-household test risk distributions (RC3 vs empirical household, Global-LTT, CAP online and always-accept) for London H=1, tau=40%, alpha=0.10 (left) and UCI321 H=1, tau=10%, alpha=0.10 (right).](figures/fig_m3_household_risk.png)

![**Fig. 3.** Nominal alpha versus empirical test risk (mean over households) for RC3 and baselines; the dashed line is y = x. RC3 remains below the diagonal in all panels, whereas unguaranteed baselines cross it for alpha >= 0.10.](figures/fig_m4_nominal_vs_empirical.png)

![**Fig. 4.** Expected decision cost versus the cost ratio rho = c_FA / c_AB (left: UCI235 H=1, tau=40%; right: London H=1, tau=40%); RC3 at alpha=0.10 approaches the oracle-optimal cost for rho >= 10.](figures/fig_m3_cost.png)

![**Fig. 5.** End-to-end fallback: block-level nMAE of always-accept, always-fallback, oracle-safe and RC3 (alpha=0.10, 0.20) with seasonal-naive and persistence fallbacks.](figures/fig_m4_fallback.png)

![**Fig. 6.** Test-quarter risk drift for RC3 (alpha=0.10, 0.20) and always-accept (UCI235 H=1; London H=1; UCI321 H=24).](figures/fig_m4_drift.png)

![**Fig. 7.** Failure boundary of the guarantee: exceedance rate under single-quarter calibration and cross-household mismatched calibration versus full per-household calibration (dashed line: delta = 0.10).](figures/fig_m4_failure_boundary.png)

![**Fig. 8.** Seed replication: acceptance and household exceedance rate for RC3 and baselines for seeds 42, 43 and 44 (dots) in three settings; dashed line: delta = 0.10.](figures/fig_m5_multiseed.png)

![**Fig. 9.** H=24 power remedy: standard 24 h issuance versus stride-12 issuance (3-seed means) for RC3, showing acceptance, exceedance and abstention (cal40 results are in Table 8 and the supplementary figure fig_m5_cal40).](figures/fig_m5_h24_stride12.png)

---

"""


SEC59 = """### 5.9 Multi-seed replication and H=24 power remedies

The multi-household results in §5.3-5.4 were originally computed with a single seed (42) for all 420 quantile-head models. To quantify seed-sampling uncertainty we retrained the entire multi-household grid with seeds 43 and 44 (840 additional runs) and recomputed all RC3 and baseline metrics; Table 7 reports the per-seed values. The conclusions are unchanged and the spread is small: on London H=1, tau=40%, alpha=0.10/0.20, RC3 acceptance is 0.447/0.677, 0.451/0.675 and 0.456/0.677 for seeds 42/43/44 (SD <= 0.004), risk is 0.047/0.094, 0.045/0.101 and 0.044/0.096 (SD <= 0.004), and household exceedance is 5.8%/5.8%, 4.2%/7.5% and 5.8%/6.7% (SD <= 0.010). On UCI321 H=24, tau=10%, acceptance is 0.326/0.680, 0.320/0.684 and 0.328/0.648, risk is 0.057/0.076, 0.060/0.073 and 0.052/0.064, and exceedance is 5.6%/2.2%, 4.4%/2.2% and 5.6%/1.1%. Table 2 therefore reports three-seed means (seed SD <= 0.02 throughout); the single-seed numbers quoted in §5.3-5.4 differ by at most 0.012. Unguaranteed baselines remain far above delta: averaged over the three seeds, empirical-household, empirical-pooled, Global-LTT and CAP exceed delta=0.10 at 30.8%, 38.6%, 35.0% and 40.0% of London households (H=1, tau=40%, alpha=0.10), against 5.3% for RC3. The ablation (Table 3), decision-cost (Table 4), fallback (Table 5) and drift/failure-boundary (Table 6) analyses remain single-seed (42) for the multi-household data (the UCI235 cost analysis uses the five M1 seeds) and are reported as such.

We also tested two remedies for the H=24 power limitation (§6, limitation 8). (i) Stride-12 issuance: issuing a 24 h forecast every 12 h and treating each issued forecast as one decision block roughly doubles the number of calibration blocks (about 365 instead of 183 per household), at the price of overlapping windows and dependent blocks. (ii) Longer calibration: train 55% / calibration 40% / test 5%, keeping the models unchanged. Table 8 reports both. Stride-12 raises RC3 acceptance modestly and safely: on UCI321 H=24, tau=10%, alpha=0.10 acceptance goes from 0.324 to 0.422 (abstention 0.570 to 0.415) with risk 0.057 to 0.064 and exceedance 5.2% to 7.0%; on London H=24, tau=40%, alpha=0.20 acceptance goes from 0.247 to 0.290 with exceedance 5.6% to 6.7%. It does not remove the power limit (London abstention remains 53-83%). Longer calibration is not a safe remedy: because the test window shrinks to 5% of the series and falls in the drift-heavy tail, UCI321 H=24 exceedance rises to 26.7% (alpha=0.10) and 18.1% (alpha=0.20), while London H=24 changes only marginally (acceptance 0.247 to 0.254 at alpha=0.20). We therefore report H=24 as a sample-size-limited regime and recommend longer series or rolling recalibration rather than window reallocation.

"""

LIM8_OLD = "(8) Multi-household results use a single seed (42) for all 420 quantile-head models, whereas UCI235 uses five seeds; multi-seed replication of the multi-household grid is left for future work, so multi-household estimates of exceedance rates carry seed-sampling uncertainty in addition to the across-household bootstrap CIs reported in §5.8."
LIM8_NEW = "(8) Multi-household results are averaged over three seeds (42-44) with seed SD <= 0.02, whereas the ablation, decision-cost, fallback and drift analyses remain single-seed (42) for the multi-household data. H=24 remains sample-size limited: stride-12 issuance raises acceptance only modestly (e.g., UCI321 H=24, alpha=0.10: 0.324 to 0.422) and longer calibration is unsafe because the shrunken test window falls in the drift-heavy tail (UCI321 H=24 exceedance 26.7%); longer series or rolling recalibration are needed."


TABLE9 = """**Table 9.** Deployment guidance: when abstention is worth its cost, by cost ratio rho = c_FA / c_AB (H=1; UCI235 and London, tau=40%; H=24 system-level effects from Table 5).

| Cost ratio rho | Always-accept vs RC3 (alpha=0.10) | Recommended action |
|---|---|---|
| rho <= 2 | always-accept near-optimal (UCI235 0.329-0.659 vs RC3 0.913-0.919; London 0.210-0.419 vs 0.561-0.577) | do not abstain: always-accept; RC3 is over-conservative |
| 2 < rho < 10 | RC3 cost falls monotonically as rho grows (UCI235 0.919 -> 0.938 at rho=2 -> 5; London 0.577 -> 0.625) | transition region: estimate c_FA/c_AB for the application and set alpha ~ 1/(1+rho) |
| rho >= 10 | RC3 approaches the oracle optimum (UCI235 0.969 vs 0.867; London 0.705 vs 0.595); H=1: the certificate matters when acceptance triggers an irreversible action; H=24: persistence fallback lowers system error by 0.005-0.054 | use RC3; at H=24 pair it with persistence fallback |

"""

DISC_ADD = """**Engineering meaning of tau, and who uses RC3 at H=1.** The tolerance tau is a user decision parameter, not a property of the method: the guarantee holds for every tau, and a tighter tau produces more bad blocks, so RC3 abstains more often. Abstaining when the target cannot be certified is the intended behaviour of a finite-sample guarantee, not a failure of the method. UCI235 is a single highly volatile household (large power pulses from water heating and cooling), and tau=40% is the level at which a certificate is feasible there; on the easier and mid-difficulty multi-household data, RC3 keeps the target at the tight tolerance tau=10% with acceptance 0.835-0.881 (H=1, exceedance 0%) and 0.324-0.671 (H=24, exceedance 1.9-5.2%) (Tables 2 and 8). In engineering terms, tau is the admissible error as a fraction of the recent 24 h mean load: tau=10% corresponds to fine dispatch and real-time balancing, tau=20-40% to coarse early warning and demand-response triggering; the tighter the tolerance, the higher the cost of a false acceptance and hence the larger rho, which closes the loop between tau, alpha ~ 1/(1+rho) and the cost curve of §5.5.

**When to use RC3: a deployment guide.** RC3 is a risk-control layer, not an accuracy method: at H=1 its fallbacks (seasonal naive, persistence, q90) are worse than the model, so the system-level error rises by 0.003-0.041 (Table 5). This quantifies the price of abstention, and that price is exactly what the cost ratio rho decides. Table 9 turns the cost analysis into an operating rule: for rho <= 2 abstention does not pay and always-accept is near-optimal; for 2 < rho < 10 the benefit grows with rho and the application should compute its own c_FA/c_AB; for rho >= 10 RC3 approaches the oracle-optimal cost and the certificate is worth its coverage cost. H=1 RC3 therefore targets settings where an accepted forecast triggers an irreversible or expensive action (automatic dispatch, hour-ahead bidding, demand-response contracting) rather than average-accuracy improvement; H=24 RC3 targets day-ahead nomination with rolling recalibration, where persistence is a competitive fallback and can lower the system error by up to 0.054.

"""

BODY_FIX = [
    ("We consider four scores: (i) **q_width**", "We consider five scores: (i) **q_width**"),
    ("(iii) **disagree** and (iv) **ens_var**: inter-backbone disagreement and ensemble variance.",
     "(iii) **disagree** and (iv) **ens_var**: inter-backbone disagreement and ensemble variance; (v) **volatility** (reference gate): the normalized standard deviation of the last 24 h of load, used as a model-free control score in §5.1 and §5.4."),
    ("Window-level (descriptive) risk is 0.22–0.25, much higher than block-level risk, confirming that the block is the right decision unit.",
     "Window-level (descriptive) risk is 0.22–0.25, much higher than block-level risk; block risk is lower mainly because e_B averages H window errors (variance reduction), not because blocks are intrinsically easier. The decision unit is the block because the system accepts or abstains on whole blocks, i.e. on one operational decision (a 12 h dispatch window at H=1 or a 24 h day-ahead nomination at H=24)."),
    ("Hence α* ≈ 1/(1+ρ):", "Hence, under the idealized cost model (where the decision is made on the true posterior risk), the practical operating rule is α* ≈ 1/(1+ρ):"),
    ("primary operating points: UCI235 H=1 τ=40% α ∈ {0.10, 0.15, 0.20}; London H=1 τ=40%; UCI321 H=24 τ=10% (H=1 τ=40% is saturated and not informative).",
     "primary operating points: UCI235 H=1 τ=40% α ∈ {0.10, 0.15, 0.20}; London H=1 τ=40%; UCI321 H=24 τ=10% (H=1 τ=40% is saturated and not informative).\n\n**Reproducibility and computing environment.** All experiments ran locally on a single workstation (Intel Core i9-12900, 24 threads; 64 GB RAM; NVIDIA RTX A5000, 24 GB) with Python 3.12, PyTorch 2.14 (CUDA 12.6), scikit-learn, NumPy/SciPy and pandas 3.1. Seeds are fixed per experiment (UCI235: 42–46; multi-household: 42–44); training is deterministic given the seed apart from mini-batch shuffling. All result tables and figures are regenerated from frozen CSV caches whose SHA-256 manifest (47 files) is distributed with the code."),
    ("and reviews/comparatives [32, 33, 42].",
     "and reviews/comparatives [32, 33, 42]. Conformal calibration is now applied directly to load forecasting: adaptive conformal inference with Mamba and recurrent backbones for probabilistic STLF [43], and conformal prediction for building heating and cooling load uncertainty [44]; these works target interval coverage and width rather than the error rate among accepted point forecasts."),
    ("(v) at H=24, either extend calibration or accept low coverage—or use persistence as the fallback, which can be better than the model.",
     "(v) at H=24, either extend calibration or accept low coverage—or use persistence as the fallback, which can be better than the model; (vi) do not abstain when ρ ≤ 2 (always-accept is then near-optimal and RC3 is over-conservative), and treat 2 < ρ < 10 as a transition region (Table 9)."),
    ("**Limitations.** (1) The guarantee is marginal", DISC_ADD + "**Limitations.** (1) The guarantee is marginal"),
    ("For multi-household results, the primary grouping for evaluation of worst-group risk is household × regime.",
     "For multi-household results, the primary grouping for evaluation of worst-group risk is household × regime. We also evaluate a CQR-style width-quantile gate: `cqr_gate` accepts the narrowest (1−α) fraction of blocks using the (1−α)-quantile of calibration block widths per household, and `cqr_gate_grouped` applies the same rule per household × regime with the household threshold as fallback; neither uses risk calibration or LTT (seed 42, §5.10)."),
]

SEC510 = """### 5.10 Why not a CQR-style width-quantile gate?

A natural alternative to RC3 is to use the quantile interval itself as a gate: accept the blocks with the narrowest intervals, setting the threshold to the (1−alpha)-quantile of calibration block widths (CQR-style width gate; no risk calibration, no LTT; `cqr_gate` per household and `cqr_gate_grouped` per household × regime with household fallback). The gate accepts the intended fraction (0.76-0.90 on average) but does not control the accepted-set error rate (Table 2): on London H=1, tau=40%, alpha=0.10/0.20, risk is 0.166/0.134 with 61.7%/24.2% of households above alpha (grouped: 0.169/0.141, 62.5%/25.8%); on London H=24 the risk reaches 0.263-0.281 with 59-88% exceedance; on UCI321 H=24, tau=10%, risk is 0.134/0.128 with 40.0%/21.1% exceedance. Only on the easy UCI321 H=1 setting (always-accept risk 0.034) does the width gate stay below alpha (risk 0.024/0.023, exceedance 3.3%/1.1%). The reason is structural: interval width controls marginal coverage, not the error rate conditional on acceptance, and narrow intervals are not narrow enough on the hard blocks that dominate the tail. Calibrating the threshold on the accepted-set risk (RC3, with Mondrian groups, block aggregation and LTT) is therefore necessary, not cosmetic.

"""

REF_ADD = ("[43] Suresh, V., Swain, A., Revathi, B. S., Guerrero, J. M. (2025). Mamba based adaptive conformal inference for probabilistic short-term load forecasting. "
           "Knowledge-Based Systems 328:114222. DOI 10.1016/j.knosys.2025.114222.\n"
           "[44] Borrotti, M. (2024). Quantifying Uncertainty with Conformal Prediction for Heating and Cooling Load Forecasting in Building Performance Simulation. "
           "Energies 17(17):4348. DOI 10.3390/en17174348.\n")


def main():
    src = (AJSE / "21_M5_论文初稿_v1.md").read_text(encoding="utf-8")
    body = src[src.index("## Abstract"):]
    body = body.split("## Declarations")[0].rstrip() + "\n\n"
    body = body.replace("## 6 Discussion", SEC59 + SEC510 + "## 6 Discussion", 1)
    body = body.replace(LIM8_OLD, LIM8_NEW)
    body = body.replace("α* = 1/(1+ρ)", "α* ≈ 1/(1+ρ)")
    for a, b in BODY_FIX:
        assert a in body, f"body fix not found: {a[:70]}"
        body = body.replace(a, b)
    refs_txt = src[src.index("## References"):src.index("## Tables (manuscript-ready)")].rstrip()
    # ---- renumber references: drop 46 (duplicate of 6) and 52 (weak background) ----
    entries = re.findall(r"^\[(\d+)\]\s+(.*)$", refs_txt, flags=re.M)
    keep = [(int(n), t) for n, t in entries if int(n) not in (46, 52)]
    mapping = {old: i + 1 for i, (old, _) in enumerate(keep)}
    # drop in-text "[15 §4.5]" style pointers to internal docs
    body = re.sub(r"\s*;\s*see \[15[^\]]*\]", "; see the supplementary material", body)
    body = re.sub(r"\s*\[15\s*§[^\]]*\]", "", body)
    # replace numeric citations in body (before References)
    def repl(m):
        nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
        new = [mapping.get(n, n) for n in nums]
        return "[" + ", ".join(str(x) for x in new) + "]"
    body = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", repl, body)
    refs_new = "## References\n\n" + "\n".join(f"[{i + 1}] {t}" for i, (_, t) in enumerate(keep)) + "\n\n"
    # ---- volume/pages completed 2026-12-23 (verified against publisher pages) ----
    REF_FIX = {
        "Gibbs, I., Candès, E. (2022). Conformal Inference for Online Prediction with Arbitrary Distribution Shifts. arXiv:2208.08401.":
            "Gibbs, I., Candès, E. J. (2024). Conformal Inference for Online Prediction with Arbitrary Distribution Shifts. Journal of Machine Learning Research 25(162):1–36; arXiv:2208.08401.",
        "Bao, Y., Huo, Y., Ren, H., Zou, C. (2025). CAP: A General Algorithm for Online Selective Conformal Prediction with FCR Control. JMLR 26 (2025); arXiv:2403.07728.":
            "Bao, Y., Huo, Y., Ren, H., Zou, C. (2025). CAP: A General Algorithm for Online Selective Conformal Prediction with FCR Control. Journal of Machine Learning Research 26(287):1–74; arXiv:2403.07728.",
        "Kaur, D., Islam, S. N., Mahmud, M. A., Haque, M. E., Dong, Z. Y. (2022). Energy forecasting in smart grid systems: recent advancements in probabilistic deep learning. IET Generation, Transmission & Distribution. DOI 10.1049/gtd2.12603.":
            "Kaur, D., Islam, S. N., Mahmud, M. A., Haque, M. E., Dong, Z. Y. (2022). Energy forecasting in smart grid systems: recent advancements in probabilistic deep learning. IET Generation, Transmission & Distribution 16(22):4461–4479. DOI 10.1049/gtd2.12603.",
    }
    for a, b in REF_FIX.items():
        assert a in refs_new, f"reference not found for fix: {a[:60]}"
        refs_new = refs_new.replace(a, b)
    refs_new = refs_new.rstrip() + "\n" + REF_ADD + "\n"
    tables = TABLES.replace("\n---\n\n", "\n" + TABLE9 + "---\n\n")
    assert TABLE9 in tables
    figs = FIGURES
    for i in range(9, 0, -1):
        figs = figs.replace(f"**Fig. {i}.**", f"**Fig. {i + 1}.**")
    FIG1 = ("![**Fig. 1.** RC3 framework: quantile forecaster (q10/q50/q90, q50 = point forecast) -> difficulty score s (q_width, err_pred, or volatility) "
            "-> block aggregation (s_B = max s, e_B = mean e) -> Mondrian groups (household x regime, with a household parent group) "
            "-> LTT threshold selection on the Lambda grid (binomial lower-tail p-values + Holm correction, n_min and n_min,total) "
            "-> per-block accept/abstain decision -> fallback (seasonal naive, persistence, q90) and system-level error. "
            "The optional online layer updates lambda on the test stream and is empirical, not guaranteed.](figures/fig_m5_framework.png)\n\n")
    figs = figs.replace("## Figures\n\n", "## Figures\n\n" + FIG1, 1)
    assert "**Fig. 10.**" in figs and "fig_m5_framework.png" in figs
    md = FRONT + body + DECLARATIONS + tables + figs + refs_new
    for a, b in (("∈", " in "), ("≤", "<="), ("≥", ">="), ("≈", "~"), ("−", "-"), ("×", "x"), ("→", "->")):
        md = md.replace(a, b)
    (SUB / "manuscript.md").write_text(md, encoding="utf-8")
    print("wrote manuscript.md", len(md), "chars;", len(keep), "references")
    # ---- pandoc conversions ----
    md_path = str(SUB / "manuscript.md")
    cmds = [
        ["pandoc", md_path, "-o", str(SUB / "manuscript.docx"), "--resource-path", str(SUB)],
        ["pandoc", md_path, "-o", str(SUB / "manuscript.tex"), "-s", "--resource-path", str(SUB)],
        ["pandoc", md_path, "-o", str(SUB / "manuscript.pdf"), "--resource-path", str(SUB),
         "--pdf-engine=xelatex", "-V", "geometry:margin=1in", "-V", "fontsize=11pt",
         "-V", "mainfont=Times New Roman", "-V", "CJKmainfont=SimSun"],
    ]
    for c in cmds:
        r = subprocess.run(c, capture_output=True, text=True)
        print(c[2], "rc=", r.returncode, (r.stderr or "")[-300:].replace("\n", " "))


if __name__ == "__main__":
    main()
