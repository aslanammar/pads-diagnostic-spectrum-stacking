# Diagnostic-spectrum stacking (DSS) for smartwatch diagnosis of Parkinson's disease

Code, analysis protocol, experiment log and result tables for the study
**"Learning the Whole Diagnostic Spectrum: Smartwatch Examination and Non-Motor Symptoms for Detecting Parkinson's
Disease and Separating It from Its Mimics"** (IEEE JBHI submission).

Data: [PADS v1.0.0](https://physionet.org/content/parkinsons-disease-smartwatch/1.0.0/) (PhysioNet, open access,
CC BY-NC-SA 4.0; not redistributed here). 469 participants (276 Parkinson's disease, 114 differential diagnoses, 79
healthy controls), 11-step neurological examination with an Apple Watch on each wrist, 30-item non-motor symptom
questionnaire.

## Method
DSS = (i) a **motor expert**: multinomial LightGBM over the whole diagnostic spectrum (PD, HC, essential tremor,
atypical parkinsonism, multiple sclerosis, other movement disorders), trained on every participant outside the test
fold and on three overlapping half-length segment views of every recording (gyroscope features, wrists ordered as more
and less affected); the binary score is P(PD) / (P(PD) + P(task negatives)); (ii) a **questionnaire expert**
(L2 logistic regression); (iii) stacking with a logistic-regression meta-learner (frozen) or equal-weight logit
averaging (DSS-EW, post hoc).

## Main results (10 x 5-fold subject-level CV, identical folds for all methods; per-fold means)

| Method | PD vs HC AUROC | PD vs HC BA | PD vs DD AUROC | PD vs DD BA |
|---|---|---|---|---|
| **DSS (frozen)** | **98.0** | **93.2** | 83.0 | 73.5 |
| DSS-EW (post hoc) | 97.9 | 92.0 | **83.5** | 74.0 |
| Band power + NMS LR (NeuroEdge-X M1+M2, re-implemented) | 95.7 | 89.1 | 80.2 | 70.6 |
| Varghese et al. pipeline, re-implemented (1 repeat) | 95.4 | 87.5 | 80.1 | 69.4 |
| NMS questionnaire LR | 93.8 | 87.1 | 76.1 | 69.0 |
| Published: NeuroEdge-X (3 x 5-fold) | 97.0 | 91.0 | 82.7 | 75.0 |
| Published: Varghese et al. 2024 (5-fold) | – | 91.2 | – | 72.4 |

Lockbox (25 % held out before modelling, tested once): DSS AUROC 0.972 (PD vs HC) and 0.769 (PD vs DD; comparators
0.79–0.80, differences not significant). PD vs essential tremor AUROC 0.94; PD vs atypical parkinsonism 0.67.
Pre-specified examination-contrast features did not help (reported as a negative result).

## Layout
- `protocol.md` — analysis protocol written before data access, dated amendments A1–A4.
- `experiment_log.md` — every development and evaluation run, including rejected ideas.
- `notebooks/` — code: `dl_pads.py` (download with SHA256 check), `pd_prep.py` (signals, splits), `pd_features.py`,
  `pd_lib.py`, `pd_methods.py` (DSS, ablations, comparators), `pd_baselines.py` (Varghese replica, band-power
  features), `pd_deep.py` (window-level CNN / interleaved attention), `pd_rocket.py`, `pd_psd.py` (development only),
  `dev_run.py` (development CV), `pd_final.py` (lockbox and E-CV), `pd_report.py`, `pd_analysis.py`, `pd_stats.py`.
- `outputs/tables/` — result tables used in the paper; `outputs/dev/dev_results.csv` — all development runs.
- `paper/` — figure scripts (manuscript files are not part of the repository).

## Reproduce
```
py notebooks/dl_pads.py            # needs data/raw/SHA256SUMS.txt from PhysioNet
py notebooks/pd_prep.py
py notebooks/pd_features.py; py notebooks/pd_features.py views; py notebooks/pd_baselines.py
py notebooks/pd_final.py lockbox dss dss_ew nms_lr bandpower_nms_lr ...
py notebooks/pd_final.py ecv dss dss_ew nms_lr bandpower_nms_lr ...
py notebooks/pd_report.py dss; py notebooks/pd_analysis.py
```
Python 3.13, numpy, scipy, pandas, scikit-learn 1.10, LightGBM 4.7, CatBoost, PyTorch 2.15 (CPU). Everything runs on
a CPU; DSS needs a few seconds per training fold.

Licence: MIT (code). The PADS data remain under their own licence.
