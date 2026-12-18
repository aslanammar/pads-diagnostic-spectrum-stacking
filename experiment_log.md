# Experiment log — PADS smartwatch: Parkinson's disease detection and differential diagnosis

Metrics are subject-level unless stated. "dev-CV" = repeated stratified 5-fold CV inside the development set (75 %).
Lockbox (25 %) results appear only after the FROZEN entry.

## 2026-12-17 — setup
- Topic chosen after literature scan. Considered: P12/P19 irregular ICU time series (rejected: very crowded, five-split
  std ~2 AUROC exceeds the gaps between published methods, several conflicting protocols/labels); PADS (chosen: new
  disease (neurology) and modality (wrist IMU), open access, CPU-feasible, published subject-level results with room
  for improvement on the clinically decisive PD-vs-DD task).
- Literature targets (subject-level): Varghese 2024 BA PD/HC 91.16, PD/DD 72.42 (watch only 78.99 / 69.18);
  NeuroEdge-X 2026 BA 91.0 / 75.0, AUROC 97.0 / 82.7 (motion only BA 81.8 / 68.7). arXiv 2604.18372 reports
  window-level AUROC 0.963 / 0.960 and patient-level AUROC 1.000 — not comparable (window-level; patient-level
  saturation is implausible for PD vs DD and suggests an evaluation problem).
- protocol.md v1.0 written before download.

## 2026-12-17 — data
- PADS v1.0.0 downloaded from the PhysioNet open-data S3 mirror (zip endpoint ~10 kB/s); 12,6xx files, SHA256 verified,
  0 failures (scripts/ and preprocessed binaries skipped). Labels: PD 276, HC 79, DD 114 (Other Movement Disorders 60,
  Essential Tremor 28, Atypical Parkinsonism 15, Multiple Sclerosis 11) — matches NeuroEdge-X; arXiv 2604.18372's
  291/79/99 does not match the release.
- Recording lengths: Relaxed, RelaxedTask, Entrainment 2048 samples (20.48 s), others 1024 (10.24 s); acceleration is
  gravity-free (values ~0.01 g at rest).
- Lockbox (seed 2026, stratified by group x sex): PD 70, DD 28, HC 20. Development: PD 206, DD 86, HC 59.
  dev-CV = 3 x 5-fold inside development (seeds 100-102).

## 2026-12-17 — development round 1 (dev-CV, pooled-per-repeat AUROC, PD vs DD / PD vs HC)
- NMS LR (C 0.1): 0.776 / 0.941. Band power LR: 0.695 / 0.849. Band power + NMS LR (NeuroEdge-X M1+M2 style): 0.786 / 0.950.
- Per-recording features, LightGBM: more/less-affected ordering 0.741 / 0.894; left/right ordering 0.720 / 0.895.
- Examination contrasts + asymmetry + coherence added: 0.718 / 0.894 (worse); contrasts alone 0.645 / 0.846. H1 (exam
  contrasts add information) NOT supported in this form.
- Stack (motor LightGBM + NMS LR, LR meta on inner OOF logits): 0.822 / 0.972; with contrasts 0.812 / 0.972.
- Task-group means (rest/posture/kinetic/entrain) LR 0.704 / 0.902; LightGBM 0.708 / 0.877. Per-task LR experts + NMS
  0.825 / 0.970. Adding band-power or contrast experts to the stack: 0.813–0.818 (no gain).
- Univariate (dev): strongest PD-vs-DD motor features = low-frequency (0.5–3 Hz) movement power while holding the 1-kg
  weight (lower in PD, AUROC 0.69) and postural tremor spectral concentration (lower in PD); NMS item 2 (smell/taste) 0.68.
  PD-vs-HC: posture tremor-band power 0.81, NMS sum 0.91.
- Differential-aware multinomial motor model (PD + DD subtypes, subtypes < 8 merged): motor 0.751 (vs 0.741 binary);
  stack with NMS 0.830.
- MiniRocket expert (per task, 12 ch at 50 Hz, fitted in training folds): motor 0.706; added to stack 0.831 (+0.001,
  12 min) → dropped.
- Diagnostic-spectrum model (all groups incl. HC as classes, trained on every non-test participant): motor 0.752;
  3 overlapping half-length segment views per participant: 0.755; both: 0.758.

## 2026-12-17 — development round 2 (PD vs DD unless stated; pooled AUROC, dev-CV)
- Motor classifiers on per-recording features (multinomial over subclasses): ExtraTrees 0.756, RandomForest 0.753,
  slow/fast LightGBM 0.749/0.750, extra-trees LightGBM 0.749, binary ExtraTrees 0.757, 5-seed bagged LightGBM 0.758.
  Feature subsets: more-affected side only 0.731, gyroscope only 0.759, accelerometer only 0.731, contrast-feature types
  only 0.756. → motor signal plateaus at ~0.75–0.76 regardless of learner.
- Movement-quality features v2 (95th-percentile magnitude, active fraction, broadband decrement, low-frequency rhythm,
  SPARC, bimanual correlation): 0.736 (worse than v1 0.751) → rejected.
- Compact examination indices (23 neurologist-style scores: rest/postural/kinetic tremor, ratios, frequency,
  distraction, re-emergence, load shift, entrainment shift, asymmetry, coherence, bradykinesia proxies): LR 0.688,
  LightGBM 0.693; added to motor + NMS stack 0.830 (no gain).
- Full-resolution log-PSD LightGBM (multinomial): 0.706.
- Stacks: motor-multinomial + binary-ExtraTrees + NMS 0.831 / PD-HC 0.974. Per-fold mean AUROC ≈ pooled + 0.003.
- SpecNet (shared 1-D conv over full-resolution log-PSD of the 44 recordings, attention pooling, trained on all
  diagnostic classes, 60 epochs, 1 seed): 0.687 alone → rejected.
- Diagnostic-spectrum motor model with 3 segment views (spvw) + NMS stack: **0.839 (BA 0.748) / PD-HC 0.979 (BA 0.900)**
  — best so far. Adding the binary multinomial motor expert (mcrec) to it: 0.836 / 0.977 (no gain).

## 2026-12-17 — development round 3 and FREEZE
- Gyroscope-only spectrum-view expert + NMS (spvwG.nms): **0.842 (BA 0.771) / PD-HC 0.979 (BA 0.916)**; motion only
  0.755 / 0.915. 3-seed bagging 0.843 / 0.979 (3x cost, not adopted). Accelerometer + gyroscope (spvw.nms) 0.839 / 0.979.
- Ablations (dev): without all-class training 0.835 / 0.980; without views 0.835 / 0.974; NMS C 0.03 0.839 / 0.976,
  C 0.3 0.843 / 0.979 (C 0.1 kept). ExtraTrees as spectrum learner 0.828.
- About 60 configurations were evaluated on dev-CV; the selected configuration is therefore optimistically estimated on
  dev — the lockbox is the check.
- **FROZEN 2026-12-17: DSS = mx_spvwG.nms (protocol amendment A1).** Lockbox and E-CV not yet run.

## 2026-12-17 — final evaluation of the FROZEN DSS (first look)
- Lockbox (n = 98 PD/DD, 90 PD/HC; trained on development set): DSS PD-DD AUROC 0.769 (BA 0.639), PD-HC 0.972 (BA 0.886).
  Comparators on the same lockbox: band power + NMS LR 0.797 / 0.963; NMS LR 0.691 / 0.922; band power LR 0.751 / 0.888;
  DSS motion only 0.776 / 0.923; CNN (window-level) PD-DD 0.730. The questionnaire is much less informative in the
  lockbox subset (NMS-only 0.691 vs 0.776 on dev-CV), so the stack's weight on NMS hurts there.
- E-CV (10 x 5-fold, all 469): DSS PD-DD AUROC 0.827 (per-fold mean 0.830 ± 0.050), BA 0.735 ± 0.055; PD-HC AUROC
  0.979 (0.980 ± 0.017), BA 0.932 ± 0.036; motion only PD-DD 0.766 (0.772 ± 0.060), BA 0.691 ± 0.053.
  vs NeuroEdge-X (3 x 5): PD-HC 97.04 / BA 91.01 (exceeded); PD-DD AUROC 82.74 (matched), BA 75.03 (not reached).
- Decision: keep DSS (frozen) as the primary result. A post-hoc round restricted to dev-CV selection may follow; any
  variant from it is labelled post-hoc because the lockbox and E-CV results were seen.
- History fields (exploration only, not predictors): family history positive ET 16/28 vs PD 74/276; tremor improves
  with alcohol ET 8/28 vs PD 16/276; male PD 71 % vs other movement disorders 40 %.

## 2026-12-17 — post-hoc round (dev-CV only for selection; disclosed as protocol A4)
- Equal-error threshold: 0.842 (BA 0.774 vs 0.771). Equal-weight fusion of standardised expert logits (DSS-EW):
  **0.852** (BA 0.762; with EER 0.771) / PD-HC 0.978. + band-power expert 0.838 (LR meta) / 0.829 (equal weights);
  + examination indices 0.842. → DSS-EW (Youden threshold) taken to E-CV and lockbox as post-hoc secondary result.
- E-CV comparators so far: CNN (window-level, 3 repeats) PD-DD 0.586 pooled (per-fold 0.633); band power + NMS LR
  0.801 / 0.957 (NeuroEdge-X reported 80.14 / 94.96 for the same design → our replication is close).
- Varghese replica lockbox PD-DD (watch only) AUROC 0.761, BA 0.682; one lockbox fit took 728 s.

## 2026-12-17/18 — remaining comparators
- E-CV (repeat 0): Varghese replica watch + NMS PD-DD AUROC 0.797 (BA 0.694), PD-HC 0.950 (BA 0.875; published BA 91.16).
- E-CV: CNN PD-HC 0.791 (per-fold 0.831), BA 0.730; ablations: no all-class 0.821 / 0.979, no views 0.813 / 0.971,
  binary 0.809 / 0.969, acc + gyro 0.822 / 0.978, round-1 stack 0.809 / 0.970; DSS + age/sex PD-DD 0.826.
- DSS-EW (post hoc) E-CV 0.835 / 0.980 (BA 0.740 / 0.920); lockbox 0.772 / 0.979.
- Subtypes (DSS, E-CV): PD vs ET 0.937, other MD 0.836, MS 0.795, AP 0.673. Sex/age subgroups similar.
- Stopped for compute (protocol A5): Varghese watch-only E-CV, interleaved-attention lockbox fit (>2.5 h, no result).

## 2026-12-18 — protocol A6 (post hoc): ten pre-listed PD-vs-DD candidates
- Requested after the final results: try to exceed the published PD-vs-DD result. Ten candidates, the selection rule
  (dev-CV PD-DD AUROC) and the claim rule were written into protocol.md (A6) before any A6 code ran.
- Code: notebooks/pd_a6.py (candidates), notebooks/pd_a6_report.py (selection, nested selection, tests); A6 E-CV and
  lockbox predictions are written to outputs/preds_a6 so the frozen-analysis tables stay unchanged. run_cv now also
  stores the inner-CV AUROC of every outer fit (column inner_auc), which the nested-selection estimate uses.
- dev-CV PD-DD AUROC (selection criterion): C10 bagew 0.854 (selected), C4 cost 0.845, C8 smote 0.844, C7 filter 0.838,
  C9 multifam 0.838, C2 probmeta 0.834, C3 early 0.832, C1 pairwise 0.830, C5 svm 0.828, C6 setnet 0.801
  (references: DSS 0.842, DSS-EW 0.852). PD-HC 0.971-0.981 for all.
- E-CV PD-DD per-fold AUROC / BA: C10 83.5 [corrected-t 95 % interval 78.4-88.6] / 74.5; others 80.3-83.1 / 71.4-74.2;
  nested selection (choice repeated in every outer fold by inner-CV AUROC) 82.7 / 73.6. Published NeuroEdge-X: 82.74 / 75.03.
  C10 vs band power + NMS: +0.032 (95 % CI -0.001 to +0.070), DeLong Holm p 0.14; vs Varghese replica Holm p 0.20.
  PD-HC: C10 97.9 / 91.7 (DSS 98.0 / 93.2).
- Lockbox (already opened, not an untouched test): C10 PD-DD 0.784; C3 early fusion 0.851 (not selected; E-CV 0.827).
- Verdict by the A6 claim rule: the published PD-vs-DD result is matched, not exceeded (no candidate with BA > 75.03;
  no lower confidence limit > 82.74). Paper keeps "matched, not exceeded"; the round is reported in Results III-I and
  Supplement S4 (Tables S7-S8). Nested selection picked C3 in 18/50 folds, C10 in 14: inner-CV rankings are unstable.
