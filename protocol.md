# Study protocol — Examination-aware smartwatch analysis for Parkinson's disease detection and differential diagnosis

Version 1.0 — written 2026-12-17, before the data were downloaded or inspected (only the public dataset description and
published papers were read). Amendments are appended at the end with date and reason; nothing above the amendment log
is edited after development starts.

## 1. Background and problem
Parkinson's disease (PD) is diagnosed clinically; distinguishing it from conditions that mimic it (essential tremor,
atypical parkinsonism, dystonic tremor, drug-induced or vascular parkinsonism, multiple sclerosis) is the clinically
decisive and error-prone step. The PADS dataset (Varghese et al., npj Parkinson's Disease 2024; PhysioNet, open access,
CC BY-NC-SA 4.0) contains 469 participants (PD, healthy controls HC, differential diagnoses DD) who wore an Apple Watch
on each wrist during an 11-step neurological examination designed by movement-disorder specialists (rest with eyes
closed, rest with serial sevens, lifting and holding the arms, holding a 1-kg weight, pointing, drinking, crossing the
arms, bringing the index fingers together, finger-to-nose, stomping/entrainment), plus a 30-item non-motor symptom
(NMS) questionnaire.

Published subject-level results (subject-disjoint cross-validation):
- Varghese et al. 2024 (nested 5-fold CV, mean of per-fold balanced accuracy, BA): PD vs HC 91.16 % (watch +
  questionnaire), 78.99 % (watch only); PD vs DD 72.42 % (watch + questionnaire), 69.18 % (watch only).
- NeuroEdge-X (Diagnostics 2026, 3 x 5-fold CV): PD vs HC BA 91.0 %, AUROC 97.0 %; PD vs DD BA 75.0 %, AUROC 82.7 %;
  motion only 81.8 % / 68.7 % BA.
- Window-level results (e.g., arXiv 2604.18372, AUROC 0.96 for PD vs DD with patient-level AUROC reported as 1.000)
  are not comparable to subject-level estimates and are discussed, not used as targets.

Gap: existing models treat the 11 examination steps as interchangeable recordings and learn per-recording features.
The examination, however, was designed around *contrasts* a neurologist uses: rest vs posture vs action tremor,
tremor enhancement by mental distraction, re-emergent tremor after a latency when the arms are held, frequency shift
under inertial loading (1 kg), intention tremor on target-directed movement, entrainment by rhythmic stomping
(functional tremor), and asymmetry between the two sides (PD typically starts unilaterally).

## 2. Hypotheses and method
H1: Within-person contrasts between examination conditions and between wrists carry information for the
differential diagnosis (PD vs DD) beyond per-recording features.
H2: A model combining examination-contrast features, per-recording motor features and the NMS questionnaire
improves subject-level discrimination over re-implemented published pipelines run on identical folds, for both
PD vs DD (primary) and PD vs HC.

Proposed method (to be refined on development data only; final configuration logged as FROZEN):
- Per recording (task x wrist): band-pass conditioned accelerometer and gyroscope signals; spectral features (tremor
  band power 3–7 / 4–6 / 6–12 Hz, peak frequency, spectral concentration, harmonic structure), amplitude and
  smoothness (jerk), regularity (autocorrelation, sample entropy), movement-onset dynamics.
- Examination contrasts: differences and log-ratios of the same feature between conditions (distraction − rest,
  posture − rest, weight − posture (frequency shift), late − early within the held posture (re-emergence), kinetic −
  posture, entrainment coherence with the stomping rhythm), and left/right asymmetry (more-affected vs less-affected
  side, ordered by tremor power, plus signed asymmetry with handedness).
- Optional learned representation: a small network over per-recording spectrograms/time series trained within the
  training folds, aggregated to the subject.
- Questionnaire: the 30 NMS items (and a sum score).
- Classifier: regularised gradient boosting and/or logistic models with subject-level stacking; all fitted inside
  training folds only.

## 3. Data and splits
- Data: PADS v1.0.0 (PhysioNet). Labels taken from the participant metadata (condition). Task PD-vs-DD uses PD and
  DD participants; task PD-vs-HC uses PD and HC participants. Three-class analysis is secondary.
- Inputs for the primary analysis: smartwatch movement + NMS questionnaire (the inputs of the published work).
  Age and sex are used only in a secondary analysis (and for confounding checks); diagnosis-dependent history fields
  (age at diagnosis, family history, effect of alcohol on tremor) are not used as predictors.
- Lockbox: a stratified random 25 % of participants (stratified by condition and sex; seed 2026) is set aside
  before any modelling and is not used until the configuration is FROZEN.
- Development set: the remaining 75 %. All design decisions (features, models, hyper-parameters, ensembling) use
  repeated stratified 5-fold CV inside the development set only.

## 4. Evaluation (after FROZEN)
- E-lockbox: every method is trained on the full development set (hyper-parameters tuned inside it) and evaluated
  once on the lockbox participants.
- E-CV (literature-comparable): repeated stratified 5-fold subject-level CV on all 469 participants, 10 repeats with
  fixed seeds (0–9); identical folds for all methods; all fitting and threshold selection inside training folds.
  Because development participants are part of E-CV, the lockbox result is the guard against selection optimism and
  both are reported.

## 5. Endpoints
- Primary: subject-level AUROC for PD vs DD (E-CV, mean over repeats of the AUROC of pooled out-of-fold
  predictions), with the lockbox AUROC as confirmation.
- Secondary: balanced accuracy (threshold chosen inside the training data by Youden's J on inner out-of-fold
  predictions), sensitivity, specificity, F1, AUPRC, Brier score; PD vs HC with the same metrics; mean ± SD of per-fold
  metrics for direct comparison with published numbers; movement-only and questionnaire-only variants; three-class
  macro-AUROC; DD subtype analysis (essential tremor, atypical parkinsonism, others).

## 6. Compared methods (identical folds, same evaluation code)
- Varghese et al. 2024 pipeline re-implemented: per-channel log-PSD + segment statistics → SVM / CatBoost / MLP chosen
  by inner CV; CatBoost on questionnaire; stacking with logistic regression.
- NeuroEdge-X-style simple experts: band-power logistic regression + questionnaire logistic regression, fused.
- Deep baselines: 1D-CNN and an interleaved bilateral self-attention encoder (arXiv 2604.18372) trained on windows,
  aggregated to subjects (mean probability).
- MiniRocket (or ROCKET) features + ridge/logistic classifier.
- Ablations of the proposed model: without examination contrasts, without asymmetry, movement only, questionnaire
  only, single wrist.
- Published numbers are quoted as secondary context because preprocessing, folds and label counts differ.

## 7. Development discipline
- Lockbox untouched until FROZEN (logged in experiment_log.md with date).
- Development results logged, including rejected variants.
- Random seeds fixed; the full pipeline is re-run from raw files for the final evaluation.

## 8. Statistics
- AUROC CIs: subject-level bootstrap (2,000 resamples, stratified by class) of repeat-averaged out-of-fold scores;
  paired DeLong test proposed vs each comparator on these scores; Holm correction across comparators.
- Repeated-CV paired comparison: corrected resampled t-test (Nadeau & Bengio) on per-fold AUROC/BA differences.
- Lockbox: DeLong paired test and bootstrap CI of the AUROC difference.

## 9. Reporting
TRIPOD+AI-oriented checklist. No result is reported that was not produced by the code in this folder; failed and
negative experiments stay in `experiment_log.md`.

## Amendment log
- A1 (2026-12-17, before any lockbox or E-CV evaluation). Development outcome and frozen method. H1 in its pre-specified
  form was not supported on development data: examination contrasts, asymmetry indices, coherence and a compact set of
  23 neurologist-style examination indices did not add information to per-recording features (experiment_log.md).
  The frozen method, Diagnostic-Spectrum Stacking (DSS), keeps the per-recording features and replaces the binary
  motor classifier by a model of the whole diagnostic spectrum: (i) motor expert = multinomial LightGBM (300 trees,
  learning rate 0.03, 7 leaves, min. 5 samples per leaf, row subsampling 0.8, column subsampling 0.3, L2 1.0, balanced
  classes) over all diagnostic classes (PD, HC, essential tremor, atypical parkinsonism, multiple sclerosis, other
  movement disorders; classes with < 8 training participants merged into "other"), trained on every participant outside
  the test set (also those not in the task, e.g. HC for PD vs DD), on gyroscope features of every recording (11 tasks,
  more- and less-affected wrist) computed on three overlapping half-length segments ("views") of each recording;
  task score = P(PD) / (P(PD) + P(task-negative classes)), averaged over views; (ii) questionnaire expert = L2 logistic
  regression (C 0.1, balanced) on the 30 NMS items and their sum; (iii) logistic-regression meta-learner on inner
  5-fold out-of-fold logits of both experts; decision threshold = Youden's J on the meta-learner's inner out-of-fold
  predictions. Ablations pre-specified for the final evaluation: motion only, NMS only, without all-class training,
  without views, binary motor model, accelerometer + gyroscope.
- A2 (2026-12-17). Computational scope of comparators: the Varghese et al. replica (SVM/CatBoost/MLP inner selection on
  4,092 features) and the deep window-level models are run on the lockbox and on the first 3 of the 10 E-CV repeats
  (15 folds, the NeuroEdge-X design); paired E-CV statistics use the repeats shared by both methods. MiniRocket was
  explored in development only (motor AUROC 0.706) and is not part of the final comparison.
- A3 (2026-12-17). Secondary analysis with age and sex added as a third expert (logistic regression), reported separately.
- A4 (2026-12-17, POST-HOC, after the lockbox and E-CV results of the frozen DSS were seen). On the lockbox the
  questionnaire was much weaker than in development and the learned meta-learner appeared to over-weight it. A short
  post-hoc round, with selection on dev-CV only, compared fusion and threshold rules: equal-weight averaging of the two
  experts' standardised logits (DSS-EW) improved dev-CV AUROC for PD vs DD from 0.842 to 0.852 (PD vs HC 0.979 vs
  0.978); an equal-error threshold, an additional band-power expert and examination indices did not help. DSS-EW is
  reported as a post-hoc secondary result, clearly separated from the frozen DSS; its lockbox result is not an
  untouched test. The Varghese et al. replica is run on the lockbox and on E-CV repeat 0 (5 folds, the original
  5-fold design) because of its cost (~12 min per outer fold on our CPU).
- A5 (2026-12-18). Computational limits, decided without regard to results: the watch-only Varghese replica was not run in
  E-CV (lockbox only; ~70 min per 5-fold run on the shared CPU), and the interleaved-attention window model was stopped
  after more than 2.5 h of CPU training for a single lockbox fit (no result); only the 1-D CNN represents window-level
  deep models (lockbox and E-CV repeats 0-2).
- A6 (2026-12-18, POST-HOC round requested after the final results were seen; written before any A6 code was run).
  Aim: try to exceed the published PD-vs-DD results (NeuroEdge-X 3 x 5-fold: AUROC 82.74, BA 75.03; Varghese et al.:
  BA 72.4). Exactly ten pre-listed candidates. They use only the inputs of the published studies (watch signals + 30 NMS
  items); no age, sex or history fields. Unless stated otherwise, the motor input is the DSS gyroscope features
  (more-/less-affected wrist, 3 segment views), the NMS expert is L2-LR C 0.1, fusion is the DSS LR meta-learner, and the
  threshold rule is Youden's J.
  C1 `a6_pairwise` - subtype decomposition: one binary LightGBM per task-negative class (PD vs ET, PD vs AP, PD vs MS,
     PD vs other; PD vs HC for the HC task). The motor logit is the prevalence-weighted mean of the expert logits.
  C2 `a6_probmeta` - full-probability stacking: the centred log-ratio class-probability vectors of the motor spectrum
     model and of a multinomial NMS spectrum model, fed to an LR meta-learner (C 0.1).
  C3 `a6_early` - early fusion: one multinomial LightGBM over all diagnostic classes on gyroscope view features + NMS
     items (no stacking).
  C4 `a6_cost` - cost-sensitive spectrum model: balanced class weights x2 for the task-negative classes and x0.5 for
     classes outside the task.
  C5 `a6_svm` - kernel learner: spectrum model with standardisation, PCA (64 components) and an RBF-SVM (Platt
     probabilities) instead of LightGBM.
  C6 `a6_setnet` - small deep model: a shared MLP encoder for each of the 22 recordings (task and side embeddings),
     attention pooling, and a softmax over all classes. Trained on all non-test participants with the views as
     augmentation; 5-seed ensemble.
  C7 `a6_filter` - in-fold univariate filter: the top 300 gyroscope features by |Mann-Whitney AUROC - 0.5| for the task
     on the training subjects, then the spectrum LightGBM.
  C8 `a6_smote` - augmentation: within-class convex interpolation of training samples (SMOTE-like) so that every
     class has at least 60 samples per view, then the spectrum LightGBM.
  C9 `a6_multifam` - second feature family: an additional motor spectrum expert (multinomial LightGBM) on the
     Varghese log-PSD + statistics features; 3 experts with the LR meta-learner.
  C10 `a6_bagew` - variance reduction: 5-seed bagged spectrum motor expert + NMS, fused by equal-weight logit
     averaging (DSS-EW fusion). Partly informed by a dev-CV row already seen (3-seed bag 0.854).
  Selection (decided now): the highest dev-CV PD-vs-DD AUROC (3 x 5-fold inside the development set; pooled AUROC,
  mean over repeats). A difference < 0.002 is a tie and goes to the cheaper candidate. Lockbox and E-CV play no role
  in selection.
  Evaluation: all ten are run on E-CV (10 x 5) and on the lockbox and reported in the supplement. The headline is the
  dev-selected candidate. Nested-selection estimate: in every E-CV outer fold the candidate with the best inner-CV
  AUROC on the outer-training subjects is chosen, and that candidate's outer predictions are scored. This prices in
  the selection among ten candidates. The lockbox was opened before (A1/A4) and is not an untouched test for A6.
  Claim rule (decided now): "numerically above the literature" = E-CV per-fold mean AUROC > 82.74 and BA > 75.03.
  "Significantly above" also requires the lower limit of the 95 % corrected-t interval of the per-fold AUROCs
  (Nadeau-Bengio) > 82.74, and Holm-adjusted paired DeLong p < 0.05 against the re-implemented band power + NMS LR and
  the Varghese replica on the same folds. Otherwise the paper keeps the statement "matched, not exceeded".
