"""Re-implemented published pipelines (feature parts).
- Varghese et al. 2024: per channel (11 tasks x 2 wrists x 6 axes = 132 channels) 19 log-Welch PSD values (1..19 Hz)
  + 12 segment statistics on the 976-sample recording; SVM / CatBoost / MLP selected by inner CV; CatBoost on the 30
  NMS items; stacking with logistic regression.
- NeuroEdge-X-style simple experts: log band power per recording (acc and gyro magnitude-summed PSD, 4 bands) and the
  NMS items, concatenated into one logistic regression (their M1+M2 LR).
"""
import os, sys
import numpy as np, pandas as pd
from scipy import signal, stats
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pd_lib import PROC, TASKS, nms_cols, StratifiedKFold

WR = ['L', 'R']; CH = ['ax', 'ay', 'az', 'gx', 'gy', 'gz']


def varghese_subject(Xi, Li):
    d = {}
    for t, task in enumerate(TASKS):
        for w in range(2):
            x = Xi[t, w, :, 48:1024].astype(np.float64)
            f, P = signal.welch(x, fs=100, nperseg=100, axis=1)
            for c in range(6):
                s = x[c]; pre = f'{task}|{WR[w]}|{CH[c]}'
                for hz in range(1, 20): d[f'{pre}|psd{hz}'] = np.log(P[c, hz] + 1e-12)
                q = np.percentile(s, [25, 50, 75])
                st = dict(mean=s.mean(), std=s.std(), min=s.min(), max=s.max(), q25=q[0], med=q[1], q75=q[2], skew=stats.skew(s),
                          kurt=stats.kurtosis(s), energy=np.log((s ** 2).sum() + 1e-12), zcr=((s[:-1] - s.mean()) * (s[1:] - s.mean()) < 0).mean(),
                          absmean=np.abs(s).mean())
                for k, v in st.items(): d[f'{pre}|{k}'] = v
    return d


def bandpower_subject(Xi, Li):
    d = {}
    for t, task in enumerate(TASKS):
        for w in range(2):
            n = Li[t, w]; x = Xi[t, w, :, 50:n].astype(np.float64)
            f, P = signal.welch(x - x.mean(1, keepdims=True), fs=100, nperseg=256, axis=1)
            for sn, sl in (('acc', slice(0, 3)), ('gyr', slice(3, 6))):
                Ps = P[sl].sum(0)
                for lo, hi in ((0.5, 3), (3, 7), (7, 12), (12, 20)):
                    m = (f >= lo) & (f < hi); d[f'{task}|{WR[w]}|{sn}|bp{lo}-{hi}'] = np.log10(Ps[m].sum() + 1e-10)
    return d


def main():
    X = np.load(os.path.join(PROC, 'signals.npy'), mmap_mode='r'); L = np.load(os.path.join(PROC, 'lengths.npy'))
    S = pd.read_csv(os.path.join(PROC, 'subjects.csv'), dtype={'id': str})
    V = Parallel(n_jobs=6)(delayed(varghese_subject)(np.array(X[i]), L[i]) for i in range(len(S)))
    pd.DataFrame(V, index=S.id).to_parquet(os.path.join(PROC, 'varghese_features.parquet'))
    B = Parallel(n_jobs=6)(delayed(bandpower_subject)(np.array(X[i]), L[i]) for i in range(len(S)))
    pd.DataFrame(B, index=S.id).to_parquet(os.path.join(PROC, 'bandpower_features.parquet'))
    print('ok')


# ---------- model functions (fitfun(Xtr, ytr, Xte) -> p) ----------
def svm_fit(C=1.0):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.svm import SVC
    def f(Xtr, ytr, Xte):
        m = make_pipeline(SimpleImputer(), StandardScaler(), SVC(C=C, kernel='rbf', probability=True, class_weight='balanced', random_state=0))
        m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1]
    return f


def catboost_fit(depth=6, iters=500, lr=0.05):
    from catboost import CatBoostClassifier
    def f(Xtr, ytr, Xte):
        m = CatBoostClassifier(iterations=iters, depth=depth, learning_rate=lr, verbose=0, random_seed=0, thread_count=6, auto_class_weights='Balanced')
        m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1]
    return f


def mlp_fit(h=(128,), alpha=1e-2):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.neural_network import MLPClassifier
    def f(Xtr, ytr, Xte):
        m = make_pipeline(SimpleImputer(), StandardScaler(), MLPClassifier(h, alpha=alpha, max_iter=500, early_stopping=True, random_state=0))
        m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1]
    return f


def inner_select(cands, Xtr, ytr, seed=0):
    """Pick the candidate fitfun with the best inner 5-fold AUROC (Varghese: model selection in inner folds)."""
    from sklearn.metrics import roc_auc_score
    best, bs = None, -1
    for f in cands:
        oof = np.zeros(len(ytr))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, ytr):
            oof[b] = f(Xtr.iloc[a], ytr[a], Xtr.iloc[b])
        s = roc_auc_score(ytr, oof)
        if s > bs: best, bs, best_oof = f, s, oof
    return best, best_oof


def stack_fit(blocks, cand_lists, seed=0):
    """blocks: list of column lists; cand_lists: list of candidate fitfun lists per block. Base models per block chosen
    and fitted inside the training data; LR meta-learner on inner OOF base predictions."""
    from sklearn.linear_model import LogisticRegression
    def f(Xtr, ytr, Xte):
        Z_tr, Z_te = [], []
        for cols, cands in zip(blocks, cand_lists):
            if len(cands) == 1:
                fb = cands[0]; oof = np.zeros(len(ytr))
                for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, ytr):
                    oof[b] = fb(Xtr[cols].iloc[a], ytr[a], Xtr[cols].iloc[b])
            else:
                fb, oof = inner_select(cands, Xtr[cols], ytr, seed)
            Z_tr.append(oof); Z_te.append(fb(Xtr[cols], ytr, Xte[cols]))
        from sklearn.model_selection import cross_val_predict
        Ztr = np.column_stack(Z_tr)
        m = LogisticRegression(class_weight='balanced').fit(Ztr, ytr)
        oof_meta = cross_val_predict(LogisticRegression(class_weight='balanced'), Ztr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=seed + 1), method='predict_proba')[:, 1]
        return m.predict_proba(np.column_stack(Z_te))[:, 1], oof_meta
    return f


if __name__ == '__main__':
    main()
