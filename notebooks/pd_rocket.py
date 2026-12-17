"""MiniRocket expert: per task, 12-channel (more-affected wrist acc+gyro, less-affected wrist acc+gyro) series at 50 Hz;
MiniRocket fitted on the training subjects only; per-task logistic regression; mean of per-task logits."""
import os, sys
import numpy as np, pandas as pd
from scipy import signal
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pd_lib import PROC, TASKS, rec_table

_A = {}


def arrays():
    if _A: return _A
    p = os.path.join(PROC, 'rocket50.npz')
    S = pd.read_csv(os.path.join(PROC, 'subjects.csv'), dtype={'id': str})
    if not os.path.exists(p):
        X = np.load(os.path.join(PROC, 'signals.npy'), mmap_mode='r'); L = np.load(os.path.join(PROC, 'lengths.npy'))
        R, _ = rec_table(); R = R.loc[S.id]
        tl = np.nanmean(np.stack([R[f'{t}|LeftWrist|gyr|lp_tr'] for t in TASKS], 1), 1)
        tr = np.nanmean(np.stack([R[f'{t}|RightWrist|gyr|lp_tr'] for t in TASKS], 1), 1)
        out = {}
        for ti, t in enumerate(TASKS):
            n = int(L[:, ti].min()); A = np.array(X[:, ti, :, :, 50:n], np.float64)  # N,2,6,T
            A = np.where((tl >= tr)[:, None, None, None], A, A[:, ::-1])
            A = A - A.mean(-1, keepdims=True); A = signal.resample_poly(A, 1, 2, axis=-1)
            out[t] = np.nan_to_num(A.reshape(len(S), 12, -1)).astype(np.float32)
        np.savez(p, **out)
    z = np.load(p); _A.update({t: z[t] for t in TASKS}); _A['ids'] = S.id.values
    return _A


def rocket_fit(C=0.01, tasks=None, n_kernels=84 * 30):
    from aeon.transformations.collection.convolution_based import MiniRocket
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    A = arrays(); pos = pd.Series(np.arange(len(A['ids'])), index=A['ids'])
    tasks = tasks or TASKS
    def f(Xtr, ytr, Xte):
        itr = pos.loc[Xtr.index].values; ite = pos.loc[Xte.index].values; z = []
        for t in tasks:
            mr = MiniRocket(n_kernels=n_kernels, random_state=0, n_jobs=6); Ftr = mr.fit_transform(A[t][itr]); Fte = mr.transform(A[t][ite])
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight='balanced')).fit(Ftr, ytr)
            z.append(m.decision_function(Fte))
        return 1 / (1 + np.exp(-np.mean(z, 0)))
    return f


if __name__ == '__main__':
    arrays(); print({t: _A[t].shape for t in TASKS})
