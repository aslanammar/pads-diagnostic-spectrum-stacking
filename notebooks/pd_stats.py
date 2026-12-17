"""Statistics: fast DeLong (paired AUROC test), stratified subject bootstrap, Nadeau-Bengio corrected resampled t-test,
Holm correction."""
import numpy as np
from scipy import stats


def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    out = np.empty(N); out[J] = T; return out


def delong(y, p1, p2):
    """Paired DeLong test. Returns auc1, auc2, diff, se, p."""
    y = np.asarray(y).astype(bool); P = np.vstack([p1, p2]); m = y.sum(); n = (~y).sum()
    pos, neg = P[:, y], P[:, ~y]; k = 2
    tx = np.array([_midrank(r) for r in pos]); ty = np.array([_midrank(r) for r in neg]); tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    auc = tz[:, :m].sum(1) / m / n - (m + 1) / 2 / n
    v01 = (tz[:, :m] - tx) / n; v10 = 1 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    d = auc[0] - auc[1]; se = np.sqrt(max(S[0, 0] + S[1, 1] - 2 * S[0, 1], 1e-12))
    return auc[0], auc[1], d, se, 2 * stats.norm.sf(abs(d) / se)


def auc_ci(y, p, B=2000, seed=0, p2=None):
    """Stratified bootstrap CI of AUROC (or of AUROC(p) - AUROC(p2))."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed); y = np.asarray(y); ip = np.where(y == 1)[0]; ineg = np.where(y == 0)[0]; v = []
    for _ in range(B):
        i = np.concatenate([rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))])
        a = roc_auc_score(y[i], p[i]); v.append(a - roc_auc_score(y[i], p2[i]) if p2 is not None else a)
    return np.percentile(v, [2.5, 97.5])


def corrected_ttest(diffs, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test over k*r fold differences."""
    d = np.asarray(diffs, float); d = d[~np.isnan(d)]; J = len(d); mu = d.mean(); var = d.var(ddof=1)
    t = mu / np.sqrt((1 / J + n_test / n_train) * var + 1e-15); return mu, 2 * stats.t.sf(abs(t), J - 1)


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj
