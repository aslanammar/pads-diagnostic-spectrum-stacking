"""Protocol amendment A6 (post hoc): ten pre-listed candidates for PD vs DD, using only the inputs of the published
studies (watch signals + 30 NMS items). Each entry returns (fitfun, X) like pd_methods.get.
Motor input unless stated: DSS gyroscope features (more-/less-affected wrist) on 3 segment views."""
import os
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import pd_lib
from pd_lib import build_matrix, sk_fit, nms_cols, view_matrices, PROC, TASKS
from pd_methods import base_model, block_stack, avg_stack, spectrum_fit

PD = "Parkinson's"; OTHER = 'Other Movement Disorders'
CANDIDATES = ['a6_pairwise', 'a6_probmeta', 'a6_early', 'a6_cost', 'a6_svm', 'a6_setnet', 'a6_filter', 'a6_smote',
              'a6_multifam', 'a6_bagew']


def lg(z):
    z = np.clip(z, 1e-4, 1 - 1e-4); return np.log(z / (1 - z))


def merged_labels(ids, cond, min_n=8, keep=None):
    lab = cond.loc[ids].values.copy()
    if keep is not None:
        lab[~np.isin(lab, keep)] = OTHER; return lab
    vc = pd.Series(lab).value_counts()
    for c in vc.index:
        if vc[c] < min_n: lab[lab == c] = OTHER
    return lab


def train_ids(Xtr, Xte, all_ids, use_all=True):
    tr = list(Xtr.index); te = set(Xte.index); s = set(tr)
    if use_all: tr += [i for i in all_ids if i not in pd_lib.EXCLUDE and i not in te and i not in s]
    return tr


def spec(mats, cond, make, use_all=True, weight=None, augment=None, select=None, proba=False, keep=None):
    """General diagnostic-spectrum expert. make() -> classifier; weight(labels, neg) -> sample weights (LightGBM);
    augment(X, labels) -> (X, labels); select(mats, ids, y) -> column subset; proba -> return class-probability frame;
    keep: mutable list holding a fixed class set (labels outside it -> 'other')."""
    def f(Xtr, ytr, Xte):
        tr = train_ids(Xtr, Xte, mats[0].index, use_all)
        lab = merged_labels(tr, cond, keep=keep[0] if keep else None); neg = set(lab[:len(Xtr)][ytr == 0])
        cols = select(mats, list(Xtr.index), ytr) if select else list(mats[0].columns)
        Xa = np.vstack([m.loc[tr, cols].values for m in mats]); la = np.tile(lab, len(mats))
        if augment: Xa, la = augment(Xa, la)
        m = make()
        if weight: m.fit(Xa, la, sample_weight=weight(la, neg))
        else: m.fit(Xa, la)
        cls = list(m.classes_); te = list(Xte.index)
        P = np.mean([m.predict_proba(mm.loc[te, cols].values) for mm in mats], 0)
        if proba: return pd.DataFrame(P, columns=cls)
        ppd = P[:, cls.index(PD)]; pneg = P[:, [cls.index(c) for c in cls if c in neg]].sum(1)
        return ppd / (ppd + pneg + 1e-12)
    return f


# ---------------- C1: subtype decomposition ----------------
def pairwise(mats, cond):
    def f(Xtr, ytr, Xte):
        tr = list(Xtr.index); lab = merged_labels(tr, cond); te = list(Xte.index)
        negs = pd.Series(lab[ytr == 0]).value_counts(normalize=True); z = np.zeros(len(te))
        for k, pi in negs.items():
            sel = (ytr == 1) | (lab == k); ids = [i for i, s in zip(tr, sel) if s]; yy = (ytr[sel] == 1).astype(int)
            Xa = np.vstack([m.loc[ids].values for m in mats]); ya = np.tile(yy, len(mats))
            m = base_model('lgbm'); m.fit(Xa, ya)
            p = np.mean([m.predict_proba(mm.loc[te].values)[:, 1] for mm in mats], 0)
            z += pi * lg(p)
        return 1 / (1 + np.exp(-z))
    return f


# ---------------- C2: full-probability stacking ----------------
def probmeta(VG, Xn, cond, seed=0):
    keep = [None]
    mot = spec(VG, cond, lambda: base_model('lgbm'), proba=True, keep=keep)
    nms = spec([Xn], cond, lambda: base_model('lr', 0.1), proba=True, keep=keep)

    def clr(P, classes):
        P = P.reindex(columns=classes).fillna(1e-3).clip(1e-4, 1).values; P = P / P.sum(1, keepdims=True)
        L = np.log(P); return L - L.mean(1, keepdims=True)

    def f(Xtr, ytr, Xte):
        tr = train_ids(Xtr, Xte, VG[0].index); classes = sorted(set(merged_labels(tr, cond))); keep[0] = classes
        feats = lambda a, b: np.hstack([clr(mot(a, ya, b), classes), clr(nms(a, ya, b), classes)])
        Z = np.zeros((len(ytr), 2 * len(classes)))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, ytr):
            ya = ytr[a]; Z[b] = feats(Xtr.iloc[a], Xtr.iloc[b])
        ya = ytr; Zte = feats(Xtr, Xte); keep[0] = None
        meta = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=5000))
        oof = cross_val_predict(meta(), Z, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=seed + 1), method='predict_proba')[:, 1]
        return meta().fit(Z, ytr).predict_proba(Zte)[:, 1], oof
    return f


# ---------------- C4: cost-sensitive weights ----------------
def cost_weight(la, neg):
    vc = pd.Series(la).value_counts(); K = len(vc); n = len(la)
    w = np.array([n / (K * vc[c]) for c in la])
    mult = np.array([2.0 if c in neg else (1.0 if c == PD else 0.5) for c in la])
    return w * mult


# ---------------- C5: kernel learner ----------------
def svm_model():
    from sklearn.decomposition import PCA
    from sklearn.svm import SVC
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), PCA(64, random_state=0),
                         SVC(C=1.0, gamma='scale', probability=True, class_weight='balanced', random_state=0))


# ---------------- C6: recording-set attention network ----------------
def setnet(VG, cond, seeds=5, steps=300, d=64):
    import torch, torch.nn as nn
    torch.set_num_threads(4)
    feats = sorted({c.split('|')[3] for c in VG[0].columns}); recs = [(t, s) for t in TASKS for s in ('MA', 'LA')]
    order = [f'{t}|{s}|gyr|{f}' for (t, s) in recs for f in feats]; F = len(feats)
    T = [v.reindex(columns=order).values.reshape(len(v), len(recs), F) for v in VG]
    pos = {i: k for k, i in enumerate(VG[0].index)}
    tid = torch.tensor([TASKS.index(t) for t, s in recs]); sid = torch.tensor([0 if s == 'MA' else 1 for t, s in recs])

    class Net(nn.Module):
        def __init__(s, K):
            super().__init__()
            s.inp = nn.Linear(F, d); s.temb = nn.Embedding(len(TASKS), d); s.semb = nn.Embedding(2, d)
            s.enc = nn.Sequential(nn.GELU(), nn.Dropout(0.2), nn.Linear(d, d), nn.GELU())
            s.att = nn.Linear(d, 1); s.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, K))

        def forward(s, x):
            h = s.enc(s.inp(x) + s.temb(tid)[None] + s.semb(sid)[None])
            a = torch.softmax(s.att(h).squeeze(-1), 1)
            return s.out((a[..., None] * h).sum(1))

    def f(Xtr, ytr, Xte):
        tr = train_ids(Xtr, Xte, VG[0].index); lab = merged_labels(tr, cond); neg = set(lab[:len(Xtr)][ytr == 0])
        cls = sorted(set(lab)); yi = np.array([cls.index(c) for c in lab]); K = len(cls)
        itr = [pos[i] for i in tr]; ite = [pos[i] for i in Xte.index]
        A = np.concatenate([t[itr] for t in T]); mu = np.nanmean(A, 0); sd = np.nanstd(A, 0) + 1e-6
        prep = lambda x: torch.tensor(np.clip(np.nan_to_num((x - mu) / sd), -5, 5), dtype=torch.float32)
        Xv = [prep(t[itr]) for t in T]; Xt = [prep(t[ite]) for t in T]
        cw = torch.tensor(len(yi) / (K * np.bincount(yi, minlength=K)), dtype=torch.float32); yt = torch.tensor(yi)
        P = np.zeros((len(ite), K))
        for sd_ in range(seeds):
            torch.manual_seed(sd_); rng = np.random.default_rng(sd_); net = Net(K)
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2); lossf = nn.CrossEntropyLoss(weight=cw)
            net.train()
            for _ in range(steps):
                b = rng.choice(len(itr), min(128, len(itr)), replace=False); v = rng.integers(len(T), size=len(b))
                xb = torch.stack([Xv[vv][bb] for vv, bb in zip(v, b)])
                opt.zero_grad(); loss = lossf(net(xb), yt[b]); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad(): P += np.mean([torch.softmax(net(x), 1).numpy() for x in Xt], 0)
        P /= seeds; ppd = P[:, cls.index(PD)]; pneg = P[:, [cls.index(c) for c in cls if c in neg]].sum(1)
        return ppd / (ppd + pneg + 1e-12)
    return f


# ---------------- C7: in-fold univariate filter ----------------
def mw_filter(k=300):
    def sel(mats, ids, y):
        Xm = sum(m.loc[ids] for m in mats) / len(mats); Xf = Xm.fillna(Xm.median()).fillna(0)
        R = Xf.rank(axis=0).values; n1 = int((y == 1).sum()); n0 = len(y) - n1
        auc = (R[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)
        return list(Xm.columns[np.argsort(-np.abs(auc - 0.5))[:k]])
    return sel


# ---------------- C8: within-class interpolation ----------------
def smote_aug(target, seed=0):
    def aug(Xa, la):
        rng = np.random.default_rng(seed); Xs, ls = [Xa], [la]
        for c in np.unique(la):
            idx = np.where(la == c)[0]; n_new = target - len(idx)
            if n_new <= 0: continue
            i = rng.choice(idx, n_new); j = rng.choice(idx, n_new); lam = rng.random((n_new, 1))
            xi, xj = Xa[i], Xa[j]; xj = np.where(np.isnan(xj), xi, xj); xi = np.where(np.isnan(xi), xj, xi)
            Xs.append(xi + lam * (xj - xi)); ls.append(np.array([c] * n_new, dtype=object))
        return np.vstack(Xs), np.concatenate(ls)
    return aug


def get(name, S):
    cond = S['condition']
    V = view_matrices(S); gcols = [c for c in V[0].columns if '|gyr|' in c]; VG = [v[gcols] for v in V]
    Xfull = build_matrix(dict(side='MALA', contrast=False, asym=False, coh=False, nms=False), S)
    Xg = Xfull[gcols]
    nq = nms_cols(S) + ['nms_sum']; Xn = S[nms_cols(S)].astype(float); Xn['nms_sum'] = Xn.sum(1)
    X = pd.concat([Xg, Xn], axis=1)
    nmsx = (nq, sk_fit('lr', C=0.1))
    lgbm = lambda **kw: (lambda: base_model('lgbm', kw=kw))
    stack = lambda motor: block_stack([gcols, nq], [motor, nmsx[1]])
    if name == 'a6_pairwise': return stack(pairwise(VG, cond)), X
    if name == 'a6_probmeta': return probmeta(VG, Xn, cond), X
    if name == 'a6_early':
        VE = [pd.concat([v, Xn], axis=1) for v in VG]
        return spec(VE, cond, lgbm()), X
    if name == 'a6_cost': return stack(spec(VG, cond, lgbm(class_weight=None), weight=cost_weight)), X
    if name == 'a6_svm': return stack(spec(VG, cond, svm_model)), X
    if name == 'a6_setnet': return stack(setnet(VG, cond)), X
    if name == 'a6_filter': return stack(spec(VG, cond, lgbm(), select=mw_filter(300))), X
    if name == 'a6_smote': return stack(spec(VG, cond, lgbm(), augment=smote_aug(60 * len(VG)))), X
    if name == 'a6_multifam':
        Vf = pd.read_parquet(os.path.join(PROC, 'varghese_features.parquet')).loc[S.index].add_prefix('vg|')
        X = pd.concat([X, Vf], axis=1)
        return block_stack([gcols, list(Vf.columns), nq],
                           [spectrum_fit(VG, cond), spectrum_fit([Vf], cond, colsample_bytree=0.1), nmsx[1]]), X
    if name == 'a6_bagew':
        sps = [spectrum_fit(VG, cond, random_state=s) for s in range(5)]
        bag = lambda Xtr, ytr, Xte: np.mean([f(Xtr, ytr, Xte) for f in sps], 0)
        return avg_stack([gcols, nq], [bag, nmsx[1]]), X
    raise KeyError(name)
