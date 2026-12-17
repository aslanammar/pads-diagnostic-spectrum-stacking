"""Deep window-level comparators aggregated to subjects (mean window probability):
- CNN1D on bilateral 12-channel windows;
- interleaved bilateral self-attention encoder (Zannat, arXiv 2604.18372: per-wrist linear projection d=64 +
  sinusoidal PE + learned wrist embedding, concatenated along time, 3 transformer blocks, 8 heads, FF 256, dropout 0.2,
  GAP, AdamW lr 5e-4 wd 0.01, batch 32).
Preprocessing as in that paper: drop first 0.5 s, resample 100 -> 64 Hz, 0.1-20 Hz Butterworth (5th order, zero-phase),
4-s windows (256 samples), 50 % overlap. Early stopping on a subject-level inner validation split (15 % of training
subjects), max 15 epochs, patience 3."""
import os, sys, math, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pd_lib import PROC, OUT
torch.set_num_threads(int(os.environ.get('NT', '6')))
WIN, HOP = 256, 128


def make_windows():
    p = os.path.join(PROC, 'windows64.npz')
    if os.path.exists(p):
        z = np.load(p); return z['W'], z['sid']
    X = np.load(os.path.join(PROC, 'signals.npy'), mmap_mode='r'); L = np.load(os.path.join(PROC, 'lengths.npy'))
    S = pd.read_csv(os.path.join(PROC, 'subjects.csv'), dtype={'id': str})
    sos = signal.butter(5, [0.1, 20], 'bandpass', fs=64, output='sos'); W, sid = [], []
    for i in range(len(S)):
        for t in range(X.shape[1]):
            n = min(L[i, t]);
            if n < 400: continue
            x = np.array(X[i, t, :, :, 50:n], np.float64).reshape(12, -1)
            x = signal.resample_poly(x, 16, 25, axis=1); x = signal.sosfiltfilt(sos, x, axis=1)
            for s in range(0, x.shape[1] - WIN + 1, HOP): W.append(x[:, s:s + WIN].astype(np.float32)); sid.append(i)
    W = np.stack(W); sid = np.array(sid); np.savez(p, W=W, sid=sid); return W, sid


class CNN(nn.Module):
    def __init__(s):
        super().__init__(); ch = [12, 32, 64, 128, 128]; L = []
        for a, b in zip(ch[:-1], ch[1:]): L += [nn.Conv1d(a, b, 7, padding=3), nn.BatchNorm1d(b), nn.ReLU(), nn.MaxPool1d(2)]
        s.f = nn.Sequential(*L); s.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 1))
    def forward(s, x): return s.h(s.f(x).mean(-1)).squeeze(-1)


class Interleaved(nn.Module):
    def __init__(s, d=64, N=3, h=8, ff=256, drop=0.2):
        super().__init__(); s.pl = nn.Linear(6, d); s.pr = nn.Linear(6, d); s.m = nn.Parameter(torch.zeros(2, d))
        pe = torch.zeros(WIN, d); pos = torch.arange(WIN).unsqueeze(1); div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div); s.register_buffer('pe', pe)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, h, ff, drop, batch_first=True), N); s.h = nn.Linear(d, 1)
    def forward(s, x):
        l = s.pl(x[:, :6].transpose(1, 2)) + s.pe + s.m[0]; r = s.pr(x[:, 6:].transpose(1, 2)) + s.pe + s.m[1]
        return s.h(s.enc(torch.cat([l, r], 1)).mean(1)).squeeze(-1)


def train_eval(arch, W, sid, wy, tr_subj, te_subj, seed=0, max_ep=15, pat=3):
    """Returns subject-level mean probabilities for te_subj (dict) and for an inner validation set."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    tr_subj = np.array(tr_subj); va = rng.choice(tr_subj, max(1, int(0.15 * len(tr_subj))), replace=False); fit = np.setdiff1d(tr_subj, va)
    mfit = np.isin(sid, fit); mva = np.isin(sid, va); mte = np.isin(sid, te_subj)
    mu = W[mfit].mean((0, 2), keepdims=True); sd = W[mfit].std((0, 2), keepdims=True) + 1e-6
    norm = lambda a: torch.from_numpy((a - mu) / sd)
    net = CNN() if arch == 'cnn' else Interleaved()
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4 if arch != 'cnn' else 1e-3, weight_decay=0.01)
    yf = wy[mfit]; pw = torch.tensor((yf == 0).sum() / max((yf == 1).sum(), 1), dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw); Xf = W[mfit]; idx = np.arange(len(Xf))
    def predict(mask):
        net.eval(); out = []
        with torch.no_grad():
            Xm = W[mask]
            for b in range(0, len(Xm), 512): out.append(torch.sigmoid(net(norm(Xm[b:b + 512]))).numpy())
        p = np.concatenate(out); return pd.Series(p).groupby(sid[mask]).mean()
    best, bad, best_state = -1, 0, None
    from sklearn.metrics import roc_auc_score
    yv = pd.Series(wy[mva]).groupby(sid[mva]).first()
    for ep in range(max_ep):
        net.train(); rng.shuffle(idx)
        for b in range(0, len(idx), 32):
            j = idx[b:b + 32]; opt.zero_grad(); l = lossf(net(norm(Xf[j])), torch.from_numpy(yf[j]).float()); l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        pv = predict(mva); a = roc_auc_score(yv.loc[pv.index], pv.values)
        if a > best: best, bad, best_state = a, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= pat: break
    net.load_state_dict(best_state)
    return predict(mte), predict(mva), yv


def run(arch, task, folds_key, reps, tag):
    from pd_lib import load_subjects, load_splits, task_subjects, youden
    S = load_subjects(); sp = load_splits(); W, sid_idx = make_windows()
    ids_all = S.index.values; sid = ids_all[sid_idx]
    ids, y = task_subjects(S, task); ymap = pd.Series(y, index=ids)
    keep = np.isin(sid, ids); Wk, sk = W[keep], sid[keep]; wy = ymap.loc[sk].values.astype(np.float32)
    rows = []
    if folds_key == 'lockbox':
        folds = [[sp['lockbox']]]
    else:
        folds = sp[folds_key][:reps]
    for r, rep in enumerate(folds):
        for k, te_all in enumerate(rep):
            te = [i for i in te_all if i in ymap.index]; tr = [i for i in ids if i not in set(te_all)]
            if folds_key == 'lockbox': tr = [i for i in ids if i in set(sp['dev'])]
            t0 = time.time(); pt, pv, yv = train_eval(arch, Wk, sk, wy, tr, te, seed=r * 10 + k)
            thr = youden(yv.loc[pv.index].values, pv.values)
            rows += [dict(id=i, rep=r, fold=k, y=int(ymap[i]), p=float(pt[i]), thr=float(thr)) for i in te]
            print(arch, task, r, k, f'{time.time() - t0:.0f}s', flush=True)
    P = pd.DataFrame(rows); os.makedirs(os.path.join(OUT, 'preds'), exist_ok=True)
    P.to_csv(os.path.join(OUT, 'preds', f'{tag}_{arch}_{task}.csv'), index=False); return P


if __name__ == '__main__':
    arch, task, fk, reps, tag = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    run(arch, task, fk, reps, tag)
