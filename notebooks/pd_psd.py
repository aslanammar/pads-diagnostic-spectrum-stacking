"""Full-resolution log-PSD per recording (task x more/less-affected side x sensor, 0.39-19.9 Hz, 51 bins) ->
data/proc/psd.npy [N, 11, 2, 2, 51] and a spectral set network expert trained on all diagnostic classes."""
import os, sys
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy import signal
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pd_lib import PROC, TASKS, rec_table
import pd_lib


def build():
    p = os.path.join(PROC, 'psd.npy')
    if os.path.exists(p): return np.load(p)
    X = np.load(os.path.join(PROC, 'signals.npy'), mmap_mode='r'); L = np.load(os.path.join(PROC, 'lengths.npy'))
    S = pd.read_csv(os.path.join(PROC, 'subjects.csv'), dtype={'id': str}); R, _ = rec_table(); R = R.loc[S.id]
    tl = np.nanmean(np.stack([R[f'{t}|LeftWrist|gyr|lp_tr'] for t in TASKS], 1), 1)
    tr = np.nanmean(np.stack([R[f'{t}|RightWrist|gyr|lp_tr'] for t in TASKS], 1), 1)
    out = np.zeros((len(S), len(TASKS), 2, 2, 51), np.float32)
    for i in range(len(S)):
        for t in range(len(TASKS)):
            for w in range(2):
                n = L[i, t, w]; x = np.array(X[i, t, w, :, 50:n], np.float64); x = x - x.mean(1, keepdims=True)
                f, P = signal.welch(x, fs=100, nperseg=256, noverlap=192, axis=1)
                side = 0 if (w == 0) == (tl[i] >= tr[i]) else 1
                out[i, t, side, 0] = np.log10(P[0:3, 1:52].sum(0) + 1e-10); out[i, t, side, 1] = np.log10(P[3:6, 1:52].sum(0) + 1e-10)
    np.save(p, out); return out


def psd_frame(S):
    A = build(); ids = pd.read_csv(os.path.join(PROC, 'subjects.csv'), dtype={'id': str}).id.values
    D = pd.DataFrame(A.reshape(len(A), -1), index=ids)
    D.columns = [f'psd|{t}|{s}|{sn}|{b}' for t in TASKS for s in ('MA', 'LA') for sn in ('acc', 'gyr') for b in range(51)]
    return D.loc[S.index]


class SpecNet(nn.Module):
    """Shared 1-D conv over frequency for every recording (+ task/side/sensor embedding), attention pooling over the
    44 recordings, linear head over diagnostic classes."""
    def __init__(s, ncls, h=32):
        super().__init__()
        s.conv = nn.Sequential(nn.Conv1d(1, 16, 5, padding=2), nn.GELU(), nn.MaxPool1d(2), nn.Conv1d(16, h, 5, padding=2), nn.GELU(),
                               nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(4 * h, h))
        s.emb = nn.Embedding(44, h); s.att = nn.Linear(h, 1); s.drop = nn.Dropout(0.3); s.head = nn.Linear(h, ncls)
    def forward(s, x):  # x [B, 44, 51]
        B = x.shape[0]; z = s.conv(x.reshape(B * 44, 1, 51)).reshape(B, 44, -1) + s.emb.weight
        z = torch.tanh(z); a = torch.softmax(s.att(z), 1); return s.head(s.drop((a * z).sum(1)))


def specnet_fit(cond, epochs=150, seeds=3, use_all=True, min_n=8):
    A = build(); ids = pd.read_csv(os.path.join(PROC, 'subjects.csv'), dtype={'id': str}).id.values
    pos = pd.Series(np.arange(len(ids)), index=ids); A = A.reshape(len(A), 44, 51)
    torch.set_num_threads(4)
    def f(Xtr, ytr, Xte):
        tr = list(Xtr.index); te = list(Xte.index)
        if use_all: tr += [i for i in ids if i not in pd_lib.EXCLUDE and i not in set(te) and i not in set(Xtr.index)]
        lab = cond.loc[tr].values.copy(); vc = pd.Series(lab).value_counts()
        for c in vc.index:
            if vc[c] < min_n: lab[lab == c] = 'Other Movement Disorders'
        cls = sorted(set(lab)); yi = np.array([cls.index(c) for c in lab]); neg = set(lab[:len(Xtr)][ytr == 0])
        a = A[pos.loc[tr].values]; mu = a.mean((0, 1), keepdims=True); sd = a.std((0, 1), keepdims=True) + 1e-6
        xt = torch.tensor((a - mu) / sd, dtype=torch.float32); xe = torch.tensor((A[pos.loc[te].values] - mu) / sd, dtype=torch.float32)
        w = torch.tensor(len(yi) / (len(cls) * np.bincount(yi, minlength=len(cls))), dtype=torch.float32)
        P = 0
        for sd_ in range(seeds):
            torch.manual_seed(sd_); net = SpecNet(len(cls)); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.05)
            lossf = nn.CrossEntropyLoss(weight=w); yt = torch.tensor(yi)
            for ep in range(epochs):
                net.train(); perm = torch.randperm(len(yt))
                for b in range(0, len(yt), 64):
                    j = perm[b:b + 64]; xb = xt[j] + 0.1 * torch.randn_like(xt[j])
                    opt.zero_grad(); l = lossf(net(xb), yt[j]); l.backward(); opt.step()
            net.eval()
            with torch.no_grad(): P = P + torch.softmax(net(xe), 1).numpy() / seeds
        ppd = P[:, cls.index("Parkinson's")]; pneg = P[:, [cls.index(c) for c in cls if c in neg]].sum(1)
        return ppd / (ppd + pneg + 1e-12)
    return f


if __name__ == '__main__':
    print(build().shape)
