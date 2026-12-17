"""Per-recording motor features (task x wrist x sensor) and subject-level examination-contrast / asymmetry features.
Output: data/proc/rec_features.parquet (one row per subject, columns '<task>|<wrist>|<sensor>|<feature>') and
data/proc/coh_features.parquet (left-right coherence per task)."""
import os, sys
import numpy as np, pandas as pd
from scipy import signal
from joblib import Parallel, delayed

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); PROC = os.path.join(ROOT, 'data', 'proc')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pd_prep import TASKS, WRISTS

FS = 100; TRIM = 50
BANDS = {'b1': (0.5, 3), 'b2': (3, 5), 'b3': (5, 7), 'b4': (7, 12), 'b5': (12, 20)}
SOS_BB = signal.butter(4, [0.5, 20], 'bandpass', fs=FS, output='sos')
SOS_TR = signal.butter(4, [3, 12], 'bandpass', fs=FS, output='sos')


def bandpow(f, P, lo, hi):
    m = (f >= lo) & (f < hi); return P[m].sum() * (f[1] - f[0])


def sensor_feats(x, jerk=True):
    """x: [3, n] one sensor (3 axes)."""
    out = {}
    x = x - x.mean(1, keepdims=True)
    f, Pa = signal.welch(x, fs=FS, nperseg=256, noverlap=192, axis=1); P = Pa.sum(0)
    tot = bandpow(f, P, 0.5, 20) + 1e-12
    for k, (lo, hi) in BANDS.items(): out[f'lp_{k}'] = np.log10(bandpow(f, P, lo, hi) + 1e-10)
    out['lp_tr'] = np.log10(bandpow(f, P, 3, 12) + 1e-10)
    out['rel_tr'] = bandpow(f, P, 3, 12) / tot
    m = (f >= 3) & (f < 12); fpk = f[m][np.argmax(P[m])]; out['fpk'] = fpk
    pk = bandpow(f, P, fpk - 0.6, fpk + 0.6); out['conc'] = pk / (bandpow(f, P, 3, 12) + 1e-12)
    out['harm'] = np.log10((bandpow(f, P, 2 * fpk - 0.6, 2 * fpk + 0.6) + 1e-12) / (pk + 1e-12))
    m2 = (f >= 1) & (f < 20); q = P[m2] / (P[m2].sum() + 1e-12); out['sent'] = -(q * np.log(q + 1e-12)).sum() / np.log(m2.sum())
    xb = signal.sosfiltfilt(SOS_BB, x, axis=1)
    out['lrms'] = np.log10(np.sqrt((xb ** 2).sum(0).mean()) + 1e-8)
    if jerk: out['ljerk'] = np.log10(np.sqrt((np.diff(xb, axis=1) ** 2).sum(0).mean()) * FS + 1e-8)
    xt = signal.sosfiltfilt(SOS_TR, x, axis=1)
    C = np.cov(xt); ev = np.linalg.eigvalsh(C); out['pc1'] = ev[-1] / (ev.sum() + 1e-12)
    env = np.convolve((xt ** 2).sum(0), np.ones(50) / 50, mode='same'); n = len(env); t3 = n // 3
    out['late_early'] = np.log10((env[-t3:].mean() + 1e-12) / (env[:t3].mean() + 1e-12))
    thr = 0.5 * np.percentile(env, 90); out['onset'] = np.argmax(env > thr) / FS
    out['env_cv'] = env.std() / (env.mean() + 1e-12)
    # regularity: max autocorrelation of the tremor-band signal (dominant axis) at lags 1/12..1/3 s
    ax = np.argmax(xt.var(1)); s = xt[ax] - xt[ax].mean(); ac = np.correlate(s, s, 'full')[len(s) - 1:]; ac = ac / (ac[0] + 1e-12)
    out['acmax'] = ac[int(FS / 12):int(FS / 3) + 1].max()
    if V2:
        # movement-quality features (bradykinesia / execution): magnitude profile of the 0.5-20 Hz signal
        mag = np.sqrt((xb ** 2).sum(0)); p95 = np.percentile(mag, 95)
        out['lp95'] = np.log10(p95 + 1e-8); out['activef'] = (mag > 0.25 * p95).mean()
        envb = np.convolve(mag, np.ones(50) / 50, mode='same'); t3 = len(envb) // 3
        out['bb_late_early'] = np.log10((envb[-t3:].mean() + 1e-12) / (envb[:t3].mean() + 1e-12))
        xl = signal.sosfiltfilt(SOS_LO, x, axis=1); ml = np.sqrt((xl ** 2).sum(0)); ml = ml - ml.mean()
        acl = np.correlate(ml, ml, 'full')[len(ml) - 1:]; acl = acl / (acl[0] + 1e-12); seg = acl[33:201]
        out['rhy_ac'] = seg.max(); out['rhy_f'] = FS / (33 + np.argmax(seg))
        out['sparc'] = sparc(envb)
    return out


V2 = 'v2' in sys.argv
SOS_LO = signal.butter(4, [0.3, 3], 'bandpass', fs=FS, output='sos')


def sparc(v, fc=10.0, amp_th=0.05, padlevel=4):
    """Spectral arc length (Balasubramanian et al. 2012) of a speed-like profile."""
    nfft = int(2 ** (np.ceil(np.log2(len(v))) + padlevel)); f = np.arange(0, FS, FS / nfft)
    Mf = np.abs(np.fft.fft(v, nfft)); Mf = Mf / (Mf.max() + 1e-12)
    sel = f <= fc; f, Mf = f[sel], Mf[sel]
    idx = np.nonzero(Mf >= amp_th)[0]
    if len(idx) == 0: return 0.0
    f, Mf = f[:idx[-1] + 1], Mf[:idx[-1] + 1]
    return -np.sum(np.sqrt((np.diff(f) / (f[-1] - f[0] + 1e-12)) ** 2 + np.diff(Mf) ** 2))


def subject_feats(Xi, Li):
    rec, coh = {}, {}
    for t, task in enumerate(TASKS):
        seg = []
        for w, wr in enumerate(WRISTS):
            n = Li[t, w]
            if n < 400: seg.append(None); continue
            x = Xi[t, w, :, TRIM:n].astype(np.float64); seg.append(x)
            for s, sn in ((slice(0, 3), 'acc'), (slice(3, 6), 'gyr')):
                for k, v in sensor_feats(x[s], jerk=(sn == 'acc')).items(): rec[f'{task}|{wr}|{sn}|{k}'] = v
        if seg[0] is not None and seg[1] is not None:
            n = min(seg[0].shape[1], seg[1].shape[1])
            for s, sn in ((slice(0, 3), 'acc'), (slice(3, 6), 'gyr')):
                c = []
                for a in range(3):
                    f, Cxy = signal.coherence(seg[0][s][a, :n], seg[1][s][a, :n], fs=FS, nperseg=256)
                    c.append(Cxy[(f >= 3) & (f < 12)].mean())
                coh[f'{task}|{sn}|coh'] = max(c)
                if V2:  # bimanual coupling of the movement magnitude profiles
                    ma = [np.sqrt((signal.sosfiltfilt(SOS_BB, seg[w][s], axis=1) ** 2).sum(0))[:n] for w in range(2)]
                    coh[f'{task}|{sn}|bbcorr'] = np.corrcoef(ma[0], ma[1])[0, 1]
    return rec, coh


VIEWS = [(0.0, 0.5), (0.25, 0.75), (0.5, 1.0)]


def subject_views(Xi, Li):
    """Per-recording features on 3 overlapping half-length segments ('views') of every recording."""
    out = []
    for a, b in VIEWS:
        Lv = Li.copy(); Xv = np.full_like(Xi, np.nan)
        for t in range(Xi.shape[0]):
            for w in range(2):
                n = Li[t, w] - TRIM
                s0 = TRIM + int(a * n); s1 = TRIM + int(b * n)
                Xv[t, w, :, TRIM:TRIM + s1 - s0] = Xi[t, w, :, s0:s1]; Lv[t, w] = TRIM + s1 - s0
        out.append(subject_feats(Xv, Lv)[0])
    return out


def main_views():
    X = np.load(os.path.join(PROC, 'signals.npy'), mmap_mode='r'); L = np.load(os.path.join(PROC, 'lengths.npy'))
    S = pd.read_csv(os.path.join(PROC, 'subjects.csv'), dtype={'id': str})
    res = Parallel(n_jobs=4, verbose=5)(delayed(subject_views)(np.array(X[i]), L[i]) for i in range(len(S)))
    for v in range(len(VIEWS)):
        pd.DataFrame([r[v] for r in res], index=S.id).to_parquet(os.path.join(PROC, f'rec_features_view{v}.parquet'))


def main():
    X = np.load(os.path.join(PROC, 'signals.npy'), mmap_mode='r'); L = np.load(os.path.join(PROC, 'lengths.npy'))
    S = pd.read_csv(os.path.join(PROC, 'subjects.csv'), dtype={'id': str})
    res = Parallel(n_jobs=6, verbose=5)(delayed(subject_feats)(np.array(X[i]), L[i]) for i in range(len(S)))
    R = pd.DataFrame([r for r, _ in res], index=S.id); C = pd.DataFrame([c for _, c in res], index=S.id)
    sfx = '_v2' if V2 else ''
    R.to_parquet(os.path.join(PROC, f'rec_features{sfx}.parquet')); C.to_parquet(os.path.join(PROC, f'coh_features{sfx}.parquet'))
    print(R.shape, C.shape, 'missing recs', R.isna().sum().sum())


if __name__ == '__main__':
    main_views() if 'views' in sys.argv else main()
