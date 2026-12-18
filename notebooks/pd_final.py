"""Final evaluation (only after FROZEN): E-lockbox (train on development set, test once on lockbox) and E-CV
(10 x 5-fold on all participants). Usage: py pd_final.py <setting: lockbox|ecv> <method> [<method> ...]
Predictions -> outputs/preds/<setting>_<method>_<task>.csv"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pd_lib import *
import pd_methods as M

PRED = os.path.join(OUT, 'preds'); os.makedirs(PRED, exist_ok=True)


def main(setting, names, tasks=('PD_DD', 'PD_HC'), reps=10):
    S = load_subjects(); sp = load_splits()
    for name in names:
        for task in tasks:
            f = os.path.join(PRED, f'{setting}_{name}_{task}.csv')
            if os.path.exists(f): print('exists', f); continue
            t0 = time.time(); fitfun, X = M.get(name, S)
            if setting == 'lockbox':
                ids, y = task_subjects(S, task); ys = pd.Series(y, index=ids)
                tr = [i for i in ids if i in set(sp['dev'])]; te = [i for i in ids if i in set(sp['lockbox'])]
                import pd_lib; pd_lib.EXCLUDE.clear(); pd_lib.EXCLUDE.update(sp['lockbox'])  # no lockbox participant in any fit
                p, thr = fit_predict(fitfun, X.loc[tr], ys[tr].values, X.loc[te], inner_seed=0)
                P = pd.DataFrame(dict(id=te, rep=0, fold=0, y=ys[te].values, p=p, thr=thr))
            else:
                P = run_cv(fitfun, X, S, task, sp['ecv'][:reps])
            P.to_csv(f, index=False); m = metrics(P)
            print(f"{setting} {name:26s} {task} AUC {m['auc']:.3f} BA {m['ba']:.3f} AP {m['ap']:.3f} {time.time() - t0:.0f}s", flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]; tasks = ('PD_DD', 'PD_HC'); reps = 10
    if a[0].startswith('--out='):  # separate prediction folder (A6 round: outputs/preds_a6)
        PRED = os.path.join(OUT, a[0][6:]); os.makedirs(PRED, exist_ok=True); a = a[1:]
    if a[0].startswith('--task='): tasks = (a[0][7:],); a = a[1:]
    if a[0].startswith('--reps='): reps = int(a[0][7:]); a = a[1:]
    main(a[0], a[1:], tasks, reps)
