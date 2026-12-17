"""Development only: univariate AUROC of every feature on the development set (PD vs DD and PD vs HC)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pd_lib import *
from sklearn.metrics import roc_auc_score

S = load_subjects(); sp = load_splits(); Sd = S.loc[sp['dev']]
X = build_matrix(dict(side='MALA', contrast=True, asym=True, coh=True, nms=True, groups=True, demo=True), Sd)
rows = []
for task in ('PD_DD', 'PD_HC'):
    ids, y = task_subjects(Sd, task)
    for c in X.columns:
        v = X.loc[ids, c].values; m = ~np.isnan(v)
        if m.sum() < 20 or np.nanstd(v) == 0: continue
        a = roc_auc_score(y[m], v[m]); rows.append(dict(task=task, feat=c, auc=a, dev=abs(a - 0.5)))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'dev', 'univariate.csv'), index=False)
for task in ('PD_DD', 'PD_HC'):
    print(task); print(R[R.task == task].sort_values('dev', ascending=False).head(40)[['feat', 'auc']].to_string(index=False))
    T = R[R.task == task].copy(); T['kind'] = T.feat.str.split('|').str[0]
    T['f'] = T.feat.str.split('|').str[-1]
    print(T.groupby('f').dev.max().sort_values(ascending=False).head(20))
