"""Quick summary of available lockbox predictions (AUROC, BA)."""
import glob, os
import pandas as pd
from sklearn.metrics import roc_auc_score
for f in sorted(glob.glob(os.path.join(os.path.dirname(__file__), '..', 'outputs', 'preds', 'lockbox_*.csv'))):
    P = pd.read_csv(f); yh = P.p >= P.thr
    se = (yh & (P.y == 1)).sum() / (P.y == 1).sum(); sp = (~yh & (P.y == 0)).sum() / (P.y == 0).sum()
    print(f'{os.path.basename(f)[8:-4]:28s} n={len(P):3d} AUC {roc_auc_score(P.y, P.p):.3f} BA {(se + sp) / 2:.3f} Se {se:.2f} Sp {sp:.2f}')
