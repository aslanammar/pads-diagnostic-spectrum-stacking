"""Development: SpecNet expert alone on dev-CV (no inner threshold loop)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pd_lib as L, pd_psd as P

S = L.load_subjects(); sp = L.load_splits(); Sd = S.loc[sp['dev']]
ep = int(sys.argv[1]); seeds = int(sys.argv[2])
f = P.specnet_fit(S.condition, epochs=ep, seeds=seeds)
X = pd.DataFrame(index=Sd.index)
Pr = L.run_cv(f, X, Sd, 'PD_DD', sp['dev_cv'], need_thr=False)
Pr.to_csv(os.path.join(L.OUT, 'dev', f'specnet_e{ep}_s{seeds}_PD_DD.csv'), index=False)
m = L.metrics(Pr); print(f"specnet e{ep} s{seeds} PD_DD AUC {m['auc']:.3f} (sd {m['auc_sd_rep']:.3f})", flush=True)
