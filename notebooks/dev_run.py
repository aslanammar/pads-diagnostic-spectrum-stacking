"""Development experiments: dev-CV (3 x 5-fold inside the development set). Usage: py dev_run.py <config> [<config> ...]
Results appended to outputs/dev/dev_results.csv; OOF predictions to outputs/dev/<config>_<task>.csv."""
import os, sys, time, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pd_lib import *
import pd_methods as M

DEV = os.path.join(OUT, 'dev'); os.makedirs(DEV, exist_ok=True)


def main(names, tasks=('PD_DD', 'PD_HC')):
    S = load_subjects(); sp = load_splits(); Sd = S.loc[sp['dev']]
    for name in names:
        for task in tasks:
            t0 = time.time(); fitfun, X = M.get(name, Sd)
            P = run_cv(fitfun, X, Sd, task, sp['dev_cv'])
            P.to_csv(os.path.join(DEV, f'{name}_{task}.csv'), index=False)
            m = metrics(P); m.update(config=name, task=task, n_feat=X.shape[1], sec=round(time.time() - t0))
            f = os.path.join(DEV, 'dev_results.csv')
            pd.DataFrame([m]).to_csv(f, mode='a', header=not os.path.exists(f), index=False)
            print(f"{name:28s} {task}  AUC {m['auc']:.3f} (sd {m['auc_sd_rep']:.3f})  BA {m['ba']:.3f}  AP {m['ap']:.3f}  nfeat {X.shape[1]}  {m['sec']}s", flush=True)


if __name__ == '__main__':
    args = sys.argv[1:]; tasks = ('PD_DD', 'PD_HC')
    if args and args[0].startswith('--task='): tasks = (args[0][7:],); args = args[1:]
    main(args, tasks)
