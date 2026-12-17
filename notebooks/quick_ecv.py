"""Quick summary of available E-CV predictions."""
import glob, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pd_lib import metrics
for f in sorted(glob.glob(os.path.join(os.path.dirname(__file__), '..', 'outputs', 'preds', 'ecv_*.csv'))):
    m = metrics(pd.read_csv(f))
    print(f"{os.path.basename(f)[4:-4]:28s} AUC {m['auc']:.3f} (fold {m['auc_fold_mean']:.3f}±{m['auc_fold_sd']:.3f})  BA {m['ba_fold_mean']:.3f}±{m['ba_fold_sd']:.3f}  Se {m['se']:.2f} Sp {m['sp']:.2f}")
