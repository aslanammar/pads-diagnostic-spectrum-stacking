"""Secondary analyses of the frozen DSS: (1) PD vs each DD subtype (E-CV repeat-averaged scores); (2) sex/age subgroup
AUROC; (3) model fitted on all participants: motor-expert importance (gain by task, sensor feature) and NMS coefficients,
meta-learner weights; (4) calibration (reliability bins). Writes outputs/tables/analysis_*.csv"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pd_lib import *
from pd_stats import auc_ci
from sklearn.metrics import roc_auc_score
import pd_methods as M

TAB = os.path.join(OUT, 'tables'); S = load_subjects()


def subtype():
    P = pd.read_csv(os.path.join(OUT, 'preds', 'ecv_dss_PD_DD.csv'), dtype={'id': str})
    A = P.groupby('id').agg(y=('y', 'first'), p=('p', 'mean'), thr=('thr', 'mean')); A['cond'] = S.loc[A.index, 'condition']
    pdp = A[A.y == 1]; rows = []
    for c in ['Essential Tremor', 'Atypical Parkinsonism', 'Multiple Sclerosis', 'Other Movement Disorders']:
        d = A[A.cond == c]; yy = np.r_[np.ones(len(pdp)), np.zeros(len(d))]; pp = np.r_[pdp.p, d.p]
        lo, hi = auc_ci(yy, pp, B=2000)
        # per-repeat thresholds: fraction of subtype correctly called "not PD" (specificity), averaged over repeats
        Q = P[P.id.isin(d.index)]; spec = ((Q.p < Q.thr).groupby(Q.rep).mean()).mean()
        rows.append(dict(subtype=c, n=len(d), auc_vs_pd=roc_auc_score(yy, pp), lo=lo, hi=hi, specificity=spec, mean_score=d.p.mean()))
    Q = P[P.y == 1]; rows.append(dict(subtype="Parkinson's (sensitivity)", n=len(pdp), specificity=((Q.p >= Q.thr).groupby(Q.rep).mean()).mean(), mean_score=pdp.p.mean()))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(TAB, 'analysis_subtype.csv'), index=False); print(R.round(3))


def subgroups():
    rows = []
    for task in ('PD_DD', 'PD_HC'):
        P = pd.read_csv(os.path.join(OUT, 'preds', f'ecv_dss_{task}.csv'), dtype={'id': str})
        A = P.groupby('id').agg(y=('y', 'first'), p=('p', 'mean'))
        A['sex'] = S.loc[A.index, 'gender']; A['age'] = S.loc[A.index, 'age']
        for name, m in [('female', A.sex == 'female'), ('male', A.sex == 'male'), ('age < 65', A.age < 65), ('age >= 65', A.age >= 65)]:
            d = A[m]; lo, hi = auc_ci(d.y.values, d.p.values, B=2000)
            rows.append(dict(task=task, subgroup=name, n=len(d), n_pos=int(d.y.sum()), auc=roc_auc_score(d.y, d.p), lo=lo, hi=hi))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(TAB, 'analysis_subgroups.csv'), index=False); print(R.round(3))


def calibration():
    rows = []
    for task in ('PD_DD', 'PD_HC'):
        P = pd.read_csv(os.path.join(OUT, 'preds', f'ecv_dss_{task}.csv'))
        P['bin'] = pd.qcut(P.p, 10, labels=False, duplicates='drop')
        for b, g in P.groupby('bin'): rows.append(dict(task=task, bin=b, mean_pred=g.p.mean(), obs=g.y.mean(), n=len(g)))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'analysis_calibration.csv'), index=False)


def importance():
    """Fit the frozen experts on all participants (per task) and report importance."""
    import lightgbm as lgb
    rows, coefs = [], []
    for task in ('PD_DD', 'PD_HC'):
        EXCLUDE.clear()
        fit, X = M.get('dss', S); V = view_matrices(S); g = [c for c in V[0].columns if '|gyr|' in c]
        ids, y = task_subjects(S, task); tr = list(S.index)
        lab = S.loc[tr, 'condition'].values.copy()
        m = M.base_model('lgbm'); Xa = pd.concat([v.loc[tr, g] for v in V]); m.fit(Xa.values, np.tile(lab, 3))
        gain = m.booster_.feature_importance('gain'); gain = gain / gain.sum()
        for c, v in zip(g, gain):
            t, side, sn, f = c.split('|'); rows.append(dict(task=task, task_name=t, side=side, feature=f, gain=v))
        nq = nms_cols(S) + ['nms_sum']; lr = make_model('lr', C=0.1).fit(X.loc[ids, nq], y)
        for c, v in zip(nq, lr[-1].coef_[0]): coefs.append(dict(task=task, item=c, coef=v))
        break_ = None
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'analysis_importance.csv'), index=False)
    pd.DataFrame(coefs).to_csv(os.path.join(TAB, 'analysis_nms_coef.csv'), index=False)
    R = pd.DataFrame(rows)
    print(R.groupby('task_name').gain.sum().sort_values(ascending=False)); print(R.groupby('feature').gain.sum().sort_values(ascending=False))
    print(R.groupby('side').gain.sum())


if __name__ == '__main__':
    subtype(); subgroups(); calibration(); importance()
