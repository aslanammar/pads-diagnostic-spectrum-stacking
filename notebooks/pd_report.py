"""Result tables from outputs/preds (final evaluation): metrics per method/task/setting, paired statistics vs the
proposed method. Writes outputs/tables/*.csv."""
import os, sys, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pd_lib import OUT, metrics
from pd_stats import delong, auc_ci, corrected_ttest, holm
from sklearn.metrics import roc_auc_score

PRED = os.path.join(OUT, 'preds'); TAB = os.path.join(OUT, 'tables'); os.makedirs(TAB, exist_ok=True)
PROPOSED = sys.argv[1] if len(sys.argv) > 1 else 'dispec'


def load(setting):
    D = {}
    for f in glob.glob(os.path.join(PRED, f'{setting}_*.csv')):
        b = os.path.basename(f)[len(setting) + 1:-4]; task = b[-5:]; m = b[:-6]; D[(m, task)] = pd.read_csv(f, dtype={'id': str})
    return D


def binm(g):
    yhat = (g.p >= g.thr).astype(int); y = g.y
    se = ((yhat == 1) & (y == 1)).sum() / (y == 1).sum(); sp = ((yhat == 0) & (y == 0)).sum() / (y == 0).sum()
    ppv = ((yhat == 1) & (y == 1)).sum() / max((yhat == 1).sum(), 1)
    f1 = 2 * ppv * se / max(ppv + se, 1e-9)
    tp = ((yhat == 1) & (y == 1)).sum(); tn = ((yhat == 0) & (y == 0)).sum(); fp = ((yhat == 1) & (y == 0)).sum(); fn = ((yhat == 0) & (y == 1)).sum()
    mcc = (tp * tn - fp * fn) / np.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1))
    # macro-F1 (as NeuroEdge-X)
    npv = tn / max(tn + fn, 1); f1n = 2 * npv * sp / max(npv + sp, 1e-9)
    return dict(ba=(se + sp) / 2, se=se, sp=sp, f1=f1, macro_f1=(f1 + f1n) / 2, mcc=mcc)


def ecv_tables():
    D = load('ecv'); rows, prs = [], []
    for (m, task), P in sorted(D.items()):
        mm = metrics(P)
        fl = [dict(rep=r, fold=k, auc=roc_auc_score(g.y, g.p), **binm(g)) for (r, k), g in P.groupby(['rep', 'fold'])]
        F = pd.DataFrame(fl)
        avg = P.groupby('id').agg(y=('y', 'first'), p=('p', 'mean'))
        lo, hi = auc_ci(avg.y.values, avg.p.values, B=2000)
        rows.append(dict(method=m, task=task, auc=mm['auc'], auc_lo=lo, auc_hi=hi, auc_sd_rep=mm['auc_sd_rep'], ap=mm['ap'], brier=mm['brier'],
                         auc_fold_mean=F.auc.mean(), auc_fold_sd=F.auc.std(), ba_fold_mean=F.ba.mean(), ba_fold_sd=F.ba.std(),
                         se_fold_mean=F.se.mean(), sp_fold_mean=F.sp.mean(), f1_fold_mean=F.f1.mean(), macro_f1_fold_mean=F.macro_f1.mean(),
                         mcc_fold_mean=F.mcc.mean(), auc_avgscore=roc_auc_score(avg.y, avg.p), n=len(avg), reps=P.rep.nunique()))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(TAB, 'ecv_metrics.csv'), index=False)
    for task in ('PD_DD', 'PD_HC'):
        if (PROPOSED, task) not in D: continue
        Pp = D[(PROPOSED, task)]; avp = Pp.groupby('id').agg(y=('y', 'first'), p=('p', 'mean'))
        fp = {(r, k): roc_auc_score(g.y, g.p) for (r, k), g in Pp.groupby(['rep', 'fold'])}
        bp = {(r, k): binm(g)['ba'] for (r, k), g in Pp.groupby(['rep', 'fold'])}
        for (m, t), P in sorted(D.items()):
            if t != task or m == PROPOSED: continue
            reps = sorted(set(P.rep) & set(Pp.rep))
            av = P[P.rep.isin(reps)].groupby('id').agg(p=('p', 'mean')).loc[avp.index]
            a1, a2, d, se, p = delong(avp.y.values, avp.p.values, av.p.values)
            lo, hi = auc_ci(avp.y.values, avp.p.values, B=2000, p2=av.p.values)
            fd = [fp[(r, k)] - roc_auc_score(g.y, g.p) for (r, k), g in P[P.rep.isin(reps)].groupby(['rep', 'fold'])]
            bd = [bp[(r, k)] - binm(g)['ba'] for (r, k), g in P[P.rep.isin(reps)].groupby(['rep', 'fold'])]
            mu, pt = corrected_ttest(fd, 4, 1); mub, ptb = corrected_ttest(bd, 4, 1)
            prs.append(dict(task=task, comparator=m, reps=len(reps), auc_prop=a1, auc_comp=a2, diff=d, lo=lo, hi=hi, p_delong=p,
                            fold_auc_diff=mu, p_cvt=pt, fold_ba_diff=mub, p_cvt_ba=ptb))
    Q = pd.DataFrame(prs)
    if len(Q):
        for task in Q.task.unique():
            i = Q.task == task; Q.loc[i, 'p_delong_holm'] = holm(Q.loc[i, 'p_delong'].values); Q.loc[i, 'p_cvt_holm'] = holm(Q.loc[i, 'p_cvt'].values)
    Q.to_csv(os.path.join(TAB, 'ecv_paired.csv'), index=False)
    return R, Q


def lockbox_tables():
    D = load('lockbox'); rows, prs = [], []
    for (m, task), P in sorted(D.items()):
        lo, hi = auc_ci(P.y.values, P.p.values, B=2000)
        rows.append(dict(method=m, task=task, auc=roc_auc_score(P.y, P.p), auc_lo=lo, auc_hi=hi, n=len(P), **binm(P)))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(TAB, 'lockbox_metrics.csv'), index=False)
    for task in ('PD_DD', 'PD_HC'):
        if (PROPOSED, task) not in D: continue
        Pp = D[(PROPOSED, task)].set_index('id')
        for (m, t), P in sorted(D.items()):
            if t != task or m == PROPOSED: continue
            P = P.set_index('id').loc[Pp.index]
            a1, a2, d, se, p = delong(Pp.y.values, Pp.p.values, P.p.values)
            lo, hi = auc_ci(Pp.y.values, Pp.p.values, B=2000, p2=P.p.values)
            prs.append(dict(task=task, comparator=m, auc_prop=a1, auc_comp=a2, diff=d, lo=lo, hi=hi, p_delong=p))
    Q = pd.DataFrame(prs)
    if len(Q):
        for task in Q.task.unique():
            i = Q.task == task; Q.loc[i, 'p_holm'] = holm(Q.loc[i, 'p_delong'].values)
    Q.to_csv(os.path.join(TAB, 'lockbox_paired.csv'), index=False)
    return R, Q


if __name__ == '__main__':
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    for f in (ecv_tables, lockbox_tables):
        R, Q = f(); print(R.round(3).to_string(index=False)); print(Q.round(4).to_string(index=False))
