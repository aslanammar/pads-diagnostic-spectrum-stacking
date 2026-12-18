"""Protocol amendment A6: dev-CV selection among ten candidates, E-CV / lockbox metrics of all ten, nested-selection
estimate, comparison with the published PD-vs-DD results and paired tests. Writes outputs/tables/a6_*.csv."""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pd_lib import OUT
from pd_stats import delong, auc_ci, corrected_ttest, holm
from pd_report import binm
from pd_a6 import CANDIDATES
from sklearn.metrics import roc_auc_score

TAB = os.path.join(OUT, 'tables'); PA6 = os.path.join(OUT, 'preds_a6'); PRED = os.path.join(OUT, 'preds')
LIT = {'PD_DD': dict(auc=82.74, ba=75.03), 'PD_HC': dict(auc=97.04, ba=91.01)}  # NeuroEdge-X (3 x 5-fold), %
LIT_COMP = ['bandpower_nms_lr', 'varghese_full']  # re-implemented published pipelines (Holm family)


def read(setting, m, task):
    for d in (PA6, PRED):
        f = os.path.join(d, f'{setting}_{m}_{task}.csv')
        if os.path.exists(f): return pd.read_csv(f, dtype={'id': str})
    return None


def summary(P):
    F = pd.DataFrame([dict(auc=roc_auc_score(g.y, g.p), **binm(g)) for _, g in P.groupby(['rep', 'fold'])])
    pooled = np.mean([roc_auc_score(g.y, g.p) for _, g in P.groupby('rep')])
    J = len(F); q = stats.t.ppf(0.975, J - 1); se = np.sqrt((1 / J + 1 / 4) * F.auc.var(ddof=1))
    return dict(auc=pooled, auc_fold_mean=F.auc.mean(), auc_fold_sd=F.auc.std(), auc_fold_lo=F.auc.mean() - q * se,
                auc_fold_hi=F.auc.mean() + q * se, ba_fold_mean=F.ba.mean(), ba_fold_sd=F.ba.std(), se_fold=F.se.mean(),
                sp_fold=F.sp.mean(), folds=J), F


def dev_table():
    d = pd.read_csv(os.path.join(OUT, 'dev', 'dev_results.csv'))
    d = d[d.config.isin(CANDIDATES + ['dss', 'mx_spvwG.nms.avg'])].drop_duplicates(['config', 'task'], keep='last')
    T = d.pivot(index='config', columns='task', values=['auc', 'ba', 'sec'])
    T.columns = [f'{a}_{b}' for a, b in T.columns]; T = T.reset_index()
    C = T[T.config.isin(CANDIDATES)].copy()
    best = C.auc_PD_DD.max(); ties = C[C.auc_PD_DD >= best - 0.002]
    sel = ties.assign(cost=ties.sec_PD_DD + ties.sec_PD_HC).sort_values('cost').config.iloc[0]
    T['selected'] = T.config == sel
    T.to_csv(os.path.join(TAB, 'a6_dev.csv'), index=False)
    return T, sel


def nested(task, reps):
    Ps = {c: read('ecv', c, task) for c in CANDIDATES}
    Ps = {c: P for c, P in Ps.items() if P is not None and P.rep.nunique() >= reps}
    rows, pick = [], []
    for (r, k), _ in Ps[CANDIDATES[0]][lambda x: x.rep < reps].groupby(['rep', 'fold']):
        inner = {c: P[(P.rep == r) & (P.fold == k)].inner_auc.iloc[0] for c, P in Ps.items()}
        c = max(Ps, key=lambda c: (inner[c], -CANDIDATES.index(c)))
        pick.append(dict(rep=r, fold=k, chosen=c, inner_auc=inner[c])); rows.append(Ps[c][(Ps[c].rep == r) & (Ps[c].fold == k)])
    return pd.concat(rows), pd.DataFrame(pick)


def paired(Pa, Pb):
    reps = sorted(set(Pa.rep) & set(Pb.rep)); A = Pa[Pa.rep.isin(reps)]; Bq = Pb[Pb.rep.isin(reps)]
    av = A.groupby('id').agg(y=('y', 'first'), p=('p', 'mean')); bv = Bq.groupby('id').agg(p=('p', 'mean')).loc[av.index]
    a1, a2, d, se, p = delong(av.y.values, av.p.values, bv.p.values)
    lo, hi = auc_ci(av.y.values, av.p.values, B=2000, p2=bv.p.values)
    fa = {(r, k): (roc_auc_score(g.y, g.p), binm(g)['ba']) for (r, k), g in A.groupby(['rep', 'fold'])}
    fb = {(r, k): (roc_auc_score(g.y, g.p), binm(g)['ba']) for (r, k), g in Bq.groupby(['rep', 'fold'])}
    keys = sorted(set(fa) & set(fb))
    mu, pt = corrected_ttest([fa[x][0] - fb[x][0] for x in keys], 4, 1)
    mub, ptb = corrected_ttest([fa[x][1] - fb[x][1] for x in keys], 4, 1)
    return dict(reps=len(reps), auc_a=a1, auc_b=a2, diff=d, lo=lo, hi=hi, p_delong=p, fold_auc_diff=mu, p_cvt=pt,
                fold_ba_diff=mub, p_cvt_ba=ptb)


def main():
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    T, sel = dev_table(); print(T.round(3).to_string(index=False)); print('SELECTED (dev-CV):', sel)
    rows, lb, prs, nest = [], [], [], []
    for task in ('PD_DD', 'PD_HC'):
        for m in CANDIDATES + ['dss', 'dss_ew'] + LIT_COMP:
            P = read('ecv', m, task)
            if P is not None:
                s, _ = summary(P); rows.append(dict(method=m, task=task, reps=P.rep.nunique(), **s))
            Q = read('lockbox', m, task)
            if Q is not None:
                lo, hi = auc_ci(Q.y.values, Q.p.values, B=2000)
                lb.append(dict(method=m, task=task, auc=roc_auc_score(Q.y, Q.p), lo=lo, hi=hi, **binm(Q)))
        if all(read('ecv', c, task) is not None for c in CANDIDATES):
            Pn, pick = nested(task, 10); s, _ = summary(Pn)
            rows.append(dict(method='nested_selection', task=task, reps=Pn.rep.nunique(), **s))
            pick.assign(task=task).to_csv(os.path.join(TAB, f'a6_nested_picks_{task}.csv'), index=False)
            nest.append(pick.chosen.value_counts().rename(task))
            Pn.to_csv(os.path.join(PA6, f'ecv_nested_selection_{task}.csv'), index=False)
        for prop in (sel, 'nested_selection'):
            Pa = read('ecv', prop, task)
            if Pa is None: continue
            fam = []
            for comp in LIT_COMP + ['dss', 'dss_ew']:
                Pb = read('ecv', comp, task)
                if Pb is None or comp == prop: continue
                r = dict(task=task, method=prop, comparator=comp, **paired(Pa, Pb)); prs.append(r)
            sub = [i for i, r in enumerate(prs) if r['task'] == task and r['method'] == prop and r['comparator'] in LIT_COMP]
            adj = holm([prs[i]['p_delong'] for i in sub])
            for i, a in zip(sub, adj): prs[i]['p_delong_holm'] = a
    R = pd.DataFrame(rows); R.to_csv(os.path.join(TAB, 'a6_ecv.csv'), index=False)
    L = pd.DataFrame(lb); L.to_csv(os.path.join(TAB, 'a6_lockbox.csv'), index=False)
    Q = pd.DataFrame(prs); Q.to_csv(os.path.join(TAB, 'a6_paired.csv'), index=False)
    print(R.round(4).to_string(index=False)); print(L.round(3).to_string(index=False)); print(Q.round(4).to_string(index=False))
    if nest: print(pd.concat(nest, axis=1))
    for task in ('PD_DD', 'PD_HC'):
        for m in (sel, 'nested_selection'):
            r = R[(R.method == m) & (R.task == task)]
            if not len(r): continue
            r = r.iloc[0]; lit = LIT[task]
            num = r.auc_fold_mean * 100 > lit['auc'] and r.ba_fold_mean * 100 > lit['ba']
            print(f"{task} {m}: fold AUROC {100*r.auc_fold_mean:.2f} [{100*r.auc_fold_lo:.2f}, {100*r.auc_fold_hi:.2f}] vs {lit['auc']}; "
                  f"BA {100*r.ba_fold_mean:.2f} vs {lit['ba']}; numerically above: {num}; CI lower > lit: {100*r.auc_fold_lo > lit['auc']}")


if __name__ == '__main__':
    main()
