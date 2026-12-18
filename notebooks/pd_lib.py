"""Shared code: subject table, feature-matrix assembly (per-recording, side ordering, examination contrasts,
asymmetry, coherence, questionnaire), models, cross-validation with inner threshold selection, metrics."""
import json, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); PROC = os.path.join(ROOT, 'data', 'proc')
OUT = os.path.join(ROOT, 'outputs')
TASKS = ['Relaxed', 'RelaxedTask', 'StretchHold', 'LiftHold', 'HoldWeight', 'PointFinger', 'DrinkGlas', 'CrossArms',
         'TouchIndex', 'TouchNose', 'Entrainment']
KINETIC = ['PointFinger', 'DrinkGlas', 'TouchIndex', 'TouchNose']
POSTURE = ['StretchHold', 'LiftHold']
REST = ['Relaxed', 'RelaxedTask']
TGROUPS = {'rest': ['Relaxed', 'RelaxedTask'], 'posture': ['StretchHold', 'LiftHold', 'HoldWeight', 'CrossArms'],
           'kinetic': ['PointFinger', 'DrinkGlas', 'TouchIndex', 'TouchNose'], 'entrain': ['Entrainment']}
CFEATS = ['lp_b1', 'lp_b2', 'lp_b3', 'lp_b4', 'lp_tr', 'rel_tr', 'fpk', 'conc', 'lrms', 'acmax', 'sent']


def group_of(c):
    return 'HC' if c == 'Healthy' else ('PD' if c == "Parkinson's" else 'DD')


def load_subjects():
    S = pd.read_csv(os.path.join(PROC, 'subjects.csv'), dtype={'id': str}).set_index('id')
    S['group'] = S['condition'].map(group_of)
    return S


def load_splits():
    return json.load(open(os.path.join(PROC, 'splits.json')))


def nms_cols(S):
    return sorted(c for c in S.columns if c.startswith('nms_'))


_CACHE = {}
EXCLUDE = set()  # ids of the current outer test set; experts that borrow other-group subjects must skip these


def view_matrices(S, n_views=3):
    """Rec-only (more/less-affected side) matrices computed from the half-length segment views."""
    R0, C0 = rec_table(); out = []
    for v in range(n_views):
        _CACHE['R'] = pd.read_parquet(os.path.join(PROC, f'rec_features_view{v}.parquet'))
        out.append(build_matrix(dict(side='MALA', contrast=False, asym=False, coh=False, nms=False), S))
    _CACHE['R'] = R0
    return out


FEATVER = ['']  # '' = v1 features, '_v2' = with movement-quality features


def rec_table():
    v = FEATVER[0]
    if _CACHE.get('ver') != v:
        _CACHE['R'] = pd.read_parquet(os.path.join(PROC, f'rec_features{v}.parquet'))
        _CACHE['C'] = pd.read_parquet(os.path.join(PROC, f'coh_features{v}.parquet')); _CACHE['ver'] = v
    return _CACHE['R'], _CACHE['C']


def col(R, task, wr, sn, f):
    return R[f'{task}|{wr}|{sn}|{f}']


def build_matrix(cfg, S):
    """cfg keys: side ('LR' | 'MALA' | 'both'), rec (bool), contrast (bool), asym (bool), coh (bool), nms (bool),
    demo (bool), sensors (tuple), feats (list or None)."""
    R, C = rec_table(); R = R.loc[S.index]; C = C.loc[S.index]
    sensors = cfg.get('sensors', ('acc', 'gyr')); blocks = []
    feats = sorted({c.split('|')[3] for c in R.columns})
    if cfg.get('feats'): feats = [f for f in feats if f in cfg['feats']]
    # more-affected side: higher tremor-band gyroscope power averaged over all tasks
    tl = np.nanmean(np.stack([col(R, t, 'LeftWrist', 'gyr', 'lp_tr') for t in TASKS], 1), 1)
    tr = np.nanmean(np.stack([col(R, t, 'RightWrist', 'gyr', 'lp_tr') for t in TASKS], 1), 1)
    left_ma = tl >= tr
    side = {}
    for t in TASKS:
        for sn in sensors:
            for f in feats:
                k = f'{t}|LeftWrist|{sn}|{f}'
                if k not in R.columns: continue
                l = R[k].values; r = R[f'{t}|RightWrist|{sn}|{f}'].values
                side[(t, sn, f)] = (l, r, np.where(left_ma, l, r), np.where(left_ma, r, l))
    if cfg.get('rec', True):
        d = {}
        for (t, sn, f), (l, r, ma, la) in side.items():
            if cfg.get('side', 'MALA') in ('LR', 'both'): d[f'{t}|L|{sn}|{f}'] = l; d[f'{t}|R|{sn}|{f}'] = r
            if cfg.get('side', 'MALA') in ('MALA', 'both'): d[f'{t}|MA|{sn}|{f}'] = ma; d[f'{t}|LA|{sn}|{f}'] = la
        blocks.append(pd.DataFrame(d, index=S.index))
    if cfg.get('groups', False):
        d = {}
        for gname, ts in TGROUPS.items():
            for sn in sensors:
                for f in feats:
                    if (ts[0], sn, f) not in side: continue
                    for si, nm in ((2, 'MA'), (3, 'LA')):
                        d[f'grp|{gname}|{nm}|{sn}|{f}'] = np.nanmean(np.stack([side[(t, sn, f)][si] for t in ts], 1), 1)
        blocks.append(pd.DataFrame(d, index=S.index))
    if cfg.get('asym', True):
        d = {}
        for (t, sn, f), (l, r, ma, la) in side.items():
            if f in CFEATS: d[f'asym|{t}|{sn}|{f}'] = ma - la
        d['asym|global_tr'] = np.abs(tl - tr)
        blocks.append(pd.DataFrame(d, index=S.index))
    if cfg.get('contrast', True):
        d = {}
        for sn in sensors:
            for f in CFEATS:
                if (TASKS[0], sn, f) not in side: continue
                for si, nm in ((2, 'MA'), (3, 'LA')):
                    g = lambda ts: np.nanmean(np.stack([side[(t, sn, f)][si] for t in ts], 1), 1)
                    rest, post, kin = g(REST), g(POSTURE), g(KINETIC)
                    d[f'con|dist|{nm}|{sn}|{f}'] = side[('RelaxedTask', sn, f)][si] - side[('Relaxed', sn, f)][si]
                    d[f'con|post-rest|{nm}|{sn}|{f}'] = post - rest
                    d[f'con|load|{nm}|{sn}|{f}'] = side[('HoldWeight', sn, f)][si] - side[('LiftHold', sn, f)][si]
                    d[f'con|kin-post|{nm}|{sn}|{f}'] = kin - post
                    d[f'con|entr-rest|{nm}|{sn}|{f}'] = side[('Entrainment', sn, f)][si] - rest
                    d[f'con|lift-stretch|{nm}|{sn}|{f}'] = side[('LiftHold', sn, f)][si] - side[('StretchHold', sn, f)][si]
        blocks.append(pd.DataFrame(d, index=S.index))
    if cfg.get('coh', True):
        blocks.append(C[[c for c in C.columns if c.split('|')[1] in sensors]].add_prefix('coh|'))
    if cfg.get('nms', True):
        q = S[nms_cols(S)].astype(float); q['nms_sum'] = q.sum(1); blocks.append(q)
    if cfg.get('demo', False):
        blocks.append(pd.DataFrame({'age': S['age'].astype(float), 'male': (S['gender'] == 'male').astype(float)}, index=S.index))
    return pd.concat(blocks, axis=1).astype(float)


def exam_scores(S):
    """Compact set of neurologist-style examination indices (more-affected side MA unless stated), from v1 features."""
    X = build_matrix(dict(side='MALA', contrast=False, asym=False, coh=True, nms=False, groups=True), S)
    g = lambda grp, side, sn, f: X[f'grp|{grp}|{side}|{sn}|{f}']
    t = lambda task, side, sn, f: X[f'{task}|{side}|{sn}|{f}']
    d = {
        'rest_tremor': g('rest', 'MA', 'gyr', 'lp_tr'), 'post_tremor': g('posture', 'MA', 'gyr', 'lp_tr'),
        'kin_tremor': g('kinetic', 'MA', 'gyr', 'lp_tr'),
        'rest_minus_post': g('rest', 'MA', 'gyr', 'lp_tr') - g('posture', 'MA', 'gyr', 'lp_tr'),
        'kin_minus_post': g('kinetic', 'MA', 'gyr', 'lp_tr') - g('posture', 'MA', 'gyr', 'lp_tr'),
        'rest_freq': g('rest', 'MA', 'gyr', 'fpk'), 'post_freq': g('posture', 'MA', 'acc', 'fpk'),
        'rest_conc': g('rest', 'MA', 'gyr', 'conc'), 'post_conc': g('posture', 'MA', 'acc', 'conc'),
        'distraction': t('RelaxedTask', 'MA', 'gyr', 'lp_tr') - t('Relaxed', 'MA', 'gyr', 'lp_tr'),
        'reemerg_latency': t('LiftHold', 'MA', 'acc', 'onset'), 'reemerg_growth': t('LiftHold', 'MA', 'acc', 'late_early'),
        'load_freq_shift': t('HoldWeight', 'MA', 'acc', 'fpk') - t('LiftHold', 'MA', 'acc', 'fpk'),
        'load_power': t('HoldWeight', 'MA', 'acc', 'lp_b1'), 'load_power_LA': t('HoldWeight', 'LA', 'acc', 'lp_b1'),
        'entrain_freq_shift': t('Entrainment', 'MA', 'acc', 'fpk') - g('rest', 'MA', 'acc', 'fpk'),
        'asym_rest': g('rest', 'MA', 'gyr', 'lp_tr') - g('rest', 'LA', 'gyr', 'lp_tr'),
        'asym_post': g('posture', 'MA', 'gyr', 'lp_tr') - g('posture', 'LA', 'gyr', 'lp_tr'),
        'asym_kin_move': g('kinetic', 'MA', 'gyr', 'lrms') - g('kinetic', 'LA', 'gyr', 'lrms'),
        'kin_move': g('kinetic', 'MA', 'gyr', 'lrms'), 'kin_jerk': g('kinetic', 'MA', 'acc', 'ljerk'),
        'post_coh': X['coh|StretchHold|acc|coh'], 'rest_coh': X['coh|Relaxed|gyr|coh'],
    }
    return pd.DataFrame(d, index=S.index).add_prefix('exam|')


# ---------------- models ----------------
def make_model(name, **kw):
    if name == 'lgbm':
        import lightgbm as lgb
        p = dict(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=10, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.3, reg_lambda=1.0, verbose=-1, n_jobs=4, random_state=0)
        p.update(kw); return lgb.LGBMClassifier(**p)
    if name in ('lr', 'enet'):
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        if name == 'lr': clf = LogisticRegression(C=kw.get('C', 0.05), max_iter=5000, class_weight='balanced')
        else: clf = LogisticRegression(C=kw.get('C', 0.1), penalty='elasticnet', l1_ratio=kw.get('l1', 0.5), solver='saga', max_iter=5000, class_weight='balanced')
        return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), clf)
    raise ValueError(name)


THRRULE = ['youden']  # 'youden' (frozen) or 'eer' (post-hoc: sensitivity = specificity on training OOF)


def youden(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    if THRRULE[0] == 'eer': return thr[np.argmin(np.abs(tpr - (1 - fpr)))]
    return thr[np.argmax(tpr - fpr)]


def fit_predict(fitfun, Xtr, ytr, Xte, inner_seed=0, need_thr=True):
    """fitfun(Xtr, ytr, Xte) -> probabilities for Xte. Threshold by Youden on inner 5-fold OOF of the training set."""
    p = fitfun(Xtr, ytr, Xte)
    thr = 0.5; LAST_INNER[0] = np.nan
    if isinstance(p, tuple):  # fitfun already returns inner out-of-fold training predictions
        p, oof = p; LAST_INNER[0] = roc_auc_score(ytr, oof)
        return p, (youden(ytr, oof) if need_thr else 0.5)
    if need_thr:
        oof = np.zeros(len(ytr))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=inner_seed).split(Xtr, ytr):
            oof[b] = fitfun(Xtr.iloc[a] if hasattr(Xtr, 'iloc') else Xtr[a], ytr[a], Xtr.iloc[b] if hasattr(Xtr, 'iloc') else Xtr[b])
        thr = youden(ytr, oof); LAST_INNER[0] = roc_auc_score(ytr, oof)
    return p, thr


LAST_INNER = [np.nan]  # inner-CV AUROC on the training set of the last fit_predict call (used for nested selection)


def task_subjects(S, task):
    a, b = task.split('_')  # e.g. 'PD_DD' -> positive class PD
    m = S.group.isin([a, b]); return S.index[m], (S.group[m] == a).astype(int).values


def run_cv(fitfun, X, S, task, folds, need_thr=True, tag=''):
    """folds: list of repeats, each a list of test-id lists. Returns long DataFrame of OOF predictions."""
    ids, y = task_subjects(S, task); X = X.loc[ids]; yser = pd.Series(y, index=ids); rows = []
    for r, rep in enumerate(folds):
        for k, te_all in enumerate(rep):
            EXCLUDE.clear(); EXCLUDE.update(te_all)  # subjects of the outer test fold (any group): never used for fitting
            te = [i for i in te_all if i in yser.index]; tr = [i for i in ids if i not in set(te_all)]
            p, thr = fit_predict(fitfun, X.loc[tr], yser[tr].values, X.loc[te], inner_seed=r * 10 + k, need_thr=need_thr)
            rows += [dict(id=i, rep=r, fold=k, y=int(yser[i]), p=float(pp), thr=float(thr), inner_auc=LAST_INNER[0]) for i, pp in zip(te, p)]
    return pd.DataFrame(rows)


def metrics(P):
    """P: OOF predictions of one method (all repeats). Returns pooled-per-repeat AUROC etc. and per-fold means."""
    out = {}
    rep = []
    for r, g in P.groupby('rep'):
        yhat = (g.p >= g.thr).astype(int); y = g.y
        se = ((yhat == 1) & (y == 1)).sum() / max((y == 1).sum(), 1); sp = ((yhat == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)
        rep.append(dict(auc=roc_auc_score(y, g.p), ap=average_precision_score(y, g.p), ba=(se + sp) / 2, se=se, sp=sp,
                        brier=brier_score_loss(y, g.p)))
    R = pd.DataFrame(rep); out.update({k: R[k].mean() for k in R}); out.update({k + '_sd_rep': R[k].std() for k in ('auc', 'ba')})
    fl = []
    for (r, k), g in P.groupby(['rep', 'fold']):
        yhat = (g.p >= g.thr).astype(int); y = g.y
        se = ((yhat == 1) & (y == 1)).sum() / max((y == 1).sum(), 1); sp = ((yhat == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)
        fl.append(dict(auc=roc_auc_score(y, g.p) if y.nunique() > 1 else np.nan, ba=(se + sp) / 2))
    F = pd.DataFrame(fl); out['auc_fold_mean'] = F.auc.mean(); out['auc_fold_sd'] = F.auc.std(); out['ba_fold_mean'] = F.ba.mean(); out['ba_fold_sd'] = F.ba.std()
    return out


def sk_fit(name, **kw):
    def f(Xtr, ytr, Xte):
        m = make_model(name, **kw); m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1]
    return f

