"""Registry of methods: name -> (fitfun, feature matrix). Proposed-method variants (development) and comparators."""
import os
import numpy as np, pandas as pd
from pd_lib import build_matrix, sk_fit, nms_cols, PROC, StratifiedKFold
import pd_baselines as B


def avg_stack(blocks, base, seed=0):
    """Post-hoc variant: equal-weight average of the experts' standardised logits (no learned meta-weights)."""
    def f(Xtr, ytr, Xte):
        Ztr, Zte = [], []
        for cols, fb in zip(blocks, base):
            oof = np.zeros(len(ytr))
            for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, ytr):
                oof[b] = fb(Xtr[cols].iloc[a], ytr[a], Xtr[cols].iloc[b])
            Ztr.append(oof); Zte.append(fb(Xtr[cols], ytr, Xte[cols]))
        lg = lambda z: np.log(np.clip(z, 1e-4, 1 - 1e-4) / (1 - np.clip(z, 1e-4, 1 - 1e-4)))
        Ztr = lg(np.column_stack(Ztr)); Zte = lg(np.column_stack(Zte)); mu = Ztr.mean(0); sd = Ztr.std(0) + 1e-9
        s = lambda Z: 1 / (1 + np.exp(-((Z - mu) / sd).mean(1)))
        return s(Zte), s(Ztr)
    return f


def block_stack(blocks, base, seed=0, meta_C=1.0):
    """Per-block base models (fitfun per block), LR meta-learner on inner OOF predictions; returns (p_te, oof_meta)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    def f(Xtr, ytr, Xte):
        Ztr, Zte = [], []
        for cols, fb in zip(blocks, base):
            oof = np.zeros(len(ytr))
            for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, ytr):
                oof[b] = fb(Xtr[cols].iloc[a], ytr[a], Xtr[cols].iloc[b])
            Ztr.append(oof); Zte.append(fb(Xtr[cols], ytr, Xte[cols]))
        lg = lambda z: np.log(np.clip(z, 1e-4, 1 - 1e-4) / (1 - np.clip(z, 1e-4, 1 - 1e-4)))
        Ztr = lg(np.column_stack(Ztr)); Zte = lg(np.column_stack(Zte))
        m = LogisticRegression(C=meta_C, class_weight='balanced').fit(Ztr, ytr)
        oofm = cross_val_predict(LogisticRegression(C=meta_C, class_weight='balanced'), Ztr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=seed + 1), method='predict_proba')[:, 1]
        return m.predict_proba(Zte)[:, 1], oofm
    return f


def base_model(base, C=0.05, kw=None):
    kw = kw or {}
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    if base == 'lgbm':
        import lightgbm as lgb
        p = dict(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=5, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.3, reg_lambda=1.0, verbose=-1, n_jobs=4, random_state=0, class_weight='balanced'); p.update(kw)
        return lgb.LGBMClassifier(**p)
    if base in ('et', 'rf'):
        from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
        cls = ExtraTreesClassifier if base == 'et' else RandomForestClassifier
        p = dict(n_estimators=1000, max_features=kw.get('max_features', 'sqrt'), min_samples_leaf=kw.get('min_samples_leaf', 2),
                 class_weight='balanced_subsample', n_jobs=6, random_state=0)
        return make_pipeline(SimpleImputer(strategy='median'), cls(**p))
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight='balanced'))


def mc_fit(cond, base='lgbm', C=0.05, min_n=8, **kw):
    """Differential-aware decomposition: train a multinomial model over the diagnostic subclasses present in the training
    data (PD and each DD subtype; subtypes with < min_n training subjects merged into 'Other'), return P(PD)."""
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    def f(Xtr, ytr, Xte):
        lab = cond.loc[Xtr.index].values.copy(); vc = pd.Series(lab).value_counts()
        for c in vc.index:
            if vc[c] < min_n: lab[lab == c] = 'Other Movement Disorders'
        m = base_model(base, C, kw)
        m.fit(Xtr, lab); cls = list(m.classes_); pos = [c for c in cls if c in ("Parkinson's",)][0]
        return m.predict_proba(Xte)[:, cls.index(pos)]
    return f


def spectrum_fit(mats, cond, use_all=True, base='lgbm', min_n=8, C=0.005, **kw):
    """Diagnostic-spectrum model: one multinomial model over all diagnostic classes (PD, HC, each DD subtype) trained on
    every non-test participant (use_all) and, optionally, on several segment views per participant (len(mats) > 1).
    Task score = P(PD) / (P(PD) + P(negative classes of the task))."""
    import pd_lib
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    def f(Xtr, ytr, Xte):
        tr = list(Xtr.index); te = set(Xte.index)
        if use_all: tr += [i for i in mats[0].index if i not in pd_lib.EXCLUDE and i not in te and i not in set(Xtr.index)]
        lab = cond.loc[tr].values.copy(); vc = pd.Series(lab).value_counts()
        for c in vc.index:
            if vc[c] < min_n: lab[lab == c] = 'Other Movement Disorders'
        neg = set(lab[:len(Xtr)][ytr == 0])
        Xa = pd.concat([m.loc[tr] for m in mats]); la = np.tile(lab, len(mats))
        m = base_model(base, C, kw)
        m.fit(Xa.values, la); cls = list(m.classes_)
        P = np.mean([m.predict_proba(mm.loc[list(Xte.index)].values) for mm in mats], 0)
        ppd = P[:, cls.index("Parkinson's")]; pneg = P[:, [cls.index(c) for c in cls if c in neg]].sum(1)
        return ppd / (ppd + pneg + 1e-12)
    return f


ALIASES = {
    'dss': 'mx_spvwG.nms',              # FROZEN proposed method (protocol A1)
    'dss_motion': 'mx_spvwG',           # motion only
    'dss_ew': 'mx_spvwG.nms.avg',       # POST-HOC (A4): equal-weight fusion of expert logits
    'dss_demo': 'mx_spvwG.nms.demo',    # secondary: + age and sex
    'abl_noall': 'mx_spvwGl.nms',       # without all-class training
    'abl_noviews': 'mx_spG.nms',        # without segment views
    'abl_binary': 'mx_recG.nms',        # binary motor model (neither)
    'abl_accgyr': 'mx_spvw.nms',        # accelerometer + gyroscope
    'abl_round1': 'mx_rec.nms',         # round-1 stack (all features, binary LightGBM)
}


def get(name, S):
    import pd_lib
    pd_lib.THRRULE[0] = 'eer' if name.endswith('#eer') else 'youden'
    name = ALIASES.get(name.split('#')[0], name.split('#')[0])
    pd_lib.FEATVER[0] = '_v2' if name.endswith('@v2') else ''
    name = name.split('@')[0]
    if name.startswith('a6_'):  # protocol amendment A6 candidates
        import pd_a6; return pd_a6.get(name, S)
    nq = nms_cols(S) + ['nms_sum']
    # ---- proposed-method development variants ----
    if name == 'rec_lgbm':
        return sk_fit('lgbm'), build_matrix(dict(side='MALA', contrast=False, asym=False, coh=False, nms=False), S)
    if name == 'recLR_lgbm':
        return sk_fit('lgbm'), build_matrix(dict(side='LR', contrast=False, asym=False, coh=False, nms=False), S)
    if name == 'exam_lgbm':
        return sk_fit('lgbm'), build_matrix(dict(side='MALA', contrast=True, asym=True, coh=True, nms=False), S)
    if name == 'examonly_lgbm':
        return sk_fit('lgbm'), build_matrix(dict(rec=False, contrast=True, asym=True, coh=True, nms=False), S)
    if name == 'nms_lr':
        return sk_fit('lr', C=0.1), build_matrix(dict(rec=False, contrast=False, asym=False, coh=False, nms=True), S)
    if name == 'exam_nms_lgbm':
        return sk_fit('lgbm'), build_matrix(dict(side='MALA', contrast=True, asym=True, coh=True, nms=True), S)
    if name == 'exam_nms_stack':
        X = build_matrix(dict(side='MALA', contrast=True, asym=True, coh=True, nms=True), S)
        mot = [c for c in X.columns if not c.startswith('nms_')]
        return block_stack([mot, nq], [sk_fit('lgbm'), sk_fit('lr', C=0.1)]), X
    if name == 'rec_nms_stack':
        X = build_matrix(dict(side='MALA', contrast=False, asym=False, coh=False, nms=True), S)
        mot = [c for c in X.columns if not c.startswith('nms_')]
        return block_stack([mot, nq], [sk_fit('lgbm'), sk_fit('lr', C=0.1)]), X
    full = dict(side='MALA', contrast=True, asym=True, coh=True, nms=True, groups=True)
    if name in ('grp_lgbm', 'grp_lr', 'rec_lr', 'asym_lr', 'con_lr', 'nms_lgbm'):
        X = build_matrix(full, S)
        sel = {'grp_lgbm': 'grp|', 'grp_lr': 'grp|', 'rec_lr': None, 'asym_lr': 'asym|', 'con_lr': 'con|', 'nms_lgbm': 'nms_'}[name]
        cols = [c for c in X.columns if (c.startswith(sel) if sel else c.count('|') == 3 and not c.startswith(('grp', 'con', 'asym', 'coh')))]
        mdl = sk_fit('lgbm') if name.endswith('lgbm') else sk_fit('lr', C=0.01)
        return (lambda Xtr, ytr, Xte: mdl(Xtr[cols], ytr, Xte[cols])), X
    if name.startswith('mx_'):
        # multi-expert stacking; name encodes experts, e.g. mx_rec.bp.grp.nms
        X = build_matrix(full, S)
        Bp = pd.read_parquet(os.path.join(PROC, 'bandpower_features.parquet')).loc[S.index].add_prefix('bp|')
        X = pd.concat([X, Bp], axis=1)
        X['age'] = S['age'].astype(float); X['male'] = (S['gender'] == 'male').astype(float)
        is_rec = lambda c: c.count('|') == 3 and not c.startswith(('grp', 'con', 'asym', 'coh', 'bp'))
        E = {'rec': ([c for c in X.columns if is_rec(c)], sk_fit('lgbm')),
             'recl': ([c for c in X.columns if is_rec(c)], sk_fit('lr', C=0.005)),
             'bp': ([c for c in X.columns if c.startswith('bp|')], sk_fit('lr', C=0.05)),
             'grp': ([c for c in X.columns if c.startswith('grp|')], sk_fit('lr', C=0.01)),
             'grpg': ([c for c in X.columns if c.startswith('grp|')], sk_fit('lgbm')),
             'con': ([c for c in X.columns if c.startswith(('con|', 'asym|', 'coh|'))], sk_fit('lr', C=0.01)),
             'cong': ([c for c in X.columns if c.startswith(('con|', 'asym|', 'coh|'))], sk_fit('lgbm')),
             'nms': (nq, sk_fit('lr', C=0.1)), 'nms03': (nq, sk_fit('lr', C=0.03)), 'nms3': (nq, sk_fit('lr', C=0.3)),
             'nmsi': (nms_cols(S), sk_fit('lr', C=0.1)), 'demo': (['age', 'male'], sk_fit('lr', C=1.0)), 'nmsg': (nq, sk_fit('lgbm', colsample_bytree=0.8)),
             'mcrec': ([c for c in X.columns if is_rec(c)], mc_fit(S['condition'])),
             'mcrecl': ([c for c in X.columns if is_rec(c)], mc_fit(S['condition'], base='lr', C=0.005)),
             'mcgrp': ([c for c in X.columns if c.startswith('grp|')], mc_fit(S['condition'], base='lr', C=0.01)),
             'mcnms': (nq, mc_fit(S['condition'], base='lr', C=0.1))}
        from pd_lib import view_matrices
        rec_cols = [c for c in X.columns if is_rec(c)]
        if any(k.startswith(('sp', 'vw', 'recG')) for k in name[3:].split('.')):
            V = view_matrices(S)
            E['sprec'] = (rec_cols, spectrum_fit([X[rec_cols]], S['condition']))          # all groups, full recordings
            E['vwrec'] = (rec_cols, spectrum_fit(V, S['condition'], use_all=False))      # task groups only, 3 views
            E['spvw'] = (rec_cols, spectrum_fit(V, S['condition']))                       # all groups + 3 views
            E['spvwf'] = (rec_cols, spectrum_fit(V + [X[rec_cols]], S['condition']))      # all groups + 3 views + full
            E['spnms'] = (nq, spectrum_fit([X[nq]], S['condition'], base='lr', C=0.1))
            sps = [spectrum_fit(V, S['condition'], random_state=s) for s in range(3)]
            E['spvwB'] = (rec_cols, lambda Xtr, ytr, Xte: np.mean([f(Xtr, ytr, Xte) for f in sps], 0))
            E['spvwG'] = ([c for c in rec_cols if '|gyr|' in c], spectrum_fit([v[[c for c in rec_cols if '|gyr|' in c]] for v in V], S['condition']))
            gcols = [c for c in rec_cols if '|gyr|' in c]; VG = [v[gcols] for v in V]
            spg = [spectrum_fit(VG, S['condition'], random_state=s) for s in range(3)]
            E['spvwGB'] = (gcols, lambda Xtr, ytr, Xte: np.mean([f(Xtr, ytr, Xte) for f in spg], 0))
            E['spvwGl'] = (gcols, spectrum_fit(VG, S['condition'], use_all=False))  # ablation: task classes only
            E['spG'] = (gcols, spectrum_fit([X[gcols]], S['condition']))           # ablation: no views
            E['recG'] = (gcols, sk_fit('lgbm'))                                       # ablation: binary, no views
            E['spvwE'] =(rec_cols, spectrum_fit(V, S['condition'], base='et'))
        cond = S['condition']
        E['mcet'] = (rec_cols, mc_fit(cond, base='et')); E['mcrf'] = (rec_cols, mc_fit(cond, base='rf'))
        E['mcet3'] = (rec_cols, mc_fit(cond, base='et', min_samples_leaf=3, max_features=0.1))
        E['mcslow'] = (rec_cols, mc_fit(cond, n_estimators=800, learning_rate=0.01, num_leaves=4, colsample_bytree=0.2))
        E['mcfast'] = (rec_cols, mc_fit(cond, n_estimators=150, learning_rate=0.05, num_leaves=15, colsample_bytree=0.5))
        E['mcxt'] = (rec_cols, mc_fit(cond, extra_trees=True, n_estimators=600))
        E['ret'] = (rec_cols, (lambda Xtr, ytr, Xte, m=None: base_model('et').fit(Xtr, ytr).predict_proba(Xte)[:, 1]))
        from pd_lib import exam_scores
        Ex = exam_scores(S); X = pd.concat([X, Ex], axis=1)
        E['exam'] = (list(Ex.columns), sk_fit('lr', C=0.1)); E['examg'] = (list(Ex.columns), sk_fit('lgbm', colsample_bytree=0.8))
        E['mcexam'] = (list(Ex.columns), mc_fit(cond, base='lr', C=0.1))
        import pd_psd
        Pf = pd_psd.psd_frame(S); X = pd.concat([X, Pf], axis=1)
        E['mcpsd'] = (list(Pf.columns), mc_fit(cond, colsample_bytree=0.2))
        E['spec'] = (nq, pd_psd.specnet_fit(cond))
        def bag(fs):
            return lambda Xtr, ytr, Xte: np.mean([fb(Xtr, ytr, Xte) for fb in fs], 0)
        E['mcrecB'] = (rec_cols, bag([mc_fit(cond, random_state=s) for s in range(5)]))
        from pd_lib import CFEATS
        E['mcrecMA'] = ([c for c in rec_cols if '|MA|' in c], mc_fit(cond))
        E['mcrecG'] = ([c for c in rec_cols if '|gyr|' in c], mc_fit(cond))
        E['mcrecA'] = ([c for c in rec_cols if '|acc|' in c], mc_fit(cond))
        E['mcrecC'] = ([c for c in rec_cols if c.split('|')[3] in CFEATS], mc_fit(cond))
        E['mcrecF'] = ([c for c in rec_cols if c.split('|')[3] in ('lp_b1', 'lp_b2', 'lp_b3', 'lp_b4', 'lp_b5', 'lrms', 'conc', 'fpk', 'sent', 'ljerk')], mc_fit(cond))
        import pd_rocket
        E['rocket'] = (nq, pd_rocket.rocket_fit())  # columns unused: the expert reads its own arrays by subject id
        from pd_lib import TASKS
        for t in TASKS: E['t' + t] = ([c for c in X.columns if is_rec(c) and c.startswith(t + '|')], sk_fit('lr', C=0.02))
        keys = name[3:].split('.')
        if 'tasks' in keys: keys = [k for k in keys if k != 'tasks'] + ['t' + t for t in TASKS]
        if 'avg' in keys:
            keys = [k for k in keys if k != 'avg']; return avg_stack([E[k][0] for k in keys], [E[k][1] for k in keys]), X
        return block_stack([E[k][0] for k in keys], [E[k][1] for k in keys]), X
    # ---- comparators ----
    if name == 'varghese_watch':
        V = pd.read_parquet(os.path.join(PROC, 'varghese_features.parquet')).loc[S.index]
        return B.stack_fit([list(V.columns)], [[B.svm_fit(), B.catboost_fit(iters=300), B.mlp_fit()]]), V
    if name == 'varghese_full':
        V = pd.read_parquet(os.path.join(PROC, 'varghese_features.parquet')).loc[S.index]
        X = pd.concat([V, S[nms_cols(S)].astype(float)], axis=1)
        return B.stack_fit([list(V.columns), nms_cols(S)], [[B.svm_fit(), B.catboost_fit(iters=300), B.mlp_fit()], [B.catboost_fit(iters=300)]]), X
    if name == 'bandpower_nms_lr':
        Bp = pd.read_parquet(os.path.join(PROC, 'bandpower_features.parquet')).loc[S.index]
        return sk_fit('lr', C=0.05), pd.concat([Bp, S[nms_cols(S)].astype(float)], axis=1)
    if name == 'bandpower_lr':
        Bp = pd.read_parquet(os.path.join(PROC, 'bandpower_features.parquet')).loc[S.index]
        return sk_fit('lr', C=0.05), Bp
    raise KeyError(name)
