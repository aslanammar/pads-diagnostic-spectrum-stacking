# -*- coding: utf-8 -*-
"""Figures 2-6 from outputs/preds and outputs/tables."""
import os, sys, json, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); FIG = os.path.join(HERE, 'figures')
PRED = os.path.join(ROOT, 'outputs', 'preds'); TAB = os.path.join(ROOT, 'outputs', 'tables')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'dss': '#1f4e9c', 'dss_ew': '#6a8fd0', 'varghese_full': '#c0392b', 'bandpower_nms_lr': '#e67e22', 'nms_lr': '#7f8c8d',
       'dss_motion': '#16a085', 'cnn': '#8e44ad', 'attn': '#b39ddb', 'varghese_watch': '#e6a0a0', 'bandpower_lr': '#f5c28c'}
NAME = {'dss': 'DSS (frozen)', 'dss_ew': 'DSS-EW (post hoc)', 'varghese_full': 'Varghese et al. replica (watch + NMS)',
        'varghese_watch': 'Varghese et al. replica (watch)', 'bandpower_nms_lr': 'Band power + NMS LR (NeuroEdge-X M1+M2)',
        'bandpower_lr': 'Band power LR', 'nms_lr': 'NMS LR', 'dss_motion': 'DSS motion only', 'cnn': '1-D CNN (windows)',
        'attn': 'Interleaved attention (windows)'}
TASKN = {'PD_DD': 'PD vs DD', 'PD_HC': 'PD vs HC'}


def avg_scores(setting, m, task):
    f = os.path.join(PRED, f'{setting}_{m}_{task}.csv')
    if not os.path.exists(f): return None
    P = pd.read_csv(f, dtype={'id': str}); return P.groupby('id').agg(y=('y', 'first'), p=('p', 'mean'))


def fig_roc():
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.6))
    for j, task in enumerate(('PD_DD', 'PD_HC')):
        for i, setting in enumerate(('ecv', 'lockbox')):
            ax = axs[i, j]
            for m in ('dss', 'dss_ew', 'varghese_full', 'bandpower_nms_lr', 'nms_lr', 'dss_motion', 'cnn'):
                A = avg_scores(setting, m, task)
                if A is None: continue
                fpr, tpr, _ = roc_curve(A.y, A.p); a = roc_auc_score(A.y, A.p)
                ax.plot(fpr, tpr, color=COL[m], lw=1.8 if m == 'dss' else 1.1, ls='--' if m == 'dss_ew' else '-', label=f'{NAME[m]} {a:.3f}')
            ax.plot([0, 1], [0, 1], color='#bbbbbb', lw=0.6)
            ax.set_title(f"{TASKN[task]} — {'E-CV (repeat-averaged scores)' if setting == 'ecv' else 'lockbox'}", fontsize=8.5)
            ax.set_xlabel('1 − specificity'); ax.set_ylabel('Sensitivity'); ax.legend(fontsize=5.8, loc='lower right', frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig2_roc.png'), dpi=300); plt.close(fig)


def fig_folds():
    """Per-fold AUROC and BA (E-CV) vs published means."""
    pub = {('PD_DD', 'auc'): [('NeuroEdge-X [11]', 0.8274)], ('PD_DD', 'ba'): [('NeuroEdge-X [11]', 0.7503), ('Varghese [8]', 0.7242)],
           ('PD_HC', 'auc'): [('NeuroEdge-X [11]', 0.9704)], ('PD_HC', 'ba'): [('NeuroEdge-X [11]', 0.9101), ('Varghese [8]', 0.9116)]}
    ms = ['dss', 'dss_ew', 'varghese_full', 'bandpower_nms_lr', 'nms_lr', 'dss_motion', 'cnn']
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for j, task in enumerate(('PD_DD', 'PD_HC')):
        for i, met in enumerate(('auc', 'ba')):
            ax = axs[i, j]; data, labs = [], []
            for m in ms:
                f = os.path.join(PRED, f'ecv_{m}_{task}.csv')
                if not os.path.exists(f): continue
                P = pd.read_csv(f); v = []
                for _, g in P.groupby(['rep', 'fold']):
                    if met == 'auc': v.append(roc_auc_score(g.y, g.p))
                    else:
                        yh = g.p >= g.thr; se = (yh & (g.y == 1)).sum() / (g.y == 1).sum(); sp = (~yh & (g.y == 0)).sum() / (g.y == 0).sum(); v.append((se + sp) / 2)
                data.append(v); labs.append(m)
            bp = ax.boxplot(data, orientation='horizontal', widths=0.55, patch_artist=True, showfliers=False)
            for patch, m in zip(bp['boxes'], labs): patch.set_facecolor(COL[m]); patch.set_alpha(0.55)
            ax.set_yticks(range(1, len(labs) + 1)); ax.set_yticklabels([NAME[m] for m in labs], fontsize=6)
            ax.set_ylim(len(labs) + 0.6, -0.4)
            for k, (nm, v) in enumerate(pub[(task, met)]):
                ax.axvline(v, color='k', ls=[':', '--'][k], lw=0.9)
                ax.text(v, -0.25 + 0.45 * k, f' {nm.split(" [")[0]} {v * 100:.1f}', fontsize=5.5, va='center', ha='left' if (k == 0 and v < 0.95) else 'right')
            ax.set_xlabel('Per-fold ' + ('AUROC' if met == 'auc' else 'balanced accuracy')); ax.set_title(TASKN[task], fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig3_folds.png'), dpi=300); plt.close(fig)


def fig_ablation():
    R = pd.read_csv(os.path.join(TAB, 'ecv_metrics.csv'))
    order = [('dss', 'DSS (frozen)'), ('abl_noall', 'without all-class training'), ('abl_noviews', 'without segment views'),
             ('abl_binary', 'binary motor model (neither)'), ('abl_accgyr', 'accelerometer + gyroscope'), ('abl_round1', 'all features, binary (round 1)'),
             ('dss_motion', 'motion only'), ('nms_lr', 'questionnaire only'), ('dss_ew', 'equal-weight fusion (post hoc)'), ('dss_demo', '+ age and sex (secondary)')]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for j, task in enumerate(('PD_DD', 'PD_HC')):
        ax = axs[j]; rows = [(lab, R[(R.method == m) & (R.task == task)]) for m, lab in order]
        rows = [(lab, r.iloc[0]) for lab, r in rows if len(r)]
        y = np.arange(len(rows)); v = [r.auc for _, r in rows]; lo = [r.auc - r.auc_lo for _, r in rows]; hi = [r.auc_hi - r.auc for _, r in rows]
        ax.barh(y, v, xerr=[lo, hi], color=['#1f4e9c'] + ['#9db4dc'] * (len(rows) - 1), error_kw=dict(lw=0.7))
        ax.set_yticks(y); ax.set_yticklabels([l for l, _ in rows], fontsize=6.5); ax.invert_yaxis()
        ax.set_xlim(0.65 if task == 'PD_DD' else 0.85, 1.0); ax.axvline(rows[0][1].auc, color='k', lw=0.6, ls=':')
        ax.set_xlabel('AUROC (E-CV, 95 % CI)'); ax.set_title(TASKN[task], fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig4_ablation.png'), dpi=300); plt.close(fig)


def fig_subtype():
    A = avg_scores('ecv', 'dss', 'PD_DD')
    S = pd.read_csv(os.path.join(ROOT, 'data', 'proc', 'subjects.csv'), dtype={'id': str}).set_index('id')
    A['cond'] = S.loc[A.index, 'condition']; T = pd.read_csv(os.path.join(TAB, 'analysis_subtype.csv'))
    order = ["Parkinson's", 'Essential Tremor', 'Atypical Parkinsonism', 'Multiple Sclerosis', 'Other Movement Disorders']
    fig, ax = plt.subplots(figsize=(4.6, 2.9)); rng = np.random.default_rng(0)
    for k, c in enumerate(order):
        v = A[A.cond == c].p.values; ax.boxplot([v], positions=[k], widths=0.5, showfliers=False)
        ax.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=4, alpha=0.5, color='#1f4e9c' if k == 0 else '#c0392b')
        if k > 0:
            r = T[T.subtype == c].iloc[0]; ax.text(k, 1.03, f'AUROC {r.auc_vs_pd:.2f}', ha='center', fontsize=6)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(["PD\n(n=276)", 'ET\n(n=28)', 'AP\n(n=15)', 'MS\n(n=11)', 'Other MD\n(n=60)'], fontsize=7)
    ax.set_ylabel('DSS score, PD vs DD (E-CV)'); ax.set_ylim(-0.02, 1.1)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig5_subtypes.png'), dpi=300); plt.close(fig)


def fig_importance():
    I = pd.read_csv(os.path.join(TAB, 'analysis_importance.csv')); I = I[I.task == 'PD_DD']
    C = pd.read_csv(os.path.join(TAB, 'analysis_nms_coef.csv'))
    items = {}
    import json as js
    q = js.load(open(os.path.join(ROOT, 'data', 'raw', 'questionnaire', 'questionnaire_response_001.json'), encoding='utf-8'))
    for it in q['item']: items[f"nms_{int(it['link_id']):02d}"] = it['text']
    items['nms_sum'] = 'Sum of 30 items'
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.4), gridspec_kw=dict(width_ratios=[0.8, 0.8, 1.2]))
    FN = {'rel_tr': 'relative tremor power', 'lp_b3': 'power 5–7 Hz', 'lp_b1': 'power 0.5–3 Hz', 'sent': 'spectral entropy', 'lp_b5': 'power 12–20 Hz',
          'lrms': 'RMS 0.5–20 Hz', 'lp_b4': 'power 7–12 Hz', 'acmax': 'tremor regularity', 'conc': 'peak concentration', 'pc1': 'tremor directionality',
          'lp_tr': 'power 3–12 Hz', 'lp_b2': 'power 3–5 Hz', 'harm': 'harmonic ratio', 'env_cv': 'envelope CV', 'fpk': 'peak frequency'}
    TN = {'HoldWeight': 'hold 1-kg weight', 'RelaxedTask': 'rest + serial 7s', 'TouchNose': 'finger-to-nose', 'PointFinger': 'point finger',
          'StretchHold': 'lift & extend arms', 'Relaxed': 'rest, eyes closed', 'Entrainment': 'entrainment', 'DrinkGlas': 'drink from glass',
          'TouchIndex': 'index fingers together', 'CrossArms': 'cross arms', 'LiftHold': 'hold arms lifted'}
    t = I.groupby('task_name').gain.sum().sort_values(); axs[0].barh([TN.get(k, k) for k in t.index], t.values, color='#1f4e9c'); axs[0].set_title('Motor expert: by step', fontsize=8)
    f = I.groupby('feature').gain.sum().sort_values().tail(10); axs[1].barh([FN.get(k, k) for k in f.index], f.values, color='#16a085'); axs[1].set_title('Motor expert: by feature', fontsize=8)
    for ax in axs[:2]: ax.tick_params(labelsize=6); ax.set_xlabel('share of total gain', fontsize=7)
    for task, col, off in (('PD_DD', '#c0392b', -0.2), ('PD_HC', '#7f8c8d', 0.2)):
        c = C[C.task == task].set_index('item').coef
        if task == 'PD_DD': top = c.abs().sort_values().tail(10).index
        axs[2].barh(np.arange(len(top)) + off, c.loc[top].values, height=0.4, color=col, label=TASKN[task])
    short = lambda s: (s[:44] + '…') if len(s) > 45 else s
    axs[2].set_yticks(np.arange(len(top))); axs[2].set_yticklabels([short(items[i]) for i in top], fontsize=5.2)
    axs[2].axvline(0, color='k', lw=0.5); axs[2].set_title('Questionnaire expert', fontsize=8); axs[2].legend(fontsize=6, frameon=False, loc='lower right')
    axs[2].set_xlabel('coefficient (positive favours PD)', fontsize=7)
    axs[2].tick_params(axis='x', labelsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig6_importance.png'), dpi=300); plt.close(fig)


def fig_calibration():
    C = pd.read_csv(os.path.join(TAB, 'analysis_calibration.csv'))
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for task, col in (('PD_DD', '#c0392b'), ('PD_HC', '#1f4e9c')):
        c = C[C.task == task]; ax.plot(c.mean_pred, c.obs, 'o-', color=col, ms=3, label=TASKN[task])
    ax.plot([0, 1], [0, 1], color='#999999', lw=0.6, ls='--'); ax.set_xlabel('Mean predicted probability (decile)'); ax.set_ylabel('Observed fraction PD')
    ax.legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'figS1_calibration.png'), dpi=300); plt.close(fig)


if __name__ == '__main__':
    for fn in (fig_roc, fig_folds, fig_ablation, fig_subtype, fig_importance, fig_calibration):
        try: fn(); print('ok', fn.__name__)
        except Exception as e: print('FAILED', fn.__name__, repr(e))
