# -*- coding: utf-8 -*-
"""Fig. 1: study overview - examination, features, diagnostic-spectrum stacking, evaluation design."""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, 'figures'); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7})
C = {'data': '#E8F0FA', 'feat': '#EAF6EC', 'model': '#FFF3E0', 'eval': '#F3E8F7', 'edge': '#4A4A4A'}


def box(ax, x, y, w, h, text, fc, fs=6.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.012', fc=fc, ec=C['edge'], lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal')


def arrow(ax, x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', color=C['edge'], lw=0.9))


fig, ax = plt.subplots(figsize=(8.6, 4.6)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
ax.text(0.01, 0.97, 'A  Data', fontweight='bold', fontsize=9)
box(ax, 0.01, 0.62, 0.22, 0.32, 'PADS (PhysioNet)\n469 participants\nPD 276 · HC 79 · DD 114\n(ET 28, AP 15, MS 11,\nother 60)', C['data'])
box(ax, 0.01, 0.30, 0.22, 0.29, '11-step examination,\nApple Watch on both wrists\n(acc + gyro, 100 Hz):\nrest ×2, posture ×4,\nkinetic ×4, entrainment', C['data'])
box(ax, 0.01, 0.10, 0.22, 0.17, '30-item non-motor\nsymptom questionnaire', C['data'])
ax.text(0.27, 0.97, 'B  Features', fontweight='bold', fontsize=9)
box(ax, 0.27, 0.50, 0.22, 0.44, 'Each recording split into\n3 overlapping half-length\nsegment views\n\nper view, step and wrist\n(more / less affected):\n17 gyroscope features —\nband powers, tremor peak,\nconcentration, entropy,\nregularity, onset, PCA', C['feat'])
box(ax, 0.27, 0.10, 0.22, 0.17, '30 items + sum score', C['feat'])
ax.text(0.53, 0.97, 'C  DSS model', fontweight='bold', fontsize=9)
box(ax, 0.53, 0.50, 0.24, 0.44, 'Motor expert:\nmultinomial LightGBM over the\nwhole diagnostic spectrum\n(PD, HC, ET, AP, MS, other)\ntrained on every non-test\nparticipant and all 3 views\n\nscore = P(PD) /\n(P(PD) + P(task negatives))', C['model'])
box(ax, 0.53, 0.10, 0.24, 0.17, 'Questionnaire expert:\nL2 logistic regression', C['model'])
box(ax, 0.81, 0.32, 0.18, 0.22, 'Fusion of expert\nlogits (stacking)\n→ P(PD)\nthreshold: Youden J\n(training data only)', C['model'])
ax.text(0.81, 0.97, 'D  Evaluation', fontweight='bold', fontsize=9)
box(ax, 0.81, 0.62, 0.18, 0.32, 'Development 75 %\n(dev-CV, 3×5)\nLockbox 25 %\n(once, after freeze)\nE-CV: 10×5 on all\n469, identical folds\nfor all methods', C['eval'])
box(ax, 0.81, 0.08, 0.18, 0.20, 'Tasks: PD vs DD\n(differential diagnosis)\nPD vs HC (detection)', C['eval'])
for y in (0.78, 0.45): arrow(ax, 0.23, y, 0.27, min(max(y, 0.55), 0.85))
arrow(ax, 0.23, 0.185, 0.27, 0.185); arrow(ax, 0.49, 0.72, 0.53, 0.72); arrow(ax, 0.49, 0.185, 0.53, 0.185)
arrow(ax, 0.77, 0.62, 0.81, 0.47); arrow(ax, 0.77, 0.20, 0.81, 0.38)
fig.savefig(os.path.join(FIG, 'fig1_overview.png'), dpi=300, bbox_inches='tight'); print('ok')
