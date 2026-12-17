"""Load PADS raw files -> data/proc/signals.npy [N, 11 tasks, 2 wrists, 6 ch, 2048] (float32, NaN-padded),
lengths, subjects.csv (metadata + 30 NMS items), and the lockbox / CV split files (protocol §3–4)."""
import json, os
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RAW = os.path.join(ROOT, 'data', 'raw'); PROC = os.path.join(ROOT, 'data', 'proc'); os.makedirs(PROC, exist_ok=True)
TASKS = ['Relaxed', 'RelaxedTask', 'StretchHold', 'LiftHold', 'HoldWeight', 'PointFinger', 'DrinkGlas', 'CrossArms',
         'TouchIndex', 'TouchNose', 'Entrainment']
WRISTS = ['LeftWrist', 'RightWrist']
L = 2048


def main():
    ids = sorted(f[8:11] for f in os.listdir(os.path.join(RAW, 'patients')) if f.startswith('patient_'))
    rows, X, lens = [], np.full((len(ids), len(TASKS), 2, 6, L), np.nan, np.float32), np.zeros((len(ids), len(TASKS), 2), int)
    for i, sid in enumerate(ids):
        p = json.load(open(os.path.join(RAW, 'patients', f'patient_{sid}.json'), encoding='utf-8'))
        q = json.load(open(os.path.join(RAW, 'questionnaire', f'questionnaire_response_{sid}.json'), encoding='utf-8'))
        r = {k: v for k, v in p.items() if not isinstance(v, (list, dict))}
        r['id'] = sid
        for it in q['item']:
            r[f"nms_{int(it['link_id']):02d}"] = int(bool(it['answer']))
        rows.append(r)
        obs = json.load(open(os.path.join(RAW, 'movement', f'observation_{sid}.json'), encoding='utf-8'))
        for s in obs['session']:
            t = TASKS.index(s['record_name'])
            for rec in s['records']:
                w = WRISTS.index(rec['device_location'])
                a = np.loadtxt(os.path.join(RAW, 'movement', rec['file_name'].replace('/', os.sep)), delimiter=',', dtype=np.float32)
                a = a[:, 1:7]; n = min(len(a), L)
                X[i, t, w, :, :n] = a[:n].T; lens[i, t, w] = n
        if i % 50 == 0: print(i, flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(PROC, 'subjects.csv'), index=False)
    np.save(os.path.join(PROC, 'signals.npy'), X); np.save(os.path.join(PROC, 'lengths.npy'), lens)
    print(S['condition'].value_counts()); print(S.columns.tolist())


def splits():
    S = pd.read_csv(os.path.join(PROC, 'subjects.csv'), dtype={'id': str})
    grp = S['condition'].map(lambda c: 'HC' if c == 'Healthy' else ('PD' if c == "Parkinson's" else 'DD'))
    strat = grp + '_' + S['gender'].astype(str)
    dev, lock = train_test_split(S['id'], test_size=0.25, stratify=strat, random_state=2026)
    sp = {'lockbox': sorted(lock.tolist()), 'dev': sorted(dev.tolist())}
    # dev-CV folds (development only): 3 repeats x 5 folds inside the development set, stratified by group
    D = S[S.id.isin(sp['dev'])].reset_index(drop=True); gd = grp[S.id.isin(sp['dev'])].values
    sp['dev_cv'] = [[D.id[te].tolist() for _, te in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(D, gd)] for r in range(3)]
    # E-CV folds (final evaluation only): 10 repeats x 5 folds on all participants
    sp['ecv'] = [[S.id[te].tolist() for _, te in StratifiedKFold(5, shuffle=True, random_state=r).split(S, grp)] for r in range(10)]
    json.dump(sp, open(os.path.join(PROC, 'splits.json'), 'w'))
    print('lockbox', pd.Series(grp[S.id.isin(sp['lockbox'])]).value_counts().to_dict(), 'dev', pd.Series(gd).value_counts().to_dict())


if __name__ == '__main__':
    import sys
    if 'splits' not in sys.argv: main()
    splits()
