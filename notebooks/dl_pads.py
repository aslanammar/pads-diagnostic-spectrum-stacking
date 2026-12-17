"""Download PADS v1.0.0 from the PhysioNet open-data S3 mirror (same files as physionet.org/files/...), verify SHA256.
Skips scripts/ and the preprocessed movement binaries (we preprocess from the raw time series ourselves)."""
import hashlib, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = 'https://physionet-open.s3.amazonaws.com/parkinsons-disease-smartwatch/1.0.0/'
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'raw')
sums = [l.split(maxsplit=1) for l in open(os.path.join(ROOT, 'SHA256SUMS.txt'), encoding='utf-8').read().splitlines() if l.strip()]
todo = [(h, f.strip()) for h, f in sums if not f.startswith('scripts/') and not f.startswith('preprocessed/movement/')]
print(len(todo), 'files', flush=True)


def get(item):
    h, f = item
    dst = os.path.join(ROOT, f.replace('/', os.sep))
    if os.path.exists(dst) and hashlib.sha256(open(dst, 'rb').read()).hexdigest() == h: return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for attempt in range(5):
        try:
            data = urllib.request.urlopen(BASE + f, timeout=60).read()
            if hashlib.sha256(data).hexdigest() == h:
                open(dst, 'wb').write(data); return 0
        except Exception as e:
            err = e
    print('FAILED', f, flush=True); return 1


with ThreadPoolExecutor(24) as ex:
    fails = 0
    for i, r in enumerate(ex.map(get, todo)):
        fails += r
        if i % 1000 == 0: print(i, flush=True)
print('done, failures:', fails)
