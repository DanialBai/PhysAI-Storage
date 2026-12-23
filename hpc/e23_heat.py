"""Retrospective annual repeatability check. WORLD_SPEC section 28."""
from pathlib import Path
import json
import sys

import numpy as np


def compare(v, neighbours_only, rng):
    errors = []
    pairs = 0
    for i, series in enumerate(v):
        diffs = []
        for a, past in enumerate(series[:-1]):
            others = np.delete(v[:, a], i)
            others = others[np.isfinite(others)]
            if not np.isfinite(past) or len(others) < 3:
                continue
            peer = np.median(others)
            for target in series[a+1:a+2 if neighbours_only else None]:
                if np.isfinite(target):
                    diffs.append(abs(np.array([past, peer, (peer + past)/2]) - target))
        if diffs:
            pairs += len(diffs)
            errors.append(np.mean(diffs, axis=0))
    e = np.asarray(errors)
    out = dict(homes=len(e), pairs=pairs)
    if not len(e):
        return out
    idx = rng.integers(len(e), size=(2000, len(e)))
    for j, key in enumerate(['own', 'kin', 'mix']):
        d = e[:, j] - e[:, 0]
        out[key] = dict(mean=float(e[:, j].mean()), median=float(np.median(e[:, j])),
                        minus_own=float(d.mean()), ci=np.percentile(d[idx].mean(axis=1), [2.5, 97.5]).tolist(),
                        better=int(sum(d < 0)), worse=int(sum(d > 0)))
    return out


def run(path, target):
    rng = np.random.default_rng(20261221)
    res = {}
    with np.load(path) as r:
        mask, heat = r['idle_on'], r['heating_kwh'].astype(float)
    assert mask.shape == heat.shape == (81, 3, 365) and np.isfinite(heat[mask]).all()
    for threshold in [5, 2]:
        annual = np.full(heat.shape[:2], np.nan)
        for i, y in zip(*np.where(mask.sum(axis=2) >= threshold)):
            annual[i,y] = np.median(heat[i, y, mask[i,y]])
        res[f'adjacent_{threshold}'] = compare(annual, True, rng)
        if threshold == 5:
            res['all_5'] = compare(annual, False, rng)
    with target.open('x') as f:
        json.dump(res, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(res))


if __name__ == '__main__':
    if sys.argv[1] == '--self-test':
        x = np.repeat(np.arange(6.)[:,None], 3, axis=1)
        x[0,1] = np.nan
        a, b = [compare(x, k, np.random.default_rng(0)) for k in (True, False)]
        assert a['pairs'] == 10 and a['homes'] == 5 and a['kin']['worse'] == 5
        assert b['homes'] == 6 and b['pairs'] == 16 and b['own']['mean'] == 0
        print('E23 self-test passed')
    else:
        run(Path(sys.argv[1]), Path(sys.argv[2]))
