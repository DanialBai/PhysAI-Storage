#!/usr/bin/env python3
"""X09 --- the operator's quote as a function of usable capacity, on a fine grid.

WHY
    Rules that are told a pack's capacity (a supplied fade curve, a sensor)
    need the quote for a pack of that reduced capacity. Versions 1 and the
    first run of x08 interpolated between the four menu sizes. Saving is
    concave in capacity, so a straight line between sizes 3.5 kWh apart
    under-values a pack that has lost a little: from 7 to 6.5 kWh the line
    overstates the loss by 40% at the median (measured below). Planning over
    the life of a pack compounds that, to the disadvantage of exactly those
    rules. This module removes the approximation by solving the as-new
    programme on a grid of capacities half a kilowatt-hour apart.

    quote[home, year, k] = bill of an as-new pack of capacity GRID[k], with
    power in proportion and as-new efficiency, on that year's profile.

    The four menu sizes are grid points; their bills must equal those of the
    battery world's own labels, which is checked.

Run:  conda run --no-capture-output -n fleet python src/x09_quote_grid.py --jobs 12
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from x05_world import SIZES, T_YEARS, World, as_new  # noqa: E402
from xcommon import RUNS  # noqa: E402

RUN = "x09_quote_grid"
OUT = RUNS / RUN
GRID = np.round(np.arange(1.0, 13.5 + 1e-9, 0.5), 1)        # 1.0 .. 13.5 kWh
_W = _H = None


def setup():
    global _W, _H
    if _W is None:
        from x02_fast import HotDispatch
        _W = World()
        _H = HotDispatch(len(_W.p_imp))
    return _W, _H


def solve_home(i):
    W, hot = setup()
    jg = np.zeros((T_YEARS, len(GRID)))
    t0 = time.perf_counter()
    for t in range(T_YEARS):
        net = W.net(i, t)
        for k, cap in enumerate(GRID):
            jg[t, k] = hot.solve(net, W.p_imp, W.p_exp, as_new(float(cap)))[0]
    return int(i), jg, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    V = np.load(RUNS / "x05_battery" / "labels.npz", allow_pickle=False)
    homes = [int(h) for h in V["home_index"]]
    from joblib import Parallel, delayed
    t0 = time.perf_counter()
    res = Parallel(n_jobs=a.jobs, backend="loky")(delayed(solve_home)(i) for i in homes)
    jg = np.stack([r[1] for r in res])
    assert [r[0] for r in res] == homes
    np.savez_compressed(OUT / "labels.npz", home_index=np.array(homes), jg=jg, grid=GRID)
    # the menu sizes are on the grid: their bills must be the battery world's own
    worst = 0.0
    for si, s in enumerate(SIZES):
        k = int(np.where(np.isclose(GRID, s))[0][0])
        worst = max(worst, float(np.abs(jg[:, :, k] - V["jb"][:, :, si]).max()))
    # how wrong was the straight line between menu sizes?
    save = V["j0"][:, :, None] - jg
    menu = np.concatenate([[0.0], SIZES])
    line = np.stack([np.interp(GRID, menu, np.concatenate([[0.0], V["j0"][h, t] - V["jb"][h, t]]))
                     for h in range(jg.shape[0]) for t in range(T_YEARS)]).reshape(save.shape)
    k665 = int(np.where(np.isclose(GRID, 6.5))[0][0])
    k7 = int(np.where(np.isclose(GRID, 7.0))[0][0])
    true_loss = save[:, :, k7] - save[:, :, k665]
    line_loss = line[:, :, k7] - line[:, :, k665]
    summary = dict(run=RUN, homes=len(homes), grid=[float(g) for g in GRID], solves=int(jg.size),
                   seconds=time.perf_counter() - t0, core_seconds=float(sum(r[2] for r in res)),
                   max_abs_difference_at_menu_sizes=worst,
                   loss_from_7_to_6p5_kwh=dict(exact_median=float(np.median(true_loss)),
                                               straight_line_median=float(np.median(line_loss)),
                                               ratio_median=float(np.median(line_loss / np.maximum(true_loss, 1e-9)))))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0 if worst < 1e-6 else 1


if __name__ == "__main__":
    sys.exit(main())
