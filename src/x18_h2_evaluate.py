#!/usr/bin/env python3
"""X18 (E3c) --- the ladder for a hydrogen unit: the battery's evaluation on another embodiment.

Every rule, the planning, both scores and every summary are x08_evaluate's,
unchanged; the two embodiments are scored by the same code. This module only
puts the hydrogen world's record of a home (x17_h2) into the form x08 reads:

    cap      the rating in kW, which a price is charged on
    state    F[size, age], the share of its as-new round trip a unit keeps
    kind     "efficiency": the operator's quote is read, size by size, against
             the share kept, from the grid x17 solved
    floor    the share below which a unit is not modelled

So here
    base         believes the as-new quote for a unit of any age
    own, fleet, fleet_own, own_level
                 learn the shortfall from settlements, as for the battery
    nom90..60    are told a straight-line loss of round trip: 90%, 80%, 70% or
                 60% of it kept after ten years
    sensor       is told its own unit's round trip today, and holds it constant
    sensor_law   is told the true law of every unit: its round trip at every age
    truth        is told the same and values it by what the controller really
                 gets; it forecasts from the view's profile like every rule
    The unit has one hidden condition, so `sensor_law` is blind to nothing but
    the controller. The battery's `sensor_law` did not see efficiency ageing.

VIEWS     metered, monthly (the default view of a new world), billed, and
          monthly_strict (no rule learns from a year the world lets the
          operator rebuild exactly).
SPLITS    the battery world's reserved split, as the world specifies it
          (run x18_h2_ladder), and three folds (run x18_h2_folds3). Written down
          before either was scored: the analysis uses the folds and the
          monthly view, and reports the reserved split beside them.

WORLDS    version 4.0 (x16, labels x17_h2) by default. `--world 4.1` scores the
          faster-ageing world of x19_h2_world.py with the same rules and
          settings; its runs are x19_h2_ladder and x19_h2_folds3.

Run:  conda run --no-capture-output -n fleet python src/x18_h2_evaluate.py --jobs 12 [--folds 3] [--world 4.1] [--regimes ...] [--run NAME]
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

import x08_evaluate as E
from x16_h2_world import CRF, F_FLOOR, F_GRID, PATTERN, PRICES, REF_PRICE, SIZES, T_YEARS, VERSION, H2World
from xcommon import RUNS

LABELS = "x17_h2"
# version of the world -> (labels, prefix of the run names). Version 4.1 (x19_h2_world) is 4.0 with the
# fuel cell ageing four times as fast: the same sites, menu, grid, prices and site rates, so everything
# this module reads from x16 holds for both.
WORLDS = {"4.0": ("x17_h2", "x18_h2"), "4.1": ("x19_h2", "x19_h2")}
CAP = np.array(SIZES)
FG = np.array(F_GRID)
H2_VIEWS = ("metered", "monthly", "billed", "monthly_strict")


def home_data(L, r, regimes):
    """What x08's rules read of home row r (x08_evaluate.home_data lists the entries)."""
    j0 = L["j0"][r]
    inst = int(L["install"][r])
    survey = max(inst - 1, 0)
    jg = L["jg"][r]                                              # [year, size, share kept]; empty before the survey year
    sq = j0[:, None] - jg[:, :, -1]                              # the as-new quote
    sgrid = j0[:, None, None] - jg
    jc = L["jc"][r]
    tr = j0[:, None, None] - jc
    b0 = int(np.argmax(sq[survey] - REF_PRICE * CRF * CAP))
    view = {}
    for regime in regimes:
        if regime == "metered":
            view[regime] = dict(j0=j0, sq=sq, sgrid=sgrid, tr=tr)
        elif regime == "billed":                                 # every year is the survey year
            hold = lambda x: np.repeat(x[survey][None], T_YEARS, axis=0)
            view[regime] = dict(j0=hold(j0), sq=hold(sq), sgrid=hold(sgrid), tr=hold(tr))
        else:
            src = E.STRICT.get(regime, regime)
            xj0, xjg = L[f"j0_{src}"][r], L[f"jg_{src}"][r]
            view[regime] = dict(j0=xj0, sq=xj0[:, None] - xjg[:, :, -1], sgrid=xj0[:, None, None] - xjg,
                                tr=xj0[:, None, None] - L[f"jc_{src}"][r])
    pat = np.array(PATTERN)
    return dict(row=int(r), inst=inst, survey=survey, j0=j0, jc=jc, state=L["retained"][r], b0=b0, cgrid=FG,
                view=view, replay=pat == pat[survey], kind="efficiency", cap=CAP, crf=CRF, floor=F_FLOOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N homes of each split (for testing)")
    ap.add_argument("--regimes", nargs="+", default=list(H2_VIEWS), choices=H2_VIEWS, help="views to score")
    ap.add_argument("--folds", type=int, default=0,
                    help="0: the reserved homes against the pool, as the world specifies. K > 1: every home is scored "
                         "once, with the homes of the other folds as its pool")
    ap.add_argument("--world", choices=tuple(WORLDS), default=VERSION, help="version of the hydrogen world")
    ap.add_argument("--run", default=None, help="run name; x18_h2_ladder, or x18_h2_foldsK when folded (x19_h2_... for 4.1)")
    a = ap.parse_args()
    regimes = tuple(a.regimes)
    labels, prefix = WORLDS[a.world]
    run = a.run or (f"{prefix}_folds{a.folds}" if a.folds > 1 else f"{prefix}_ladder")
    t0 = time.perf_counter()
    L = np.load(RUNS / labels / "labels.npz", allow_pickle=False)
    L = {k: L[k] for k in L.files}                               # read once, not once per home
    assert str(L["version"]) == a.world, "the labels were made for another version of the world"
    assert np.allclose(L["f_grid"], FG) and np.allclose(L["sizes"], CAP)
    W = H2World()
    assert np.allclose(L["kappa"], W.kappa_h2[L["home_index"]]) and np.array_equal(L["install"], W.install[L["home_index"]])
    ev_i, pool_i = W.split()
    row = {int(hi): k for k, hi in enumerate(L["home_index"])}
    ev = [row[int(i)] for i in ev_i if int(i) in row]
    pool = [row[int(i)] for i in pool_i if int(i) in row]
    splits = E.splits_of([row[int(i)] for i in W.order if int(i) in row], ev, pool, a.folds, a.limit)
    homes = {r: home_data(L, r, regimes) for r in ev + pool}
    out = E.evaluate(homes, splits, regimes, PRICES, a.jobs, legacy=False, tag="x18")
    out.update(world=a.world, embodiment="hydrogen", asset="unit", labels=labels,
               first_size_chosen={f"{s:g}": int(sum(homes[r]["b0"] == k for r in ev + pool)) for k, s in enumerate(SIZES)})
    out["seconds"] = time.perf_counter() - t0
    E.write(out, run, tag="x18")
    return 0


if __name__ == "__main__":
    sys.exit(main())
