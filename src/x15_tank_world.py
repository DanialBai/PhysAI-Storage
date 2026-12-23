#!/usr/bin/env python3
"""X15 --- the thermal world, version 3.1: one correction to version 3.0.

WHAT WAS WRONG IN 3.0
    A home's first tank leaks its size's limit times a factor that is the
    home's own. Where the record measures the home's standing loss (three or
    more idle nights with the heater on, 45 homes) the factor is that
    measurement. Elsewhere 3.0 stood in the 5th percentile of the home's
    ordinary heating days. That stand-in agrees with the measurement where both
    exist (median ratio 1.03), but it was calibrated on homes that do go away.
    A household that is always home has no day without a draw, so its lowest
    days still contain one, and the stand-in overstates its leak: the 25 homes
    that never show an idle night came out with a median factor of 1.45,
    against 1.01 for the measured homes. In 3.0 the homes that cannot read
    their leak were therefore also the homes that leaked most, by our
    construction and for no physical reason, and three quarters of the cost of
    not knowing sat in them.

WHAT 3.1 CHANGES (and nothing else)
    one or two idle nights (11 homes)   the factor is the median of those
                                        nights: a measurement, from fewer nights
    no idle night at all (25 homes)     the factor is drawn from the 45
                                        measured homes' factors, one draw per
                                        home. OURS, by resampling the measured.
    The hot water drawn is exactly as in 3.0, so the model's quotes (x13's jq)
    and everything about restored tanks are unchanged. Only what the first tank
    of those 36 homes really costs to run changes, and what an idle night reads
    in the 11.

    The split of the heater's energy into draw and leak for those homes still
    uses 3.0's stand-in, so their draw is probably understated by something
    like a sixth. That sets the scale of their bills, not any decision here.

LABELS
    `--labels` reruns the causal controller for every home's first tank and
    writes data/runs/x15_tank/labels.npz: x13's labels with jf and hf replaced.

Run:  conda run --no-capture-output -n fleet python src/x15_tank_world.py            # the cohort
      conda run --no-capture-output -n fleet python src/x15_tank_world.py --labels --jobs 12
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from x05_world import T_YEARS
from x12_tank_world import ELEMENT_KW, RATED_LOSS, SIZES, TankWorld, capacity_kwh
from xcommon import DERIVED, RUNS

RUN = "x15_tank"
OUT = RUNS / RUN
A = T_YEARS


class TankWorld31(TankWorld):
    """Version 3.1: the first tank's factor where the record does not measure it."""

    def __init__(self):
        super().__init__()
        R = np.load(DERIVED / "tank_record.npz", allow_pickle=False)
        heat = R["heating_kwh"].astype(float)
        n_on = self.idle_on.sum(axis=(1, 2))
        self.few = ~self.measured & (n_on > 0)                       # one or two idle nights
        self.never = n_on == 0
        self.factor_30 = self.factor.copy()
        donors = np.sort(self.factor[self.measured])
        loss = self.loss_record.copy()                               # kWh a day, the tank the home starts with
        for a in np.where(self.few)[0]:
            loss[a] = float(np.median(heat[a][self.idle_on[a]]))
        for a in np.where(self.never)[0]:
            rng = np.random.default_rng([20261113, int(self.customers[a]), 31])
            loss[a] = float(donors[int(rng.integers(len(donors)))]) * self.rated0[a]
        self.loss_tank = loss
        self.factor = loss / self.rated0
        # an idle night reads the true leak times the ratio the real night bore to the home's own measure
        self.reading = np.where(self.idle_on, heat / loss[:, None, None], np.nan)


def first_tanks(T, a):
    s0 = int(T.size0[a])
    return (np.full(A, capacity_kwh(s0)), np.full(A, ELEMENT_KW[s0]),
            np.array([T.loss(a, s0, age, first=True) for age in range(A)]))


def run_home(a):
    from x13_tank_labels import simulate
    T = TankWorld31()
    E, P, L = first_tanks(T, a)
    net = np.stack([T.net(a, t) for t in range(T_YEARS)])
    srv = np.stack([T.service(a, t) for t in range(T_YEARS)])
    bill, heat = simulate(net, srv, E, P, L, T.p_imp, T.p_exp)
    return a, bill, heat


def labels(jobs):
    from joblib import Parallel, delayed
    t0 = time.perf_counter()
    T = TankWorld31()
    V = np.load(RUNS / "x13_tank" / "labels.npz", allow_pickle=False)
    V = {k: V[k] for k in V.files}
    assert np.array_equal(V["tank_index"], np.arange(T.n))
    res = Parallel(n_jobs=jobs, backend="loky")(delayed(run_home)(a) for a in range(T.n))
    jf = np.stack([r[1] for r in sorted(res)])
    hf = np.stack([r[2] for r in sorted(res)])
    # homes whose factor did not change must come back exactly as x13 left them
    same = np.isclose(T.factor, T.factor_30)
    old = V["jf"]
    worst = float(np.abs(jf[same] - old[same]).max())
    moved = float(np.median(np.abs(jf[~same] - old[~same]))) if (~same).any() else 0.0
    V.update(jf=jf, hf=hf, factor=T.factor, factor_30=T.factor_30, measured=T.measured, few=T.few, never=T.never)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "labels.npz", **V)
    q = lambda v: dict(mean=float(np.mean(v)), p25=float(np.percentile(v, 25)), median=float(np.median(v)),
                       p75=float(np.percentile(v, 75)))
    summary = dict(run=RUN, world="3.1", homes=int(T.n), seconds=time.perf_counter() - t0,
                   homes_measured=int(T.measured.sum()), homes_few_nights=int(T.few.sum()), homes_never=int(T.never.sum()),
                   factor=dict(measured=q(T.factor[T.measured]), few_nights=q(T.factor[T.few]), never=q(T.factor[T.never]),
                               all=q(T.factor), reserved=q(T.factor[T.reserved]), pool=q(T.factor[~T.reserved])),
                   factor_in_3_0=dict(few_nights=q(T.factor_30[T.few]), never=q(T.factor_30[T.never]), all=q(T.factor_30)),
                   unchanged_homes=int(same.sum()), worst_difference_in_unchanged_homes=worst,
                   changed_homes=int((~same).sum()), median_change_in_their_yearly_bill=moved)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"[x15] homes whose factor did not change: {int(same.sum())}; worst difference from x13 there: {worst:.2e}")
    return 0 if worst < 1e-9 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", action="store_true", help="rerun the controller for the first tanks and write the labels")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    if a.labels:
        return labels(a.jobs)
    T = TankWorld31()
    q = lambda v: "  ".join(f"{x:6.2f}" for x in (np.mean(v), *np.percentile(v, [25, 50, 75])))
    print(f"homes {T.n}: factor measured from three or more idle nights {int(T.measured.sum())}, from one or two {int(T.few.sum())}, "
          f"drawn {int(T.never.sum())}")
    print("factor                     mean     p25  median     p75")
    for name, m in (("measured", T.measured), ("one or two nights", T.few), ("drawn (never away)", T.never),
                    ("all homes", np.ones(T.n, bool)), ("reserved", T.reserved), ("pool", ~T.reserved)):
        print(f"   {name:<20} {q(T.factor[m])}     (in 3.0: {q(T.factor_30[m])})")
    r = T.reading
    print(f"idle readings {int(np.isfinite(r).sum())}; ratio to the home's own leak, median {np.nanmedian(r):.3f} "
          f"(p10 {np.nanpercentile(r, 10):.2f}, p90 {np.nanpercentile(r, 90):.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
