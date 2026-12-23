#!/usr/bin/env python3
"""X16 --- the hydrogen world, version 4.0: everything a hydrogen label depends on.

This module is the executable form of analysis/WORLD_SPEC.md section 8. Changing
anything here changes the labels, so it is frozen once the campaign has run;
later changes need a dated note in the specification and a new run name.

THE ASSET
    An electrolyser, a store of hydrogen and a fuel cell behind the meter:
    electricity in, electricity out, by way of hydrogen. At its port it is the
    battery's four channels and nothing else. It sits elsewhere in that space:
    a round trip of three tenths instead of nine, a store of many hours that
    does not fade, and its hidden condition in the EFFICIENCY channel where the
    battery's is in capacity.

THE SITES
    The battery world's, unchanged: the same 299 homes, load shapes and levels,
    arrays, tariff, replay pattern, installation years and reserved split
    (x05_world.World). Only the asset and its hidden condition differ, so a
    difference between the two ladders is a difference between embodiments.

THE WHOLE EMBODIMENT IS CONSTRUCTED
    No home in the record owns such a unit, and at these efficiencies none
    would at any price a unit is sold for. The world is a stress test of the
    efficiency channel. Nothing here is a statement about the market.

PROVENANCE OF EVERY INGREDIENT
    cited      the as-new efficiency of each stack, and how fast each loses
               efficiency per thousand hours it runs (sources beside the
               constants below and in the specification, section 8.1). The
               fuel cell's rate is a choice inside a cited range a factor of
               ten wide.
    chosen     the menu; the store that goes with each size; that the loss of
               round trip is booked equally to the two stacks (the battery
               world books its round trip the same way), so that a unit's
               condition is one number, F, the share of its as-new round trip
               it retains; the clock (hours a stack runs above a tenth of its
               rating); the floor; the prices swept
    injected   a site-specific ageing rate kappa, log-normal with mean one,
               drawn independently of the battery world's. OURS.

THE HIDDEN CONDITION (a law of age, as the battery's is)
        F(a) = max(F_FLOOR, 1 - kappa * a * (FADE_EL * h_el + FADE_FC * h_fc) / 1e5)
    h_el and h_fc are the hours a year each stack runs, taken from the as-new
    unit under the controller on the home's three metered years at their base
    level. Using the as-new unit's hours avoids a circularity (ageing would
    depend on running that depends on ageing), as the battery world does for
    cycles. The store keeps its capacity and the stacks their ratings.

WHAT VERSION 4.0 LEAVES OUT, ON PURPOSE
    standby draw of the unit; heat recovered from the stacks; loss of hydrogen
    from the store; any fade of the store or of the ratings; a response to
    temperature. Start-stop wear is not separate from the hours.

Run directly to print the cohort and what the hourly model can see of this asset.
"""
from __future__ import annotations

import numpy as np

from x02_dispatch import Storage
from x05_world import CRF, PATTERN, T_YEARS, World  # noqa: F401  (re-exported: the sites are the battery world's)
from xcommon import DEFAULT_TARIFF, TARIFF

VERSION = "4.0"
RUN = "x17_h2"

# ----------------------------------------------------------------- cited (section 8.1 of the specification)
# Each number was read in the source itself, not in a summary of it.
ETA_EL = 0.61            # electricity to hydrogen, lower heating value, whole system, as new.
#                          US DOE, Technical Targets for Proton Exchange Membrane Electrolysis: system energy
#                          efficiency, 2022 status, 55 kWh/kg H2 (61% LHV). IEA, The Future of Hydrogen (2019),
#                          Table 3: 56-60% today. Clean Hydrogen JU SRIA 2021-2027, Table 3: 55 kWh/kg, 2020.
ETA_FC = 0.50            # hydrogen to electricity, net, as new.
#                          Clean Hydrogen JU SRIA 2021-2027, Table 21, stationary PEM fuel cell systems fed with
#                          hydrogen, under 5 kWe, state of the art 2020: 50% LHV at beginning of life.
FADE_EL = 0.25           # per cent of its efficiency an electrolyser stack loses per thousand hours run.
#                          US DOE, same page: average degradation rate, 2022 status, 4.8 mV/kh (0.25%/1,000 h),
#                          continuous operation. JU SRIA Table 3: 0.19%/1,000 h, 2020.
FADE_FC = 0.50           # the same for a fuel-cell stack. CHOSEN INSIDE A CITED RANGE that spans a factor of ten:
#                          0.4%/1,000 h at constant current, steady state (JU SRIA Table 21, 2020); below 2%/1,000 h
#                          with cycling, 2015 status, against a target of 0.3 (US DOE Multi-Year RD&D Plan, section
#                          3.4, Table 3.4.13); 4, 19 and 24 microvolts an hour in three hydrogen-fed home units
#                          with daily starts and stops (KeePEMalive D5.2, Table 1), about 0.6 to 3.4%/1,000 h at
#                          0.7 V a cell (our conversion). Half a per cent is a little above the steady figure and
#                          at the good end of the field units; the world's unit starts and stops every day.

# ----------------------------------------------------------------- chosen
SIZES = (1.0, 1.5, 2.5, 4.0)     # kW: the electrical rating of each stack, and what a price is charged on
STORE_PER_KW = 20.0              # kWh of hydrogen (lower heating value) the store holds per kW
ON = 0.10                        # a stack below a tenth of its rating is idle: it does not age in that hour
F_FLOOR = 0.50                   # below this a unit is not modelled
PRICES = (100, 200, 300, 400, 600, 900)                 # A$ per kW, swept afterwards
REF_PRICE = 300                  # the price at which the first unit is sized
# The menu and the prices were set before any label was solved, from the truth alone (the controller's
# bills and the full-information optimum; no rule was scored). An hourly model values the electrolyser's
# rating and little else: a kWh more of store is worth half a dollar a year and a kW more of fuel cell
# under twenty, so the store and the fuel cell go with the size and are not choices. With a menu from
# half a kW the two smallest entries were the best first buy for 6 homes of 299; with this one three
# entries share the first buys and all four are bought later. The prices are the battery world's
# numbers, per kW instead of per kWh: at them the full-information optimum keeps the first unit in
# about two thirds of decisions at the lowest price and in all of them at the highest, which is the
# battery world's own range (67% to 100%). The label run repeats the check on every home and writes it
# beside the battery world's (decision_profile in data/runs/x17_h2/summary.json).


def _grid():
    """Where the quote is solved: every 0.05 of F from the floor to one, and the two hundredths that
    bracket the kink. The kink is the share below which cycling outside the peak stops paying: a kWh
    of surplus exported earns the feed-in price, and returned through hydrogen off-peak it saves the
    round trip times the off-peak price."""
    t = TARIFF[DEFAULT_TARIFF]
    kink = t["feed_in"] / t["off_peak"] / (ETA_EL * ETA_FC)
    pts = {round(F_FLOOR + 0.05 * k, 2) for k in range(int(round((1.0 - F_FLOOR) / 0.05)) + 1)}
    if F_FLOOR < kink < 1.0:
        lo = float(np.floor(kink * 100) / 100)
        pts |= {round(lo, 2), round(lo + 0.01, 2)}
    return tuple(sorted(pts)), float(kink)


F_GRID, F_KINK = _grid()

# ----------------------------------------------------------------- injected (ours)
KAPPA_SD = 0.30          # site-specific ageing rate, log-normal, mean one; the battery world's spread


def unit(size, F=1.0) -> Storage:
    """A unit of `size` kW that retains the share F of its as-new round trip."""
    r = float(np.sqrt(F))
    return Storage(e_kwh=STORE_PER_KW * size, p_c_kw=float(size), p_d_kw=float(size), eta_c=ETA_EL * r, eta_d=ETA_FC * r)


def retained(kappa, age, h_el, h_fc):
    """Share of the as-new round trip kept at `age`, for stacks that run h_el and h_fc hours a year."""
    return np.maximum(F_FLOOR, 1.0 - kappa * age * (FADE_EL * h_el + FADE_FC * h_fc) / 1e5)


class H2World(World):
    """The battery world's sites, with a hydrogen unit's hidden ageing rate at each."""

    def __init__(self):
        super().__init__()
        self.kappa_h2 = np.array([float(np.exp(np.random.default_rng([20261113, int(c), 16]).normal(-0.5 * KAPPA_SD ** 2, KAPPA_SD)))
                                  for c in self.customers])


def _first_look(n=12):
    """What the hourly model can see of this asset, before anything is frozen: what each entry of
    the menu is worth, what one more unit of each dimension is worth, what the hidden condition
    costs, and which size nets most at each price."""
    from x02_dispatch import bill_without_storage
    from x02_fast import HotDispatch

    W = H2World()
    q = lambda v: "  ".join(f"{x:7.2f}" for x in np.percentile(v, [0, 25, 50, 75, 100]))
    ev, pool = W.split()
    print(f"hydrogen world {VERSION}: homes {W.n}; reserved {len(ev)}, pool {len(pool)}")
    print("                           min     p25     p50     p75     max")
    print(f"ageing rate kappa        {q(W.kappa_h2)}")
    print(f"   reserved mean {W.kappa_h2[ev].mean():.3f}, pool mean {W.kappa_h2[pool].mean():.3f}; "
          f"correlation with the battery world's kappa {np.corrcoef(W.kappa_h2, W.kappa)[0, 1]:+.3f}")
    print(f"as-new round trip {ETA_EL * ETA_FC:.3f}; cycling outside the peak pays while F > {F_KINK:.3f}; "
          f"charging from the grid for the peak would pay only above a round trip of {W.p_imp.min() / W.p_imp.max():.3f}")
    print(f"the quote is solved at F = {', '.join(f'{x:g}' for x in F_GRID)}")

    hot = HotDispatch(len(W.p_imp))
    order = np.argsort(W.base_annual)
    homes = [int(order[int(x * (W.n - 1))]) for x in np.linspace(0.04, 0.96, n)]
    years = (4, 11)
    S = len(SIZES)
    save = np.zeros((n, len(years), S, len(F_GRID)))
    dual = np.zeros((n, len(years), S, 3))
    for a, i in enumerate(homes):
        for k, t in enumerate(years):
            net = W.net(i, t)
            j0 = bill_without_storage(net, W.p_imp, W.p_exp)
            for si, s in enumerate(SIZES):
                for fi in range(len(F_GRID) - 1, -1, -1):
                    J, _, dJ = hot.solve(net, W.p_imp, W.p_exp, unit(s, F_GRID[fi]), sensitivities=(fi == len(F_GRID) - 1))
                    save[a, k, si, fi] = j0 - J
                    if dJ is not None:
                        dual[a, k, si] = (-dJ["e_kwh"], -dJ["p_c_kw"], -dJ["p_d_kw"])
    new = save[:, :, :, -1]
    print(f"\nwhat each entry of the menu is worth as new, A$ a year ({n} homes spread over consumption, two world years)")
    for si, s in enumerate(SIZES):
        d = dual[:, :, si]
        print(f"   {s:>4} kW  saving median {np.median(new[:, :, si]):4.0f} (p10 {np.percentile(new[:, :, si], 10):3.0f}, p90 "
              f"{np.percentile(new[:, :, si], 90):3.0f});  one more kWh of store {np.median(d[:, :, 0]):5.2f}, kW of electrolyser "
              f"{np.median(d[:, :, 1]):6.1f}, kW of fuel cell {np.median(d[:, :, 2]):5.1f}")
    print("what the hidden condition costs: share of the as-new saving kept, by round trip retained (median)")
    print("   F      " + "".join(f"{F:>7.2f}" for F in F_GRID))
    for si, s in enumerate(SIZES):
        print(f"   {s:>4} kW" + "".join(f"{np.median(save[:, :, si, fi] / new[:, :, si]):7.3f}" for fi in range(len(F_GRID))))
    print("which size nets most as new at each price, and how often a unit is worth holding at all")
    for p in PRICES:
        netv = new - p * CRF * np.array(SIZES)
        print(f"   A$ {p:>5} per kW: {np.bincount(np.argmax(netv, axis=2).ravel(), minlength=S).tolist()}   worth holding "
              f"{100 * (netv.max(axis=2) > 0).mean():3.0f}%" + ("   <- the first unit is sized here" if p == REF_PRICE else ""))


if __name__ == "__main__":
    _first_look()
