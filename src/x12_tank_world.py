#!/usr/bin/env python3
"""X12 --- the thermal world, version 3.0: a hot-water tank as a storage asset.

STATUS
    Frozen on 2026-11-13 after seven choices were specified
    (how the leak is written, what a restored tank is, the
    prices of restoring, the cohort and its split, the injected ageing, the
    shape of the day's draw, the operator's view). analysis/WORLD_SPEC.md
    section 7 is the written form. Changing anything here changes the labels:
    a changed world is a new module and a new run name, with a dated entry in
    the specification.

THE ASSET
    An electric storage water heater, seen at its port: it is charged with
    electricity through its element, it is discharged only by hot water drawn
    at the taps, and it leaks heat all the time. In the channels of
    x02_dispatch that is a capacity, a charging power, no discharging power, a
    service it must meet, and a standing loss. The standing loss is the channel
    its hidden condition lives in.

HOW THE LEAK IS WRITTEN (chosen, and it matters)
    held hot       the tank leaks its standing loss every hour whatever it
                   holds. In the programme the leak is a draw on the store,
                   added to the hot water drawn. This is a tank kept at its
                   thermostat, which is how the record measured the loss (the
                   heater replacing the leak of an idle, hot tank) and how a
                   tank with its element at the bottom has to be run.
    proportional   the leak is a share of what the tank holds (`lam`). An
                   optimiser then keeps the tank nearly empty and the leak
                   costs almost nothing: a few dollars a year for a tank
                   leaking twice its limit. With that form the hidden
                   condition of this asset would not matter to any decision.
    The world uses "held hot". `_first_look` prints both.

WHAT AN OPERATOR CAN READ OF THE LEAK
    Nothing meters the hot water drawn. On a night when the real household was
    away and left its heater on, the heater's energy is the leak. The world
    replays those nights, home by home: on such a night the reading is the
    world's true leak times the ratio the real night's reading bore to the real
    home's own standing loss. So the scatter of one night against another, the
    nights spoiled by somebody at home, and the homes that never go away are
    the record's own, not a model of ours.

THE HOMES
    The 81 homes whose controlled circuit carries a steady electric storage
    water heater (x11_tank_record). They are a subset of the battery world's
    299 homes and keep the same load, array, load level and reserved split, so
    that a home is the same site under either technology.

PROVENANCE OF EVERY INGREDIENT
    measured   hot water drawn each day: the heater's own half-hourly record,
               less the home's standing loss (x11). Days when the real
               household was away are days with no draw here too.
    measured   each home's standing loss, where its record has idle nights
               (45 homes); the 5th percentile of its ordinary heating days
               stands in elsewhere (36 homes; x11 finds the two agree to a
               median ratio of 1.03 where both exist)
    measured   the season of standing loss: winter over summer 1.21 (x11)
    measured   which days are idle nights with the heater left on, home by
               home (x11); how one idle night scatters around another (12.6%)
               and how often a night is spoiled (9.5%)
    measured   year-to-year wander of the heater's energy, a random walk of
               15.7% a year (E1), and its correlation with the wander of the
               home's other consumption, 0.37 (x11)
    cited      the limit on standing heat loss a tank is sold under, by size
               (AS 1056.1-1991 Amendment 3, via the 2003 regulatory impact
               statement on electric water heaters, Table 6)
    cited      when in the day hot water is drawn: type (b), "morning and
               evening with daytime", of six typical Australian draw profiles
               (Yildiz et al. 2021, as Figure 1 of the SolarShift roadmap
               report, UNSW 2025). The hourly shares were read off that
               published figure by us, to about one point.
    cited      thermostat at 65 C (SolarShift 2025, modelling assumptions)
    chosen     the menu of sizes and elements; the 45 K rise that turns litres
               into kilowatt-hours; that a restored tank performs at the limit
               it is sold under; the installation stagger (the battery world's)
    injected   ageing of the insulation: standing loss grows 1% a year, times
               a site-specific rate. OURS. The record cannot see it in three
               years (x11: +0.2% a year, interval -7.7 to +2.3).

Run directly to print the cohort and a first look at the economics.
"""
from __future__ import annotations

import numpy as np

from x02_dispatch import Storage
from x05_world import CRF, PATTERN, RW_SD, T_YEARS, World
from xcommon import DAYS_FROM_JULY, DERIVED, MONTHS_FROM_JULY

RUN = "x12_tank"

# ----------------------------------------------------------------- cited
# litres of hot-water delivery -> maximum heat loss, kWh per 24 h at a 55 K difference (from 1 October 1999)
RATED_LOSS = {160: 1.96, 250: 2.38, 315: 2.66, 400: 2.87}
THERMOSTAT_C = 65.0
# share of the day's hot water drawn in each hour, hours 0..23; type (b), read off the published figure
_HWDP = np.array([0, 0, 0, 0.3, 0.3, 0.3, 0.6, 3.2, 12.2, 7.5, 9.0, 5.2, 3.2, 3.9, 2.6, 2.8, 2.6, 3.9,
                  15.5, 11.6, 7.7, 3.8, 1.3, 1.3])
DRAW_SHAPE = _HWDP / _HWDP.sum()

# ----------------------------------------------------------------- chosen
SIZES = (160, 250, 315, 400)                                  # litres
ELEMENT_KW = {160: 3.6, 250: 3.6, 315: 4.8, 400: 4.8}
RISE_K = 45.0                                                 # cold inlet to thermostat
KWH_PER_LITRE = 1.163e-3 * RISE_K                             # 0.0523
SIZE_OF_CLASS = {125: 160, 160: 160, 250: 250, 315: 315, 400: 400}
RW_CLIP = float(np.log(3.0))
PRICES = (10, 20, 30, 45, 60, 90)                             # A$ per kWh of heat capacity, to restore a tank to as-new
LEAK_GRID = np.round(np.arange(0.0, 14.0 + 1e-9, 0.5), 2)     # kWh a day; the quote is solved at each and read between them

# ----------------------------------------------------------------- measured (x11)
SEASON_AMPLITUDE = 0.095                                      # (1 + a) / (1 - a) = 1.21
SEASON_PEAK_MONTH = 7.0
SERVICE_SHARE = 0.58                                          # of the heater's energy, median
SERVICE_RW_SD = 0.157 / SERVICE_SHARE                         # the heater's wander is all in the draw
LOAD_CORRELATION = 0.37
NIGHT_SCATTER = 0.126
NIGHT_SPOILED = 0.095

# ----------------------------------------------------------------- injected (ours)
AGEING_PER_YEAR = 0.01
AGEING_RATE_SD = 0.5                                          # site-specific, log-normal, mean one


def capacity_kwh(size):
    return float(size) * KWH_PER_LITRE


def month_of_day():
    return np.repeat(MONTHS_FROM_JULY, DAYS_FROM_JULY)


def season(month):
    """Standing loss against the yearly mean, by calendar month."""
    return 1.0 + SEASON_AMPLITUDE * np.cos(2 * np.pi * (np.asarray(month, dtype=float) - SEASON_PEAK_MONTH) / 12.0)


_SEASON_HOUR = season(np.repeat(month_of_day(), 24))


def tank(size) -> Storage:
    """A tank of `size` litres at its port. Its leak is not in here: see `leak`."""
    return Storage(e_kwh=capacity_kwh(size), p_c_kw=ELEMENT_KW[size], p_d_kw=0.0)


def leak(loss_kwh_per_day):
    """The leak of a tank held hot, as heat drawn from the store each hour of a world year."""
    return float(loss_kwh_per_day) / 24.0 * _SEASON_HOUR


def tank_proportional(size, loss_kwh_per_day) -> Storage:
    """The other way to write the leak, for comparison only: a share of what the tank holds."""
    e = capacity_kwh(size)
    return Storage(e_kwh=e, p_c_kw=ELEMENT_KW[size], p_d_kw=0.0, lam=float(loss_kwh_per_day) / (24.0 * e))


class TankWorld:
    """Per-home quantities of the thermal world. Deterministic."""

    def __init__(self):
        self.W = World()
        R = np.load(DERIVED / "tank_record.npz", allow_pickle=False)
        row = {int(c): k for k, c in enumerate(self.W.customers)}
        self.customers = R["customer"].astype(int)
        self.site = np.array([row[int(c)] for c in self.customers])           # index into the battery world
        self.n = len(self.customers)
        heat = R["heating_kwh"].astype(float)                                 # (homes, 3, 365), NaN where absent
        self.idle_on = R["idle_on"]                                           # idle nights, heater left on
        self.idle_off = R["idle_off"]
        self.measured = np.isfinite(R["standing_loss"])
        self.loss_record = np.where(self.measured, R["standing_loss"], R["low5"]).astype(float)   # kWh a day, in use
        self.size0 = np.array([SIZE_OF_CLASS[int(s)] for s in R["size_class"]])
        self.rated0 = np.array([RATED_LOSS[int(s)] for s in self.size0])
        self.factor = self.loss_record / self.rated0                          # the home's loss over the limit

        # hot water drawn each day: the heater's energy less the standing loss of that month
        mo = month_of_day()
        loss_day = self.loss_record[:, None, None] * season(mo)[None, None, :]
        q = np.clip(heat - loss_day, 0.0, None)
        med = np.nanmedian(np.where(q > 0, q, np.nan), axis=(1, 2))
        # the first night back after a spell with the heater off reheats the whole tank; that is not a draw
        back = np.zeros_like(self.idle_off)
        back[:, :, 1:] = self.idle_off[:, :, :-1] & ~self.idle_off[:, :, 1:]
        q = np.where(back, np.minimum(q, med[:, None, None]), q)
        q = np.where(np.isnan(q), med[:, None, None], q)
        self.draw_day = q                                                     # (homes, 3, 365), kWh of heat
        self.base_draw = q.sum(axis=2).mean(axis=1)                           # kWh a year
        # what an idle night with the heater on read, as a ratio to the home's own standing loss
        self.reading = np.where(self.idle_on, heat / self.loss_record[:, None, None], np.nan)
        self.month = mo

        # the level of the draw wanders with the home's other consumption, partly
        self.kappa = np.zeros(self.n)
        w = np.zeros((self.n, T_YEARS))
        for a, c in enumerate(self.customers):
            rng = np.random.default_rng([20261113, int(c), 12])
            own = rng.normal(0.0, 1.0, T_YEARS - 1)
            shared = np.diff(self.W.log_level[self.site[a]]) / RW_SD          # the load's own steps, in units of their sd
            step = SERVICE_RW_SD * (LOAD_CORRELATION * shared + np.sqrt(1 - LOAD_CORRELATION ** 2) * own)
            w[a, 1:] = np.cumsum(step)
            self.kappa[a] = float(np.exp(rng.normal(-0.5 * AGEING_RATE_SD ** 2, AGEING_RATE_SD)))
        self.log_level = np.clip(w, -RW_CLIP, RW_CLIP)
        self.install = self.W.install[self.site]
        ev, pool = self.W.split()
        self.reserved = np.isin(self.site, ev)
        self.p_imp, self.p_exp = self.W.p_imp, self.W.p_exp

    # -- profiles of world year t
    def net(self, a, t):
        return self.W.net(self.site[a], t)

    def service(self, a, t):
        """Hot water drawn, kWh of heat per hour."""
        day = self.draw_day[a, PATTERN[t]] * np.exp(self.log_level[a, t])
        return (day[:, None] * DRAW_SHAPE[None, :]).ravel()

    def idle_nights(self, a, t):
        """Days of world year t that are idle nights with the heater left on (the real household's)."""
        return self.idle_on[a, PATTERN[t]]

    def readings(self, a, t):
        """The idle nights of world year t: (calendar month, reading as a ratio to the true yearly-mean leak).
        The ratio carries the real night's season, scatter and spoiling."""
        r = self.reading[a, PATTERN[t]]
        m = np.isfinite(r)
        return self.month[m], r[m]

    # -- the asset
    def loss(self, a, size, age, first=True):
        """True standing loss, kWh a day at the yearly mean. The tank a home starts with carries the
        home's measured factor; a restored tank performs at the limit it is sold under."""
        f = self.factor[a] if first else 1.0
        return RATED_LOSS[size] * f * (1.0 + AGEING_PER_YEAR * self.kappa[a] * age)

    def rated(self, size):
        return RATED_LOSS[size]


def _first_look(n_homes=10):
    """Cohort, and what a kilowatt-hour a day of standing loss costs at a real site."""
    import time

    from x02_dispatch import bill_without_storage, dispatch

    T = TankWorld()
    q = lambda v: "  ".join(f"{x:8.2f}" for x in np.percentile(v, [0, 25, 50, 75, 100]))
    print(f"homes {T.n}: reserved {int(T.reserved.sum())}, pool {int((~T.reserved).sum())}; "
          f"standing loss measured in {int(T.measured.sum())}, stood in for in {int((~T.measured).sum())}")
    print("                              min       p25       p50       p75       max")
    print(f"hot water drawn, kWh a day  {q(T.base_draw / 365)}")
    print(f"standing loss, kWh a day    {q(T.loss_record)}")
    print(f"loss over the limit         {q(T.factor)}")
    print(f"draw level, year 15         {q(np.exp(T.log_level[:, -1]))}")
    print(f"ageing rate                 {q(T.kappa)}")
    print("first tank, litres:", {s: int((T.size0 == s).sum()) for s in SIZES})
    n_idle = T.idle_on.sum(axis=2)
    print("idle nights with the heater on, by metered year (homes with none / 1 to 4 / 5 or more):",
          [[int((n_idle[:, y] == 0).sum()), int(((n_idle[:, y] > 0) & (n_idle[:, y] < 5)).sum()),
            int((n_idle[:, y] >= 5).sum())] for y in range(3)])
    steps = np.diff(T.log_level, axis=1)
    lsteps = np.diff(T.W.log_level[T.site], axis=1)
    print(f"draw level: step sd {steps.std():.3f} (set {SERVICE_RW_SD:.3f}, before the limit of a factor of three); "
          f"correlation with the load's steps {np.corrcoef(steps.ravel(), lsteps.ravel())[0, 1]:.2f} (set {LOAD_CORRELATION})")

    order = np.argsort(T.base_draw)
    pick = order[np.linspace(0, T.n - 1, n_homes).astype(int)]
    print("\nthe year the tank goes in, optimal dispatch, A$ a year")
    print("  cust  draw/d  litres  factor | no store | HELD HOT: at limit   +1 kWh/d   as it is |"
          " PROPORTIONAL: +1 kWh/d | from the array | s/solve")
    held, prop, gain, sec = [], [], [], []
    for a in pick:
        t = int(T.install[a])
        net, srv = T.net(a, t), T.service(a, t)
        size = int(T.size0[a])
        r0 = RATED_LOSS[size]
        j0 = bill_without_storage(net, T.p_imp, T.p_exp, srv)
        t0 = time.perf_counter()
        h1 = dispatch(net, T.p_imp, T.p_exp, tank(size), service=srv + leak(r0), sensitivities=False)
        sec.append(time.perf_counter() - t0)
        h2 = dispatch(net, T.p_imp, T.p_exp, tank(size), service=srv + leak(r0 + 1.0), sensitivities=False).J
        h3 = dispatch(net, T.p_imp, T.p_exp, tank(size), service=srv + leak(T.loss(a, size, 0)), sensitivities=False).J
        p1 = dispatch(net, T.p_imp, T.p_exp, tank_proportional(size, r0), service=srv, sensitivities=False).J
        p2 = dispatch(net, T.p_imp, T.p_exp, tank_proportional(size, r0 + 1.0), service=srv, sensitivities=False).J
        heat = h1.c + h1.b
        share_pv = 1.0 - float(np.clip(heat - np.clip(-net, 0, None), 0, None).sum() / heat.sum())
        held.append(h2 - h1.J)
        prop.append(p2 - p1)
        gain.append((h3 - h1.J, capacity_kwh(size)))
        print(f"  {int(T.customers[a]):>4}  {T.base_draw[a] / 365:6.2f}  {size:>6}  {T.factor[a]:6.2f} | {j0:8.0f} |"
              f" {h1.J:18.0f} {h2 - h1.J:10.1f} {h3:10.0f} | {p2 - p1:22.1f} | {100 * share_pv:13.0f}% | {sec[-1]:6.2f}")
    held, prop = np.array(held), np.array(prop)
    print(f"\none more kWh a day of leak costs, A$ a year: held hot {np.median(held):.0f} (range {held.min():.0f} to {held.max():.0f}), "
          f"that is {100 * np.median(held) / 365:.1f} cents a kWh; proportional {np.median(prop):.1f} (range {prop.min():.1f} to {prop.max():.1f})")
    print("restoring the tank a home starts with: what it saves against what it costs each year, by price of restoring")
    print("  price A$/kWh " + "".join(f"{p:>8}" for p in PRICES))
    for (g, e), a in zip(gain, pick):
        cost = [p * CRF * e for p in PRICES]
        print(f"  cust {int(T.customers[a]):>4}: saves {g:6.0f}; costs " + "".join(f"{c:8.0f}" for c in cost)
              + "   " + "".join("R" if g > c else "." for c in cost))
    print(f"median seconds per solve {np.median(sec):.2f}")


if __name__ == "__main__":
    _first_look()
