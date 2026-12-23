#!/usr/bin/env python3
"""X05 --- the battery world, version 1: everything a label depends on.

This module is the executable form of analysis/WORLD_SPEC.md sections 2 and 3
for the lithium-ion embodiment. Changing anything here changes the labels, so
it is frozen once the campaign has run; later changes need a dated note in the
specification and a new run name.

PROVENANCE OF EVERY INGREDIENT
    measured   load shapes and photovoltaic yield shapes (Ausgrid, 299 homes)
    measured   capacity fade of six residential packs (ITP Renewables / ARENA,
               Public Report 12): a published state of health at a stated cycle
               count and the cycle count at which the report's own regression
               reaches 60%; SOH(n) = 1 - 0.40 n / n60, nothing fitted here
    measured   how a household's consumption level moves from year to year:
               a random walk of 14.2% a year (E1, 6,714 homes, 2007-2014)
    cited      the tariff (xcommon.TARIFF)
    chosen     the equipment menu, the replay pattern, photovoltaic sizing,
               installation stagger, valuation window, annuity
    injected   efficiency ageing eta(a); a site-specific ageing rate kappa.
               Both are ours and are named as ours wherever they are used.

WHAT VERSION 1 LEAVES OUT, ON PURPOSE
    no temperature response and no execution gap (both were injected in the
    earlier study and E1 offers no measurement for either); no common trend in
    consumption (E1 measures one, -2.7% a year over 2007-2014, but it is a
    property of those calendar years); no spikes or steps in the load level.

THE LOAD
    Each metered year keeps its real hourly shape and is scaled to the home's
    three-year mean annual consumption; the level of world year t is that mean
    times exp(w[t]), w a Gaussian random walk from w[0] = 0 with the E1 step,
    held inside a factor of three either way. So shapes are real, and levels
    wander the way real households were measured to wander.

CYCLING
    Equivalent full cycles per year come from the as-new asset dispatched on
    the home's three metered years at their base level. Using as-new
    throughput avoids a circularity (fade would depend on cycling that depends
    on fade) and slightly overstates cycling late in life.

Run directly to print the cohort this specification produces.
"""
from __future__ import annotations

import numpy as np

from x02_dispatch import Storage
from xcommon import load_hourly, prices

RUN = "x05_battery"

# ----------------------------------------------------------------- chosen
T_YEARS = 16
PATTERN = (0, 1, 2, 2, 0, 1, 1, 2, 0, 2, 1, 0, 2, 1, 0, 1)   # metered year replayed in world year t
SIZES = (3.5, 7.0, 10.5, 13.5)                                # usable kWh as new
C_RATE = 0.5                                                  # power, per unit of usable capacity
RTE_NEW = 0.90                                                # round trip as new
K_LIFE = 5                                                    # valuation window, years
CRF = 0.1128                                                  # ten years, about 2.25% a year
PRICES = (100, 200, 300, 400, 600, 900)                       # A$ per usable kWh, swept afterwards
INSTALL_SPAN = 8                                              # first packs go in during years 0..7
PV_KW_RANGE = (3.0, 10.0)                                     # array sized to annual consumption, within this
SOH_FLOOR = 0.30                                              # below this a pack is not modelled

# ----------------------------------------------------------------- measured
RW_SD = 0.142            # E1: household consumption, random walk per year (95% CI 13.9-14.5%)
RW_CLIP = float(np.log(3.0))

# pack: (published SOH %, at cycle, n60 cycles, last measured cycle, chemistry)
PACKS = {
    "Sony Fortelion":    (81, 3680, 7390, 3680, "LFP"),
    "Pylontech US2000B": (77, 2830, 4995, 2830, "LFP"),
    "Tesla Powerwall 2": (79, 2520, 4885, 2520, "NMC"),
    "LG Chem RESU HV":   (75, 2040, 3360, 2040, "NMC"),
    "FIMER REACT 2":     (86, 1740, 5225, 1740, "NMC"),
    "BYD LVS":           (93, 1060, 5640, 1060, "LFP"),
}
PACK_NAMES = list(PACKS)

# ----------------------------------------------------------------- injected (ours)
KAPPA_SD = 0.30          # site-specific ageing rate, log-normal, mean one


def eta_one_way(a):
    """OURS. One-way efficiency against asset age; sqrt(0.90) as new."""
    return float(np.sqrt(max(0.78, RTE_NEW - 0.015 * a)))


# ----------------------------------------------------------------- the cohort
class World:
    """Per-home quantities that every label is built from. Deterministic."""

    def __init__(self):
        H = load_hourly()
        self.ok = np.where(H["qc_pass"])[0]                  # index = customer - 1
        self.customers = (self.ok + 1).astype(int)
        gc = H["gc"][self.ok].astype(float)                  # (homes, 3, 8760)
        gg = H["gg"][self.ok].astype(float)
        cap = H["capacity_kw"][self.ok].astype(float)
        self.n = len(self.ok)
        self.base_annual = gc.sum(axis=2).mean(axis=1)                       # kWh a year
        self.load_shape = gc * (self.base_annual[:, None] / gc.sum(axis=2))[:, :, None]
        self.yield_shape = gg / cap[:, None, None]                           # kWh per kW, hourly
        self.annual_yield = self.yield_shape.sum(axis=2).mean(axis=1)
        self.pv_kw = np.round(np.clip(self.base_annual / self.annual_yield, *PV_KW_RANGE), 1)

        # the random walk of the load level, one stream per customer
        w = np.zeros((self.n, T_YEARS))
        self.kappa = np.zeros(self.n)
        for i, c in enumerate(self.customers):
            rng = np.random.default_rng([20261113, int(c)])
            w[i, 1:] = np.cumsum(rng.normal(0.0, RW_SD, T_YEARS - 1))
            self.kappa[i] = float(np.exp(rng.normal(-0.5 * KAPPA_SD ** 2, KAPPA_SD)))
        self.log_level = np.clip(w, -RW_CLIP, RW_CLIP)

        # products dealt in equal groups; installation years dealt the same way
        order = np.random.default_rng(0xB77C).permutation(np.sort(self.customers))
        pack = {int(c): PACK_NAMES[k % len(PACK_NAMES)] for k, c in enumerate(order)}
        self.pack = [pack[int(c)] for c in self.customers]
        order = np.random.default_rng(0x1A57).permutation(np.sort(self.customers))
        inst = {int(c): k % INSTALL_SPAN for k, c in enumerate(order)}
        self.install = np.array([inst[int(c)] for c in self.customers])

        # the reserved split: a fixed pseudo-random order of customers
        key = np.array([np.random.default_rng([0x5917, int(c)]).random() for c in self.customers])
        self.order = np.argsort(key)                         # home indices, fixed order
        self.p_imp, self.p_exp = prices()

    # -- profiles
    def load(self, i, t):
        return self.load_shape[i, PATTERN[t]] * np.exp(self.log_level[i, t])

    def pv(self, i, t):
        return self.yield_shape[i, PATTERN[t]] * self.pv_kw[i]

    def net(self, i, t):
        return self.load(i, t) - self.pv(i, t)

    def base_net(self, i, y):
        """Metered year y at the home's base level: used only for cycling."""
        return self.load_shape[i, y] - self.yield_shape[i, y] * self.pv_kw[i]

    # -- the asset
    def n60(self, i):
        return PACKS[self.pack[i]][2]

    def last_measured(self, i):
        return PACKS[self.pack[i]][3]

    def soh(self, i, efc, a):
        """Usable capacity retained at age a, given equivalent full cycles a year."""
        return max(SOH_FLOOR, 1.0 - 0.40 * self.kappa[i] * a * efc / self.n60(i))

    def is_measured(self, i, efc, a):
        """Inside the cycle range the test centre actually measured?"""
        return a * efc <= self.last_measured(i)

    def split(self, n_eval=199):
        """(reserved homes, fitting pool) as home indices."""
        return self.order[:n_eval], self.order[n_eval:]


def as_new(size) -> Storage:
    e = float(np.sqrt(RTE_NEW))
    return Storage(e_kwh=size, p_c_kw=size * C_RATE, p_d_kw=size * C_RATE, eta_c=e, eta_d=e)


def aged(size, soh, a) -> Storage:
    e = eta_one_way(a)
    cap = size * soh
    return Storage(e_kwh=cap, p_c_kw=cap * C_RATE, p_d_kw=cap * C_RATE, eta_c=e, eta_d=e)


def annuity(price, kwh):
    return price * CRF * kwh


def ages_needed(install, t):
    """Ages an asset can have in world year t: bought no earlier than `install`."""
    return range(1, t - install + 1)


if __name__ == "__main__":
    W = World()
    q = lambda v: "  ".join(f"{x:8.2f}" for x in np.percentile(v, [0, 25, 50, 75, 100]))
    print(f"homes {W.n}")
    print("                         min       p25       p50       p75       max")
    print(f"base consumption MWh  {q(W.base_annual / 1000)}")
    print(f"yield kWh per kW/1000 {q(W.annual_yield / 1000)}")
    print(f"array kW              {q(W.pv_kw)}")
    print(f"load level, year 15   {q(np.exp(W.log_level[:, -1]))}")
    print(f"ageing rate kappa     {q(W.kappa)}")
    print("installation year:", np.bincount(W.install, minlength=INSTALL_SPAN).tolist())
    print("products:", {p: W.pack.count(p) for p in PACK_NAMES})
    ev, pool = W.split()
    print(f"reserved {len(ev)}, pool {len(pool)}")
    lv = np.diff(W.log_level, axis=1)
    print(f"walk step sd realised {lv.std():.4f} (specified {RW_SD}); "
          f"clipped home-years {(np.abs(W.log_level) >= RW_CLIP - 1e-12).sum()}")
    need = sum(12 + 4 * T_YEARS + 4 * sum(len(ages_needed(int(W.install[i]), t)) for t in range(T_YEARS))
               for i in range(W.n))
    print(f"solves needed: {need:,}")
