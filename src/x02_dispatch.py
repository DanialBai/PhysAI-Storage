#!/usr/bin/env python3
"""X02 --- exact dispatch of a generalised storage asset over one site-year.

ONE PROGRAMME FOR EVERY EMBODIMENT
    A storage asset is described at its port by four channels, and nothing
    else about its chemistry or construction enters the dispatch problem:

        capacity        e_kwh          how much energy can be held
        power           p_c_kw, p_d_kw how fast it can be moved
        efficiency      eta_c, eta_d   what is lost per unit moved
        self-discharge  lam            what is lost per hour held
                        parasitic_kw   standby draw while installed

    A lithium-ion pack, a hot-water tank, a hydrogen loop and a flow battery
    are different points in this space. Hidden condition is drift along these
    channels, so an asset's true state is a point the operator cannot see.

THE PROBLEM (hourly, cyclic over the year, linear)
    minimise    sum_t  p_imp[t] gi[t] - p_exp[t] ge[t]
    subject to  gi - ge - c + d - b       = load - pv + parasitic     (bus)
                x[t+1] - (1-lam) x[t] - eta_c c[t] + d[t]/eta_d - b[t]
                                           = -service[t]              (store)
                0 <= c <= p_c,  0 <= d <= p_d,  0 <= x <= e,  0 <= b <= service

    `service` is energy the store must deliver to an end use directly (hot
    water drawn from a tank). For an electricity-in, electricity-out asset it
    is zero and `b` does not exist. `b` is a direct boost at the electric port
    that keeps a one-way store feasible when it runs empty.

CHANNEL SENSITIVITIES FROM ONE SOLVE
    The envelope theorem gives the derivative of the optimal bill with respect
    to every channel from the dual solution, with no further solves:

        dJ/de      = sum_t  upper-bound marginal of x[t]
        dJ/dp_c    = sum_t  upper-bound marginal of c[t]
        dJ/dp_d    = sum_t  upper-bound marginal of d[t]
        dJ/deta_c  = sum_t  y[t] c[t]
        dJ/deta_d  = sum_t  y[t] d[t] / eta_d^2
        dJ/dlam    = -sum_t y[t] x[t]
        dJ/dpar    = sum_t  bus marginal

    where y is the marginal of the store equation. These are what the
    operator's own model says each channel is worth at this site: they are
    computable without knowing any hidden condition, and they are the common
    coordinates in which experience is compared across storage types.
    At a degenerate optimum the dual is not unique and the derivative is a
    subgradient; x02_check.py compares it with finite differences.

Solver: HiGHS through scipy.optimize.linprog. No other dependency.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

CHANNELS = ("e_kwh", "p_c_kw", "p_d_kw", "eta_c", "eta_d", "lam", "parasitic_kw")


@dataclass(frozen=True)
class Storage:
    """Port-level description of a storage asset."""
    e_kwh: float
    p_c_kw: float
    p_d_kw: float
    eta_c: float = 1.0
    eta_d: float = 1.0
    lam: float = 0.0
    parasitic_kw: float = 0.0

    def with_(self, **kw) -> "Storage":
        return replace(self, **kw)


@dataclass
class Result:
    J: float                      # the year's energy bill, A$
    gi: np.ndarray | None = None
    ge: np.ndarray | None = None
    c: np.ndarray | None = None
    d: np.ndarray | None = None
    x: np.ndarray | None = None
    b: np.ndarray | None = None
    dJ: dict | None = None        # derivative of J with respect to each channel
    status: int = 0
    seconds: float = 0.0

    @property
    def throughput_kwh(self) -> float:
        return 0.0 if self.c is None else float(self.c.sum())


def bill_without_storage(net, p_imp, p_exp, service=None) -> float:
    """Closed form: with no store, every service draw is met at the port."""
    n = np.asarray(net, dtype=float)
    if service is not None:
        n = n + np.asarray(service, dtype=float)
    return float((p_imp * np.clip(n, 0, None)).sum()
                 - (p_exp * np.clip(-n, 0, None)).sum())


def dispatch(net, p_imp, p_exp, st: Storage | None, service=None,
             eps: float = 1e-6, method: str = "highs",
             sensitivities: bool = True) -> Result:
    """Solve one site-year. `net` is load minus generation, kWh per hour."""
    import time

    net = np.asarray(net, dtype=float)
    p_imp = np.asarray(p_imp, dtype=float)
    p_exp = np.asarray(p_exp, dtype=float)
    T = len(net)
    if st is None or (st.e_kwh <= 0 and service is None):
        par = 0.0 if st is None else st.parasitic_kw
        return Result(J=bill_without_storage(net + par, p_imp, p_exp, service))

    has_b = service is not None
    s = np.zeros(T) if service is None else np.asarray(service, dtype=float)
    nblk = 6 if has_b else 5
    GI, GE, C, D, X, B = (k * T for k in range(6))
    t = np.arange(T)
    tn = (t + 1) % T

    rows, cols, vals = [], [], []

    def put(r, c_, v):
        rows.append(r)
        cols.append(c_)
        vals.append(np.broadcast_to(np.asarray(v, dtype=float), r.shape))

    # bus balance, rows 0..T-1
    put(t, GI + t, 1.0)
    put(t, GE + t, -1.0)
    put(t, C + t, -1.0)
    put(t, D + t, 1.0)
    if has_b:
        put(t, B + t, -1.0)
    # store dynamics, rows T..2T-1
    put(T + t, X + tn, 1.0)
    put(T + t, X + t, -(1.0 - st.lam))
    put(T + t, C + t, -st.eta_c)
    put(T + t, D + t, 1.0 / st.eta_d)
    if has_b:
        put(T + t, B + t, -1.0)

    A = sparse.csr_matrix((np.concatenate(vals),
                           (np.concatenate(rows), np.concatenate(cols))),
                          shape=(2 * T, nblk * T))
    rhs = np.concatenate([net + st.parasitic_kw, -s])

    cost = np.zeros(nblk * T)
    cost[GI:GI + T] = p_imp
    cost[GE:GE + T] = -p_exp
    cost[C:C + T] = eps
    cost[D:D + T] = eps

    lo = np.zeros(nblk * T)
    hi = np.full(nblk * T, np.inf)
    hi[C:C + T] = st.p_c_kw
    hi[D:D + T] = st.p_d_kw
    hi[X:X + T] = st.e_kwh
    if has_b:
        hi[B:B + T] = s

    t0 = time.perf_counter()
    res = linprog(cost, A_eq=A, b_eq=rhs, bounds=np.column_stack([lo, hi]),
                  method=method)
    sec = time.perf_counter() - t0
    if res.status != 0:
        return Result(J=float("nan"), status=int(res.status), seconds=sec)

    z = res.x
    c, d, x = z[C:C + T], z[D:D + T], z[X:X + T]
    out = Result(J=float(res.fun - eps * (c.sum() + d.sum())),
                 gi=z[GI:GI + T], ge=z[GE:GE + T], c=c, d=d, x=x,
                 b=z[B:B + T] if has_b else None, seconds=sec)
    if sensitivities:
        y_bus = res.eqlin.marginals[:T]
        y = res.eqlin.marginals[T:]
        up = res.upper.marginals
        out.dJ = dict(
            e_kwh=float(up[X:X + T].sum()),
            p_c_kw=float(up[C:C + T].sum()),
            p_d_kw=float(up[D:D + T].sum()),
            eta_c=float((y * c).sum()),
            eta_d=float((y * d).sum() / st.eta_d ** 2),
            lam=float(-(y * x).sum()),
            parasitic_kw=float(y_bus.sum()),
        )
    return out


# --------------------------------------------------------------- embodiments
def battery(kwh: float, rte: float = 0.90, c_rate: float = 0.5) -> Storage:
    """Electricity in, electricity out; round-trip efficiency split evenly."""
    eta = float(np.sqrt(rte))
    return Storage(e_kwh=kwh, p_c_kw=kwh * c_rate, p_d_kw=kwh * c_rate,
                   eta_c=eta, eta_d=eta)


def hydrogen(kwh_h2: float, p_el_kw: float, p_fc_kw: float,
             eta_el: float = 0.65, eta_fc: float = 0.50,
             standby_kw: float = 0.0) -> Storage:
    """Electrolyser, tank and fuel cell: large energy, low round trip."""
    return Storage(e_kwh=kwh_h2, p_c_kw=p_el_kw, p_d_kw=p_fc_kw,
                   eta_c=eta_el, eta_d=eta_fc, parasitic_kw=standby_kw)


def hot_water_tank(kwh_th: float, element_kw: float, loss_per_day: float,
                   eta_heat: float = 1.0) -> Storage:
    """One-way thermal store: charged at the port, discharged to the taps.

    loss_per_day is the fraction of stored heat lost per day when full.
    """
    lam = 1.0 - (1.0 - loss_per_day) ** (1.0 / 24.0)
    return Storage(e_kwh=kwh_th, p_c_kw=element_kw, p_d_kw=0.0,
                   eta_c=eta_heat, eta_d=1.0, lam=lam)
