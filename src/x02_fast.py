#!/usr/bin/env python3
"""X02 fast --- the same dispatch programme, hot-started.

`x02_dispatch.dispatch` is the reference: one cold solve through SciPy. A
label campaign solves long runs of nearly identical programmes (the same
site-year at successive asset ages), and the optimal basis of one is an
excellent start for the next. This module keeps a HiGHS model alive and
passes the previous basis along; on a run of ages it is about six times
faster and returns the same optimum.

It covers the electricity-in, electricity-out case only (no service draw).
The programme, the tie-break and the definition of every derivative are those
of x02_dispatch; `python src/x02_fast.py` checks the two against each other.

Needs `highspy` (the HiGHS project's own interface; SciPy bundles the same
solver but does not expose a warm start).
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

EPS = 1e-6


class HotDispatch:
    """One HiGHS instance, reused. Not thread-safe; one per worker."""

    def __init__(self, T: int):
        import highspy
        self.hp = highspy
        self.T = T
        self.h = highspy.Highs()
        self.h.setOptionValue("output_flag", False)
        self.h.setOptionValue("threads", 1)
        t = np.arange(T)
        tn = (t + 1) % T
        GI, GE, C, D, X = (k * T for k in range(5))
        self._rows = np.concatenate([t, t, t, t, T + t, T + t, T + t, T + t])
        self._cols = np.concatenate([GI + t, GE + t, C + t, D + t, X + tn, X + t, C + t, D + t])
        self._inf = highspy.kHighsInf
        self.basis = None

    def forget(self):
        """Drop the stored basis: the next solve starts cold."""
        self.basis = None

    def solve(self, net, p_imp, p_exp, st, sensitivities=False):
        """-> (bill, equivalent full cycles, derivatives or None)."""
        T, hp = self.T, self.hp
        one = np.ones(T)
        vals = np.concatenate([one, -one, -one, one, one, -(1.0 - st.lam) * one,
                               -st.eta_c * one, one / st.eta_d])
        A = sparse.csc_matrix((vals, (self._rows, self._cols)), shape=(2 * T, 5 * T))
        cost = np.zeros(5 * T)
        cost[:T] = p_imp
        cost[T:2 * T] = -np.asarray(p_exp)
        cost[2 * T:4 * T] = EPS
        lo = np.zeros(5 * T)
        hi = np.full(5 * T, self._inf)
        hi[2 * T:3 * T] = st.p_c_kw
        hi[3 * T:4 * T] = st.p_d_kw
        hi[4 * T:] = st.e_kwh
        rhs = np.concatenate([np.asarray(net, dtype=float) + st.parasitic_kw, np.zeros(T)])
        lp = hp.HighsLp()
        lp.num_col_, lp.num_row_ = 5 * T, 2 * T
        lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, lo, hi
        lp.row_lower_, lp.row_upper_ = rhs, rhs
        lp.a_matrix_.format_ = hp.MatrixFormat.kColwise
        lp.a_matrix_.start_ = A.indptr.astype(np.int32)
        lp.a_matrix_.index_ = A.indices.astype(np.int32)
        lp.a_matrix_.value_ = A.data
        self.h.passModel(lp)
        if self.basis is not None:
            self.h.setBasis(self.basis)
        self.h.run()
        if self.h.getModelStatus() != hp.HighsModelStatus.kOptimal:
            self.basis = None
            return float("nan"), float("nan"), None
        self.basis = self.h.getBasis()
        sol = self.h.getSolution()
        z = np.asarray(sol.col_value)
        c, d, x = z[2 * T:3 * T], z[3 * T:4 * T], z[4 * T:]
        J = float(self.h.getInfo().objective_function_value - EPS * (c.sum() + d.sum()))
        cycles = float(d.sum() / st.eta_d / st.e_kwh) if st.e_kwh > 0 else 0.0
        dJ = None
        if sensitivities:
            rc = np.asarray(sol.col_dual)
            y = np.asarray(sol.row_dual)[T:]
            # a reduced cost below zero belongs to a variable held at its upper bound
            up = np.minimum(rc, 0.0)
            dJ = dict(e_kwh=float(up[4 * T:].sum()), p_c_kw=float(up[2 * T:3 * T].sum()),
                      p_d_kw=float(up[3 * T:4 * T].sum()),
                      eta_c=float((y * c).sum()), eta_d=float((y * d).sum() / st.eta_d ** 2),
                      lam=float(-(y * x).sum()))
        return J, cycles, dJ


class HotService:
    """A one-way store that serves a draw (a hot-water tank), hot-started.

    The programme is x02_dispatch's with a `service`: the store is charged at
    the port, nothing is discharged to the bus, and the draw is met from the
    store or, when the store is empty, by a boost at the port. From one solve
    to the next only bounds and right-hand sides change (the profile, the
    draw, the capacity, the element), so the model is built once and the
    solver restarts from the basis it ended on. Not thread-safe; one per worker.

    solve() returns the bill, the heat put in (element plus boost), and, if
    asked, the derivative of the bill with respect to the draw in every hour:
    minus the marginal of the store equation, plus the marginal of the boost's
    upper bound where the boost is at it.
    """

    def __init__(self, T: int, p_imp, p_exp, eta_c: float = 1.0, lam: float = 0.0):
        import highspy
        self.hp = hp = highspy
        self.T = T
        self.h = h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        t = np.arange(T)
        tn = (t + 1) % T
        GI, GE, C, X, B = (k * T for k in range(5))
        rows = np.concatenate([t, t, t, t, T + t, T + t, T + t, T + t])
        cols = np.concatenate([GI + t, GE + t, C + t, B + t, X + tn, X + t, C + t, B + t])
        one = np.ones(T)
        vals = np.concatenate([one, -one, -one, -one, one, -(1.0 - lam) * one, -eta_c * one, -one])
        A = sparse.csc_matrix((vals, (rows, cols)), shape=(2 * T, 5 * T))
        cost = np.zeros(5 * T)
        cost[GI:GI + T] = p_imp
        cost[GE:GE + T] = -np.asarray(p_exp)
        cost[C:C + T] = EPS
        lp = hp.HighsLp()
        lp.num_col_, lp.num_row_ = 5 * T, 2 * T
        lp.col_cost_ = cost
        lp.col_lower_ = np.zeros(5 * T)
        lp.col_upper_ = np.full(5 * T, hp.kHighsInf)
        lp.row_lower_ = np.zeros(2 * T)
        lp.row_upper_ = np.zeros(2 * T)
        lp.a_matrix_.format_ = hp.MatrixFormat.kColwise
        lp.a_matrix_.start_ = A.indptr.astype(np.int32)
        lp.a_matrix_.index_ = A.indices.astype(np.int32)
        lp.a_matrix_.value_ = A.data
        h.passModel(lp)
        self._rows = np.arange(2 * T, dtype=np.int32)
        self._cols = np.arange(2 * T, 5 * T, dtype=np.int32)            # element, store, boost
        self._zero = np.zeros(3 * T)

    def solve(self, net, e_kwh, p_c_kw, draw, sensitivities=False):
        """-> (bill, heat put in, d bill / d draw[t] or None)."""
        T, h = self.T, self.h
        draw = np.asarray(draw, dtype=float)
        rhs = np.concatenate([np.asarray(net, dtype=float), -draw])
        h.changeRowsBounds(2 * T, self._rows, rhs, rhs)
        hi = np.concatenate([np.full(T, float(p_c_kw)), np.full(T, float(e_kwh)), draw])
        h.changeColsBounds(3 * T, self._cols, self._zero, hi)
        h.run()
        if h.getModelStatus() != self.hp.HighsModelStatus.kOptimal:
            h.clearSolver()                                              # do not start the next solve from here
            return float("nan"), float("nan"), None
        sol = h.getSolution()
        z = np.asarray(sol.col_value)
        c, b = z[2 * T:3 * T], z[4 * T:]
        J = float(h.getInfo().objective_function_value - EPS * c.sum())
        ds = None
        if sensitivities:
            y = np.asarray(sol.row_dual)[T:]
            rc_b = np.asarray(sol.col_dual)[4 * T:]
            ds = -y + np.minimum(rc_b, 0.0)
        return J, float(c.sum() + b.sum()), ds


def _check_service(n=10):
    """The one-way store against the reference, on real homes with real draws."""
    import time

    from x02_dispatch import Storage, dispatch
    from x12_tank_world import RATED_LOSS, SIZES, TankWorld, capacity_kwh, ELEMENT_KW, leak
    from x05_world import T_YEARS

    Tw = TankWorld()
    rng = np.random.default_rng(11)
    hot = HotService(8760, Tw.p_imp, Tw.p_exp)
    worst_j = worst_h = 0.0
    fd_err = []
    t_ref = t_hot = 0.0
    k = 0
    while k < n:
        a, t = int(rng.integers(Tw.n)), int(rng.integers(T_YEARS))
        net, srv = Tw.net(a, t), Tw.service(a, t)
        for size in (SIZES[int(rng.integers(len(SIZES)))], SIZES[int(rng.integers(len(SIZES)))]):
            e, p = capacity_kwh(size), ELEMENT_KW[size]
            for mult in (1.0, 1.6, 0.5):
                loss = RATED_LOSS[size] * mult
                draw = srv + leak(loss)
                t0 = time.perf_counter()
                r = dispatch(net, Tw.p_imp, Tw.p_exp, Storage(e_kwh=e, p_c_kw=p, p_d_kw=0.0), service=draw, sensitivities=False)
                t_ref += time.perf_counter() - t0
                t0 = time.perf_counter()
                J, heat, ds = hot.solve(net, e, p, draw, sensitivities=(mult == 1.0))
                t_hot += time.perf_counter() - t0
                worst_j = max(worst_j, abs(J - r.J) / max(abs(r.J), 1.0))
                worst_h = max(worst_h, abs(heat - (r.c.sum() + r.b.sum())) / max(heat, 1.0))
                if mult == 1.0:                                           # the derivative against a finite difference
                    step = leak(0.05)
                    jp = hot.solve(net, e, p, draw + step)[0]
                    jm = hot.solve(net, e, p, draw - step)[0]
                    fd = (jp - jm) / 2.0
                    fd_err.append(abs(float(ds @ step) - fd) / max(abs(fd), 1e-9))
                k += 1
    print(f"one-way store with a draw, {k} programmes: worst relative difference in the bill {worst_j:.2e}; "
          f"in the heat put in {worst_h:.2e}")
    print(f"derivative with respect to the leak against a finite difference: median relative error "
          f"{np.median(fd_err):.2%}, worst {np.max(fd_err):.2%}")
    print(f"seconds per solve: reference {t_ref / k:.3f}, hot {t_hot / k:.3f}")
    return 0 if worst_j < 1e-7 else 1


def _check(n=40):
    """The hot path against the reference, on real profiles and aged packs."""
    import time

    from x02_dispatch import dispatch
    from x05_world import SIZES, T_YEARS, World, aged, as_new

    W = World()
    rng = np.random.default_rng(7)
    hot = HotDispatch(8760)
    worst_j = worst_c = 0.0
    worst_d = {}
    t_ref = t_hot = 0.0
    k = 0
    while k < n:
        i, t, si = int(rng.integers(W.n)), int(rng.integers(T_YEARS)), int(rng.integers(len(SIZES)))
        net = W.net(i, t)
        hot.forget()
        for a in (0, 1, 2, 5, 9):
            st = as_new(SIZES[si]) if a == 0 else aged(SIZES[si], W.soh(i, 280.0, a), a)
            t0 = time.perf_counter()
            r = dispatch(net, W.p_imp, W.p_exp, st, sensitivities=(a == 0))
            t_ref += time.perf_counter() - t0
            t0 = time.perf_counter()
            J, cyc, dJ = hot.solve(net, W.p_imp, W.p_exp, st, sensitivities=(a == 0))
            t_hot += time.perf_counter() - t0
            worst_j = max(worst_j, abs(J - r.J) / max(abs(r.J), 1.0))
            worst_c = max(worst_c, abs(cyc - r.d.sum() / st.eta_d / st.e_kwh))
            if a == 0:
                for name in ("e_kwh", "eta_c", "eta_d"):
                    rel = abs(dJ[name] - r.dJ[name]) / max(abs(r.dJ[name]), 1e-6)
                    worst_d[name] = max(worst_d.get(name, 0.0), rel)
            k += 1
    print(f"{k} programmes: worst relative difference in the bill {worst_j:.2e}; "
          f"worst difference in cycles a year {worst_c:.2e}")
    print("worst relative difference in the derivatives: "
          + "  ".join(f"{a} {b:.2e}" for a, b in worst_d.items()))
    print(f"seconds per solve: reference {t_ref / k:.3f}, hot {t_hot / k:.3f}")
    return 0 if worst_j < 1e-7 else 1


if __name__ == "__main__":
    import sys
    rc = _check()
    rc = _check_service() or rc
    sys.exit(rc)
