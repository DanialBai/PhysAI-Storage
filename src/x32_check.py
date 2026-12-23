"""Independently replay closed loops using the article's Python planner and evaluator."""
import argparse
from pathlib import Path

import numpy as np

import x08_evaluate as E
import x32_score as score
import xladder
from x05_world import CRF, PRICES, T_YEARS


def reference(f, site, slopes, levels, price):
    inst = int(f["install"][site])
    held, bought = int(f["initial"][site]), inst
    real, cap = f["truth"][site], f["cap"]
    tab = xladder.oracle(real, price, cap, CRF)
    start = tab[1][inst+1, held, 1]
    out = np.zeros(5)
    for t in range(inst + 1, T_YEARS):
        ages = np.arange(T_YEARS-t)
        q = f["quote"][site, t-1]
        retained = lambda age: 1 - np.clip(levels[t] + slopes[t] * age, -1, 1)
        a = t - bought
        rn = np.maximum(0, q[:, None] * retained(ages))
        rk = None if held is None else np.maximum(0, q[held] * retained(a + ages))
        action = xladder.plan(rn, rk, price, cap, CRF)
        if action == xladder.RETIRE:
            held = None
        elif action != xladder.KEEP:
            if held is not None:
                keep = xladder.q_star(tab, t, held, a, xladder.KEEP, price, cap, CRF)
                buy = xladder.q_star(tab, t, held, a, action, price, cap, CRF)
                out[3] += keep > buy + 1e-6
            held, bought = int(action), t
            out[1] += price * CRF * cap[held] * min(10, T_YEARS-t)
            out[2] += 1
        if held is not None:
            out[0] += real[t, held, t-bought]
        if t == 3:
            continuation = tab[2][4] if held is None else tab[1][4, held, 4-bought]
            out[4] = out[0] - out[1] + continuation - start
    return out


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--root", type=Path, required=True)
    arg.add_argument("--kernel", type=Path, required=True)
    arg.add_argument("--world", required=True)
    a = arg.parse_args()
    with np.load(a.root/"prepared"/(a.world+".npz"), allow_pickle=False) as arch:
        data = dict(arch)
    score._kernel = score.native(a.kernel)
    score.planner_check(score._kernel)
    checked = 0
    for target in score.TARGETS:
        fold = score.make_fold(data, target, 0)
        sample = fold["pool"][:30]
        actual = score.evaluate(fold, sample)
        level, local, adaptive = score.coefficients(fold["stats"][sample].sum(axis=0),
                                                   fold["all_install"][sample].min(), fold["sources"])
        for h in np.unique([np.argmin(fold["install"]), np.argmax(fold["install"]), 0]):
            beta = [0., local, fold["sheet"][h], fold["assumed"][h],
                    fold["sources"][0], adaptive[0], fold["sources"][1], adaptive[1]]
            for source in range(2):
                beta.append(beta[4+2*source] if .5 <= fold["ratios"][h, source] <= 1.25 else beta[2])
            for p, price in enumerate(PRICES):
                for r, slopes in enumerate(beta):
                    expected = reference(fold, h, np.broadcast_to(slopes, (T_YEARS,)), level, price)
                    np.testing.assert_allclose(actual[h, p, r], expected, atol=1e-7, rtol=1e-13)
                    checked += 1
        # Independently estimate the shared commissioning intercept and unregularised local slope.
        for t in range(1,T_YEARS):
            age = np.arange(t)[None, :] - data["install"][sample, None]
            s, d = data[target+"_S"][sample, :t], data[target+"_D"][sample, :t]
            fresh = age == 0
            g = 0. if fresh.sum() < 5 else np.clip(np.linalg.lstsq(s[fresh, None], d[fresh], rcond=None)[0][0], -1, 1)
            np.testing.assert_allclose(level[t], g, atol=1e-12)
            ok = age >= 0
            b = 0. if ok.sum() < 15 or len(np.unique(age[ok])) < 2 else np.linalg.lstsq(
                (s[ok]*age[ok])[:, None], d[ok]-g*s[ok], rcond=None)[0][0]
            np.testing.assert_allclose(local[t], b, atol=1e-12)
    print(f"{a.world}: planner, time-ordered fits and {checked} full home/price/policy trajectories passed")


if __name__ == "__main__":
    main()
