"""E11 paired, forward-only decisions; summary blocks live on the shared project filesystem."""
import argparse
import ctypes
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

import x21_transfer as previous
import xladder
from x05_world import CRF, PRICES, T_YEARS
from x32_prepare import WORLD_NAMES

TARGETS = ("battery", "h2", "h2fast")
METHODS = ("zero", "local", "sheet", "sheet_eff", "borrow0", "adaptive0", "borrow1", "adaptive1", "gate0", "gate1")
METRICS = ("operating", "commitment", "purchases", "avoidable", "early_value")
HIGH = (30, 5, 10, 15, 20, 50, 75, 100, 150)
_fold = _kernel = None
F64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
I32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")


def native(path):
    lib = ctypes.CDLL(str(path.resolve()))
    lib.e11_plan.argtypes = [F64, F64, ctypes.c_double, ctypes.c_double, ctypes.c_int,
                             ctypes.c_int, ctypes.c_int, ctypes.c_double]
    lib.e11_plan.restype = ctypes.c_int
    lib.e11_score.argtypes = [ctypes.c_int, ctypes.c_int, I32, I32] + [F64] * 8
    lib.e11_score.restype = None
    return lib


def planner_check(lib):
    rng = np.random.default_rng(20261119)
    cap = np.array([3.5, 7., 10.5, 13.5])
    for i in range(300):
        length = int(rng.integers(1, T_YEARS))
        age, held = int(rng.integers(0, T_YEARS)), int(rng.integers(-1, len(cap)))
        price = float(rng.choice(PRICES))
        quote = rng.uniform(0, 900, len(cap))
        g, b = rng.uniform(-.12, .32), rng.uniform(-.12, .25)
        if i % 11 == 0:
            quote[:] = 0
        def belief(a):
            return 1 - np.clip(g + b * a, -1, 1)
        t = np.arange(length)
        act = xladder.plan(quote[:, None] * belief(t), None if held < 0 else quote[held] * belief(t + age),
                           price, cap, CRF)
        actual = lib.e11_plan(quote, cap, g, b, length, held, age, price)
        expected = {xladder.KEEP: -2, xladder.RETIRE: -1}.get(act, act)
        if actual != expected:
            raise AssertionError((i, actual, expected, length, held, age))


def features(data, target):
    s, d = data[target + "_S"], data[target + "_D"]
    years = np.arange(T_YEARS)[None] - data["install"][:, None]
    age = np.maximum(years, 0)
    # Annual sufficient statistics for the same fitted intercept and slope in each arm.
    return np.stack((years >= 0, years == 0, s*s*(years == 0), s*d*(years == 0),
                     s*s, s*s*age, s*s*age*age, s*age*d), axis=-1)


def common_level(z):
    return np.clip(z[3] / z[2], -1, 1) if z[1] >= previous.MIN_LEVEL and z[2] > 0 else 0.


def coefficients(stats, first_install, priors):
    annual = stats
    cumulative = np.cumsum(stats, axis=0)
    g, local = np.zeros(T_YEARS), np.zeros(T_YEARS)
    shrunk = np.tile(np.asarray(priors)[:, None], (1, T_YEARS))
    grid = np.array(previous.LAMS[:-1][::-1])
    for t in range(1, T_YEARS):
        current = cumulative[t-1]
        g[t] = common_level(current)
        num = current[7] - g[t] * current[5]
        if current[0] >= previous.MIN_REC and current[6] > 0:
            local[t] = num / current[6]
        if t < 2:
            continue
        train, test = cumulative[t-2], annual[t-1]
        if (train[0] < previous.MIN_ASK or test[0] < previous.MIN_ASK
                or (t-2-first_install+1) < previous.MIN_AGES_Q):
            continue
        intercept = common_level(train)
        penalty = grid * train[4] / train[0]
        for k, source in enumerate(priors):
            slopes = (train[7] - intercept * train[5] + penalty * source) / (train[6] + penalty)
            candidates = np.r_[source, slopes]
            # Squared validation error minus its candidate-independent part.
            err = test[6] * candidates**2 - 2 * (test[7] - intercept * test[5]) * candidates
            best = int(np.argmin(err))
            if best:
                strength = grid[best-1] * current[4] / current[0]
                shrunk[k, t] = (num + strength*source) / (current[6] + strength)
    return g, local, shrunk


def source_slope(data, name, train):
    s, d = data[name + "_S"][train], data[name + "_D"][train]
    age = np.arange(T_YEARS)[None] - data["install"][train, None]
    ok = age >= 0
    return np.linalg.lstsq(np.stack((s[ok], (s*age)[ok]), axis=1), d[ok], rcond=None)[0][1]


def make_fold(data, target, k):
    order = data["order"]
    val = np.arange(len(order)) % 3 == k
    ev, pool = order[val], order[~val]
    sources = [s for s in TARGETS if s != target]
    slopes = [source_slope(data, s, pool) for s in sources]
    def field(name):
        return np.ascontiguousarray(data[target + "_" + name][ev], dtype=float)
    cap = np.ascontiguousarray(data[target + "_cap"], dtype=float)
    truth = field("truth")
    assets, empty = [], []
    for site in truth:
        tables = [xladder.oracle(site, p, cap, CRF) for p in PRICES]
        assets.append([tab[1] for tab in tables])
        empty.append([tab[2] for tab in tables])
    sheet = field("sheet")
    ratios = np.divide(np.asarray(slopes)[None, :], sheet[:, None], out=np.full((len(ev), 2), np.nan),
                       where=sheet[:, None] > 0)
    return dict(ev=ev, pool=pool, all_install=data["install"], install=data["install"][ev].astype(np.int32),
                initial=data[target+"_b0"][ev].astype(np.int32), quote=field("quote"), truth=truth, cap=cap,
                assets=np.ascontiguousarray(assets), empty=np.ascontiguousarray(empty),
                stats=features(data, target), sheet=sheet, assumed=field("assumed"), sources=slopes, ratios=ratios)


def evaluate(f, chosen):
    g, local, adapt = coefficients(f["stats"][chosen].sum(axis=0), f["all_install"][chosen].min(), f["sources"])
    n = len(f["ev"])
    beta = np.empty((n, 8, T_YEARS))
    beta[:, 0], beta[:, 1] = 0., local
    beta[:, 2], beta[:, 3] = f["sheet"][:, None], f["assumed"][:, None]
    for i in range(2):
        beta[:, 4+2*i], beta[:, 5+2*i] = f["sources"][i], adapt[i]
    y = np.empty((n, len(PRICES), 8, len(METRICS)))
    _kernel.e11_score(n, 8, f["install"], f["initial"], f["cap"], f["quote"], f["truth"],
                      f["assets"], f["empty"], g, beta, y)
    if not np.isfinite(y).all() or np.max(y[..., 4]) > 1e-5 or (y[..., 3] > y[..., 2]).any():
        raise ValueError("Non-finite outcome, positive early value over oracle, or impossible purchase counts")
    gates = []
    for i in range(2):
        borrow = (f["ratios"][:, i] >= .5) & (f["ratios"][:, i] <= 1.25)
        gates.append(np.where(borrow[:, None, None], y[:, :, 4+2*i], y[:, :, 2])[:, :, None])
    return np.concatenate([y, *gates], axis=2)


def block(task):
    out, fold, size, start, stop = task
    f = _fold
    destination = out / f"f{fold}-n{size}-d{start}-{stop}.npz"
    if destination.is_file():
        return
    totals = None
    draws = []
    for d in range(start, stop):
        chosen = f["pool"] if not size else np.random.default_rng([20261114, fold, size, d]).choice(f["pool"], size, replace=False)
        y = evaluate(f, chosen)
        if totals is None:
            totals = np.zeros_like(y)
        totals += y
        draws.append(y.sum(axis=0))
    temp = destination.with_name(f".{destination.stem}.{os.getpid()}.npz")
    np.savez_compressed(temp, rows=f["ev"], ratios=f["ratios"], site=totals, draw=np.asarray(draws))
    os.replace(temp, destination)


def main():
    global _fold, _kernel
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--world", required=True, choices=WORLD_NAMES)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--kernel", required=True, type=Path)
    ap.add_argument("--stage", choices=("pilot", "core", "main"), required=True)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    _kernel = native(args.kernel)
    planner_check(_kernel)
    with np.load(args.root/"prepared"/(args.world + ".npz"), allow_pickle=False) as archive:
        data = dict(archive)
    high = args.world in WORLD_NAMES[:8]
    if args.stage == "pilot":
        sizes, count = (30,), 1
    elif args.stage == "core" or args.world == "flat":
        sizes, count = (0, 30), 200
    else:
        sizes, count = (0,) + (HIGH if high else (10, 30, 100)), 200 if high else 20
    phase = "pilot" if args.stage == "pilot" else "blocks"
    for target in TARGETS:
        out = args.root/phase/args.world/target
        out.mkdir(parents=True, exist_ok=True)
        active = sizes if target != "h2fast" else tuple(n for n in sizes if n == 0)
        for k in range(3):
            todo = []
            for size in active:
                draws = count if size else 1
                for first in range(0, draws, 10):
                    last = min(draws, first+10)
                    if not (out / f"f{k}-n{size}-d{first}-{last}.npz").is_file():
                        todo.append((out, k, size, first, last))
            if not todo:
                continue
            _fold = make_fold(data, target, k)
            with mp.get_context("fork").Pool(min(args.jobs, len(todo))) as pool:
                for _ in pool.imap_unordered(block, todo):
                    pass
            print(args.world, target, "fold", k, "finished", len(todo), "blocks", flush=True)
    print("complete", args.stage, args.world, flush=True)


if __name__ == "__main__":
    main()
