"""Prepare E11's frozen bills and the operating exposure visible in each commissioning survey."""
import argparse
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

import x08_evaluate as battery
import x18_h2_evaluate as hydrogen
import x21_transfer as transfer
from x02_fast import HotDispatch
from x05_world import CRF, PACKS, RTE_NEW, SIZES, T_YEARS, as_new
from x16_h2_world import ETA_EL, ETA_FC, FADE_EL, STORE_PER_KW
from x17_h2_labels import simulate
from x23_variants import variant_world
from xcommon import DEFAULT_TARIFF, RUNS, TARIFF, VARIANT, month_of_hour

WORLD_NAMES = ("base", "flat", "rot1", "rot2", "fit034", "fit065", "kappa2", "walk2") + tuple(
    f"ens{i:03d}" for i in range(1, 101))
_world = _solver = _peak = None


def exposure(task):
    global _solver
    row, year, size_index = task
    if _solver is None:
        _solver = HotDispatch(len(_world.p_imp))
    net = _world.net(row, year)
    cycles = _solver.solve(net, _world.p_imp, _world.p_exp, as_new(SIZES[size_index]))[1]
    sizes = np.asarray(hydrogen.SIZES)[None, :]
    _, electrolyser, fuel_cell, _ = simulate(net[None, :], STORE_PER_KW * sizes, sizes, sizes,
                                             np.full_like(sizes, ETA_EL), np.full_like(sizes, ETA_FC),
                                             _world.p_imp, _world.p_exp, _peak)
    return cycles, electrolyser[0], fuel_cell[0]


def read(run, *keys):
    with np.load(RUNS / run / "labels.npz", allow_pickle=False) as archive:
        return {key: archive[key] for key in keys}


def assemble(jobs):
    global _world, _peak
    _world = variant_world()
    _peak = np.isin(month_of_hour()[::24], TARIFF[DEFAULT_TARIFF]["peak_months"])
    v = read("x05_battery", "home_index", "customer", "install", "pack", "j0", "jb")
    x = read("x10_views", "home_index", "grid", "j0_monthly", "jg_monthly")
    c = read("x07_causal", "home_index", "jc")
    channels = read("x20_channels", "home_index", "battery_metered")
    rows = np.arange(len(v["install"]))
    inst = v["install"].astype(int)
    survey = np.maximum(inst - 1, 0)
    for table in (v, x, c, channels):
        np.testing.assert_array_equal(table["home_index"], rows)
    np.testing.assert_array_equal(_world.install, inst)
    np.testing.assert_array_equal(_world.customers, v["customer"])
    np.testing.assert_array_equal(_world.pack, v["pack"])
    cap = np.asarray(SIZES)
    survey_quote = v["j0"][rows, survey, None] - v["jb"][rows, survey]
    b0 = np.argmax(survey_quote - battery.REF_PRICE * CRF * cap, axis=1)
    tasks = list(zip(rows, survey, b0))
    if jobs == 1:
        measured = list(map(exposure, tasks))
    else:
        with mp.get_context("fork").Pool(jobs) as pool:
            measured = pool.map(exposure, tasks)
    cyc = np.array([e[0] for e in measured])
    hel, hfc = (np.stack([e[k] for e in measured]) for k in (1, 2))
    grid = [np.flatnonzero(np.isclose(x["grid"], s)).item() for s in SIZES]
    quote = x["j0_monthly"][:, :, None] - x["jg_monthly"][:, :, grid]
    out = dict(customer=v["customer"], install=inst, survey=survey, order=_world.order,
               survey_cycles=cyc, survey_hours_el=hel, survey_hours_fc=hfc)

    def add(name, initial, cap, j0, jc, monthly_j0, quote, sheet, assumed):
        truth = j0[:, :, None, None] - jc
        t = np.arange(T_YEARS)[None, :]
        age = np.maximum(t - inst[:, None], 0)
        sq = quote[rows[:, None], t, initial[:, None]]
        bills = jc[rows[:, None], t, initial[:, None], age]
        shortfall = sq - (monthly_j0 - bills)
        valid = t >= inst[:, None]
        for array in (sq, shortfall):
            if not np.isfinite(array[valid]).all():
                raise ValueError(f"Incomplete observed settlements for {name}")
        if not (np.isfinite(sheet).all() and np.isfinite(assumed).all()):
            raise ValueError(f"Nonfinite survey prior for {name}")
        for key, value in dict(b0=initial, cap=cap, truth=truth, quote=quote, sheet=sheet, assumed=assumed,
                               S=np.where(valid, sq, 0.0), D=np.where(valid, shortfall, 0.0)).items():
            out[name + "_" + key] = np.ascontiguousarray(value)

    def shares(derivative, size, ref, technology):
        val = np.stack([transfer.channel_values(d[None, :, :], technology)[0, k] for d, k in zip(derivative, size)])
        denom = ref[rows, size, None]
        return np.divide(val, denom, out=np.zeros_like(val), where=denom > 1e-12)

    weights = shares(channels["battery_metered"][rows, survey], b0, survey_quote, "battery")
    sheet = (weights[:, 0] + weights[:, 1]) * 0.4 * cyc / np.array([PACKS[str(s)][2] for s in v["pack"]])
    assumed = sheet + weights[:, 2] * (1 - np.sqrt((RTE_NEW - 0.015) / RTE_NEW))
    add("battery", b0, cap, v["j0"], c["jc"], x["j0_monthly"], quote, sheet, assumed)
    for name, source in transfer.H2_LABELS.items():
        h = read(source, "home_index", "install", "j0", "jc", "jg", "dj", "j0_monthly", "jg_monthly")
        np.testing.assert_array_equal(h["home_index"], rows)
        np.testing.assert_array_equal(h["install"], inst)
        ref = h["j0"][rows, survey, None] - h["jg"][rows, survey, :, -1]
        cap = np.asarray(hydrogen.SIZES)
        initial = np.argmax(ref - hydrogen.REF_PRICE * CRF * cap, axis=1)
        weights = shares(h["dj"][rows, survey], initial, ref, "h2")
        fade = (FADE_EL * hel[rows, initial] + transfer.H2_FADE_FC[name] * hfc[rows, initial]) / 1e5
        sheet = weights[:, 2] * (1 - np.sqrt(1 - fade))
        quote = h["j0_monthly"][:, :, None] - h["jg_monthly"][:, :, :, -1]
        add(name, initial, cap, h["j0"], h["jc"], h["j0_monthly"], quote, sheet, sheet.copy())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    name = VARIANT or "base"
    if name not in WORLD_NAMES:
        raise ValueError(name)
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / (name + ".npz")
    if destination.exists():
        with np.load(destination, allow_pickle=False) as cache:
            if len(cache["customer"]) == 299 and "h2fast_assumed" in cache:
                print("already prepared", name)
                return
        raise ValueError(f"Unexpected existing cache {destination}")
    arrays = assemble(args.jobs)
    partial = destination.with_name(f".{name}.{os.getpid()}.npz")
    np.savez_compressed(partial, **arrays)
    os.replace(partial, destination)
    print("prepared", name, len(arrays["customer"]), destination.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
