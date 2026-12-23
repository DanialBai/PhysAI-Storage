#!/usr/bin/env python3
"""X22 (E4, the counter-example) --- a borrowed slope on a hot-water tank.

Between the battery and the hydrogen unit a fleet's slope can be handed over
(x21): in both the hidden condition is a law of age. A tank's hidden condition
is a level, its own at every home (E3b). This module does to the tank what x21
does to the other two and scores it with the tank's own evaluation (x14),
unchanged: thermal world 3.1, a home restoring only to its own size, three
folds, the setting E3b adopted.

WHAT IS BORROWED
    The scalar slope of each source fleet in the monthly view: the share of
    the as-new quote its shortfall grows by in a year (read from x21's
    summary, the mean over its folds). A tank rule believes a leak as a factor
    on the size's limit; the borrowed slope is taken as the yearly growth of
    that factor.

    In channel coordinates there is nothing to hand over: neither the battery
    nor the hydrogen unit ages in the self-discharge channel, so the borrowed
    rate is zero and the rule is `base`.

THE RULES ADDED (name@source), each beside the rule of x14 it is compared with
    xs     the limit, growing by the borrowed slope                  against base
    xso    this tank's own idle nights for the level, the borrowed
           slope from the age at which they were read                against own
    xsf    the tank fleet's idle nights for the level of a first
           tank (least squares given the slope), the borrowed slope  against fleet
    A restored tank is believed to leak its limit growing by the borrowed
    slope in all three.

x14's rules are scored in the same pass and must come back exactly as in
data/runs/x15_tank_same_folds3. Nothing in x14 is edited: this module swaps
its list of rules and its belief function for the duration of one run, in
this process only (so the homes are scored one after another).

Writes data/runs/x22_tank_transfer/summary.json and report.txt.
Run:  conda run --no-capture-output -n fleet python src/x22_tank_transfer.py
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import x14_tank_evaluate as TK
from x05_world import T_YEARS
from x12_tank_world import PRICES
from xcommon import RUNS

RUN = "x22_tank_transfer"
WORLD = "3.1"
REFERENCE = "x15_tank_same_folds3"
TRANSFER = "x21_transfer"
FOLDS = 3
NAMES = ("xs", "xso", "xsf")
AGAINST = {"xs": "base", "xso": "own", "xsf": "fleet"}
BETA = {}                                                    # source -> borrowed slope, filled in main()
_x14_beliefs = TK.beliefs


def beliefs(rule, hm, t, first, b, a0, rec, model):
    """x14's beliefs for x14's rules; the three borrowed ones here."""
    if "@" not in rule:
        return _x14_beliefs(rule, hm, t, first, b, a0, rec, model)
    name, _, s = rule.partition("@")
    beta = BETA[s]
    K = T_YEARS - t
    q = t - 1
    NS, RATED = len(hm["cap"]), hm["rated"]
    ages = np.arange(K, dtype=float)
    held = a0 + ages
    new = np.repeat((1.0 + beta * ages)[None, :], NS, axis=0)
    fk = 1.0 + beta * held                                      # xs, and the others while they have nothing to read
    if name == "xso" and len(rec["f"]):
        fk = np.median(rec["f"]) + beta * (held - float(np.mean(rec["age"])))
    elif name == "xsf" and first and model is not None and s in model.get("xlevel", {}):
        fk = model["xlevel"][s] + beta * held
    Rn = -np.stack([TK.quote(hm, q, si, RATED[si] * new[si]) for si in range(NS)])
    Rk = -TK.quote(hm, q, b, RATED[b] * np.maximum(fk, 0.0))
    if not (np.isfinite(Rn).all() and np.isfinite(Rk).all()):
        raise FloatingPointError(f"belief of {rule} is not finite (tank row {hm['row']}, year {t})")
    return Rn, Rk


def add_levels(models, pool):
    """The fleet's level for a first tank under each borrowed slope: the least-squares level given the
    slope, from the same yearly medians x14's fleet line is fitted to."""
    for t, m in models.items():
        rows = [(age, np.median(f)) for h in pool for (s_, age, f) in h["nights"] if s_ <= t - 1]
        if len(rows) >= TK.MIN_FLEET:
            age = np.array([x[0] for x in rows], dtype=float)
            fac = np.array([x[1] for x in rows])
            m["xlevel"] = {s: float(fac.mean() - beta * age.mean()) for s, beta in BETA.items()}
    return models


def main():
    t0 = time.perf_counter()
    S = json.loads((RUNS / TRANSFER / "summary.json").read_text())
    for s in ("battery", "h2", "h2fast"):
        BETA[s] = float(S["targets"][s]["knowledge"]["monthly"]["fleets"][s]["beta"])
    extra = tuple(f"{n}@{s}" for s in BETA for n in NAMES)
    label_run, module, cls, _ = TK.WORLDS[WORLD]
    L = np.load(RUNS / label_run / "labels.npz", allow_pickle=False)
    L = {k: L[k] for k in L.files}
    T = getattr(__import__(module), cls)()
    assert np.array_equal(L["tank_index"], np.arange(T.n)) and np.allclose(L["factor"], T.factor)
    homes = {r: TK.home_data(L, T, r, "same") for r in range(T.n)}

    def record_of(rows_):                                        # x14's own: every pool home keeps the tank it started with
        pool_ = []
        for r in rows_:
            hm = homes[r]
            rows = []
            for s in range(hm["inst"], T_YEARS):
                f = TK.read_nights(hm, s, True, hm["s0"], s - hm["inst"])
                if len(f):
                    rows.append((s, s - hm["inst"], f))
            pool_.append(dict(inst=hm["inst"], nights=rows, heat=[hm["hf"][hm["inst"] + age, age] for age in range(T_YEARS - hm["inst"])]))
        return pool_

    place = {int(site): k for k, site in enumerate(T.W.order)}   # x14's folds
    ranked = sorted(range(T.n), key=lambda r: place[int(T.site[r])])
    fold_of = {r: k % FOLDS for k, r in enumerate(ranked)}
    splits = [([r for r in ranked if fold_of[r] == k], [r for r in ranked if fold_of[r] != k]) for k in range(FOLDS)]

    old = (TK.RULES, TK.CONTRASTS, TK.beliefs)
    TK.RULES = TK.RULES + extra
    TK.CONTRASTS = TK.CONTRASTS + tuple((f"{n}@{s}", AGAINST[n]) for s in BETA for n in NAMES) + tuple((f"xs@{s}", "own") for s in BETA)
    TK.beliefs = beliefs
    try:
        step, loop, ev, first = [], [], [], None
        for k, (ev_k, pool_k) in enumerate(splits):
            pool_rec = record_of(pool_k)
            models = add_levels(TK.fit_fleet(pool_rec), pool_rec)
            for r in ev_k:
                s_, l_ = TK.score_home(homes[r], models, PRICES)
                step += s_
                loop += l_
            ev += ev_k
            if first is None:
                first = (models, pool_rec, pool_k)
            print(f"[x22] fold {k + 1} of {FOLDS}: pool {len(pool_k)}, scored {len(ev_k)}, {time.perf_counter() - t0:.0f} s", flush=True)
        out = TK.summarise(step, loop, first[0], first[1], PRICES, len(ev), len(first[2]))
        text = TK.report(out)
    finally:
        TK.RULES, TK.CONTRASTS, TK.beliefs = old

    # ---- x14's rules must come back as E3b recorded them
    ref = json.loads((RUNS / REFERENCE / "summary.json").read_text())
    worst = max(abs(out["closed_loop"]["all"][r]["above_truth"] - ref["closed_loop"]["all"][r]["above_truth"]) for r in ref["rules"])
    c = out["closed_loop"]["all"]
    base = c["base"]["above_truth"]
    table = {}
    for s in BETA:
        for n in NAMES:
            rule, other = f"{n}@{s}", AGAINST[n]
            con = out["contrasts"][f"{rule}_minus_{other}"]
            table[rule] = dict(slope=BETA[s], above_truth=c[rule]["above_truth"], ci95=c[rule]["ci95_truth"],
                               removed=1.0 - c[rule]["above_truth"] / base, against=other,
                               against_above_truth=c[other]["above_truth"], saves=con["saves"], saves_ci95=con["ci95"])
    out.update(run=RUN, world=WORLD, menu="same", folds=FOLDS, borrowed_slopes=dict(BETA), borrowed_from=TRANSFER,
               transfer=table, x14_rules_differ_from_reference_by=float(worst), reference=REFERENCE,
               seconds=time.perf_counter() - t0)
    lines = [text, "", f"BORROWED SLOPES (from {TRANSFER}, monthly view): " + "  ".join(f"{s} {100 * b:.2f}% a year" for s, b in BETA.items()),
             f"{'rule':>12}{'above truth':>13}{'removed':>9}   against          saves (paired)"]
    for rule, d in table.items():
        lines.append(f"{rule:>12}{d['above_truth']:>13.2f}{100 * d['removed']:>8.0f}%   {d['against']:<6} {d['against_above_truth']:6.2f}   "
                     f"{d['saves']:+.2f} [{d['saves_ci95'][0]:+.2f},{d['saves_ci95'][1]:+.2f}]")
    lines.append(f"x14's rules against {REFERENCE}: largest difference in cost above truth {worst:.1e}")
    text = "\n".join(lines)
    d = RUNS / RUN
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=2))
    (d / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[x22] {out['seconds']:.0f} s, written to {d}")
    return 0 if worst < 1e-9 else 1


if __name__ == "__main__":
    sys.exit(main())
