"""E25, addendum: the example household's battery in all four periods. WORLD_SPEC section 31.11.

Replays the pair chosen in section 31.7. The four bills must equal the stored ones; no new bill is produced.
Usage: python e25_schedule.py PROJECT_ROOT
"""
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

import e22_link as e22
from e21_clean import to_json
from e25_figures import KNOWN, nearest_pair, read, sha, stored_energy, write

ARMS, PERIODS = ("kin", "own", "blend", "known"), ("July", "October", "January", "April")


def plan(rec, arm):
    world = e22.TankWorld31()
    a = int(np.flatnonzero(world.customers == int(float(rec["home"])))[0])
    size = int(world.size0[a])
    net, out = world.net(a, 0), world.service(a, 0) + e22.leak(world.loss(a, size, 0))
    models = {k: dict(eta=float(rec[k + "_alpha"]) ** -.5, par=float(rec[k + "_beta"])) for k in (arm, "known")}
    truth = dict(eb=7., pb=3.5, et=e22.capacity_kwh(size), pt=e22.ELEMENT_KW[size], **models["known"])
    prog = e22.Programme(e22.HORIZON, True, True, models[arm]["eta"])
    bill = len(e22.STARTS) * e22.DAYS * e22.TARIFF[e22.DEFAULT_TARIFF]["supply_per_day"]
    kept = []
    for start in e22.STARTS:
        window = e22.interval(net, out, world.p_imp, world.p_exp, start, e22.HOURS)
        raw, flows, _, credit = e22.roll_plan(prog, *window, truth, models[arm], e22.HOURS)
        bill += raw - credit
        kept.append((stored_energy(flows, truth["eta"]), window[4][:e22.HOURS]))
    if abs(bill - float(rec[arm + "_bill_aud"])) > 1e-6:
        raise SystemExit(f"Not reproduced, nothing written: the bill of {arm}")
    return kept


if __name__ == "__main__":
    base = Path(sys.argv[1]) / "outputs/field_validation"
    out = base / "e25"
    if (out / "schedule.json").exists():
        raise SystemExit("Existing schedule: refusing to run.")
    if sha(base / "e22/pairs.csv") != KNOWN["e22/pairs.csv"]:
        raise SystemExit("Unexpected input")
    first = json.loads((out / "results.json").read_text(encoding="utf-8"))["household"]
    pairs = read(base / "e22/pairs.csv")
    rec = pairs[nearest_pair(pairs)]
    if (int(float(rec["home"])), rec["act"]) != (first["home"], first["act"]):
        raise SystemExit("Another household than in section 31.7")
    kept = dict(zip(ARMS, Parallel(n_jobs=4)(delayed(plan)(rec, a) for a in ARMS)))
    rows = [dict(period=name, hour=h, price=kept["kin"][w][1][h], **{a: kept[a][w][0][h] for a in ARMS})
            for w, name in enumerate(PERIODS) for h in range(e22.HOURS)]
    write(out / "schedule_all.csv", rows)
    gap = {f"{a}_less_kin": {name: np.array([abs(r[a] - r["kin"]) for r in rows if r["period"] == name]) for name in PERIODS}
           for a in ("own", "known")}
    result = dict(protocol="WORLD_SPEC section 31.11", household=first["home"], battery=first["act"],
                  gap_kwh={k: dict(mean=np.concatenate(list(v.values())).mean(), largest={n: x.max() for n, x in v.items()},
                                   mean_by_period={n: x.mean() for n, x in v.items()}) for k, v in gap.items()},
                  one_price={n: len({r["price"] for r in rows if r["period"] == n}) == 1 for n in PERIODS},
                  files={"schedule_all.csv": sha(out / "schedule_all.csv")})
    payload = json.dumps(result, default=to_json, indent=2, allow_nan=False) + "\n"
    with (out / "schedule.json").open("x", encoding="utf-8") as f:
        f.write(payload)
    print(payload, "E25 schedule complete", flush=True)
