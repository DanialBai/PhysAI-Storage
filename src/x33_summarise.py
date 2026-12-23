"""Verify all three folds before exporting compact paired E11 results."""
import argparse
import csv
import gzip
import os
from pathlib import Path

import numpy as np

from x05_world import PRICES
from x32_prepare import WORLD_NAMES
from x32_score import HIGH, METHODS, TARGETS


def save_rows(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    temp = path.with_name(f".{path.name}.{os.getpid()}")
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(temp, "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def collect(folder, size, count, n):
    site = draws = None
    seen = np.zeros(n, dtype=int)
    ratio = np.full((n, 2), np.nan)
    for fold in range(3):
        previous = None
        for start in range(0, count, 10):
            end = min(count, start + 10)
            with np.load(folder/f"f{fold}-n{size}-d{start}-{end}.npz", allow_pickle=False) as b:
                rows = b["rows"]
                if start == 0:
                    seen[rows] += 1
                    previous = rows
                    ratio[rows] = b["ratios"]
                else:
                    np.testing.assert_array_equal(rows, previous)
                    np.testing.assert_allclose(b["ratios"], ratio[rows], equal_nan=True)
                values, runs = b["site"], b["draw"]
                if len(runs) != end-start:
                    raise ValueError("Missing paired draw")
                np.testing.assert_allclose(values.sum(axis=0), runs.sum(axis=0), rtol=1e-10, atol=1e-6)
                if site is None:
                    site = np.zeros((n,) + values.shape[1:])
                    draws = np.zeros((count,) + values.shape[1:])
                site[rows] += values / count
                draws[start:end] += runs
    if not np.all(seen == 1):
        raise ValueError("Every held-out site must appear once")
    return site, draws, ratio


def sums(y):
    return np.stack((y[..., 0]-y[..., 1], y[..., 4], y[..., 0], y[..., 1], y[..., 2], y[..., 3]), axis=-1)


def analyse(world, target, ntrain, nrep, data, site, draws, ratios, rng, detailed):
    n = len(site)
    life = 15 - data["install"]
    early = np.maximum(0, 3-data["install"])
    den = np.stack((life, early, life, life, np.ones(n), np.ones(n)), axis=1)
    totals = den.sum(axis=0)
    names = ("net_per_year", "early_per_year", "operating_per_year", "commitment_per_year",
             "purchases_per_home", "avoidable_per_home")
    base = dict(world=world, target=target, train_sites=ntrain or "pool", draws=nrep)
    donors = [t for t in TARGETS if t != target]
    labels = [m if m[-1] not in "01" else m[:-1]+"_"+donors[int(m[-1])] for m in METHODS]
    h = sums(site.mean(axis=1))
    d = sums(draws.mean(axis=1))
    # Row weights for paired resampling of held-out sites. The same draw applies to both policies.
    weights = rng.multinomial(n, np.full(n, 1/n), size=2000).astype(float)
    den_boot = np.einsum("ij,jk->ik",weights,den,optimize=False)
    if not np.all(den_boot>0):
        raise ValueError("Empty bootstrap exposure")
    sampled = [np.flatnonzero(weights[k]) for k in (0,999,1999)]
    for k,ids in zip((0,999,1999),sampled):
        np.testing.assert_allclose((den[ids]*weights[k,ids,None]).sum(axis=0), den_boot[k])
    order = [(2,1), (3,2), (1,0), (2,0)]
    for s in range(2):
        borrow, adapt, gate = 4+2*s, 5+2*s, 8+s
        order.extend([(borrow,2), (borrow,1), (borrow,0), (adapt,2), (adapt,borrow), (gate,2)])
    contrasts = []
    for a, b in order:
        diff = h[:, a] - h[:, b]
        boot = np.einsum("ij,jk->ik",weights,diff,optimize=False) / den_boot
        if not np.isfinite(boot).all():
            raise ValueError("Non-finite resampled outcome")
        for k,ids in zip((0,999,1999),sampled):
            np.testing.assert_allclose(boot[k],(diff[ids]*weights[k,ids,None]).sum(axis=0)/den_boot[k],atol=1e-10)
        np.testing.assert_allclose((d[:,a]-d[:,b]).mean(axis=0),diff.sum(axis=0),atol=1e-6)
        bounds = np.percentile(boot, [2.5,97.5], axis=0)
        variability = np.percentile((d[:,a]-d[:,b])/totals, [5,95], axis=0)
        rec = dict(**base, rule=labels[a], reference=labels[b])
        for i, label in enumerate(names):
            rec[label] = diff[:,i].sum()/totals[i]
            rec[label+"_lo"], rec[label+"_hi"] = bounds[:,i]
            rec[label+"_draw05"], rec[label+"_draw95"] = variability[:,i]
        contrasts.append(rec)
    price_rows = []
    for pi, price in enumerate(PRICES):
        v = sums(site[:,pi]).sum(axis=0)/totals
        for j, label in enumerate(labels):
            price_rows.append(dict(**base, price=price, rule=label, **dict(zip(names, v[j]))))
    classification, home_metrics = [], []
    for s, donor in enumerate(donors):
        r = ratios[:,s]
        # Nonpositive denominators are encoded as NaN at scoring time.
        beneficial = np.isfinite(r) & (r >= .5) & (r <= 1.25)
        harmful = np.isfinite(r) & (r >= 2.)
        for title, take in (("benefit",beneficial),("harm",harmful),("abstain",~(beneficial|harmful))):
            for metric, positive in ((0,life>0),(1,early>0)):
                ok = take & positive
                diff = h[:,4+2*s,metric] - h[:,0,metric]
                d0 = den[:,metric]
                tol = 1e-6*d0
                classification.append(dict(**base, source=donor, flag=title, outcome=names[metric],
                    homes=int(ok.sum()), eligible_homes=int(positive.sum()), positive=int((ok & (diff>tol)).sum()),
                    negative=int((ok & (diff < -tol)).sum()), ties=int((ok & (np.abs(diff)<=tol)).sum()),
                    gain_per_year=diff[ok].sum()/d0[ok].sum() if ok.any() else ""))
    if detailed:
        for i in range(n):
            for j, label in enumerate(labels):
                home_metrics.append(dict(**base, customer=int(data["customer"][i]), rule=label, life_years=int(life[i]),
                    early_years=int(early[i]), net_total=h[i,j,0], early_value=h[i,j,1], operating=h[i,j,2],
                    commitment=h[i,j,3], purchases=h[i,j,4], avoidable=h[i,j,5]))
    return contrasts, price_rows, classification, home_metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--world", required=True, choices=WORLD_NAMES)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--core", action="store_true")
    a = ap.parse_args()
    with np.load(a.root/"prepared"/(a.world+".npz"), allow_pickle=False) as f:
        data = {key:f[key] for key in ("install","customer")}
    high = a.world in WORLD_NAMES[:8]
    sizes = (0,30) if a.core or a.world=="flat" else (0,)+(HIGH if high else (10,30,100))
    out = a.out/("core" if a.core else "worlds")/a.world
    out.mkdir(parents=True, exist_ok=True)
    tables = [[],[],[],[]]
    for target in TARGETS:
        for ntrain in sizes if target!="h2fast" else (0,):
            nrep = (200 if high else 20) if ntrain else 1
            site,draw,ratio = collect(a.root/"blocks"/a.world/target, ntrain,nrep,len(data["install"]))
            stats = analyse(a.world,target,ntrain,nrep,data,site,draw,ratio,
                            np.random.default_rng([20261119,WORLD_NAMES.index(a.world),TARGETS.index(target),ntrain]),
                            a.world in ("base","flat") and ntrain in (0,30))
            for store,rows in zip(tables,stats):
                store.extend(rows)
    for name,rows in zip(("contrasts","by_price","forecast","home_metrics"),tables):
        if rows:
            save_rows(out/(name+".csv.gz"),rows)
    print("verified and summarised", a.world, list(map(len,tables)),flush=True)


if __name__=="__main__":
    main()
