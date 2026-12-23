"""Independent measurements for E11. Only aggregated outputs leave the project share."""
import argparse
import csv
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


def save_json(path, value):
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(tmp, path)


def save_table(path, rows):
    with path.with_name(f".{path.name}.{os.getpid()}").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(out.name, path)


def stats(values):
    x = np.asarray(values, dtype=float)
    return dict(n=len(x), mean=float(np.mean(x)), median=float(np.median(x)),
                q25=float(np.quantile(x,.25)), q75=float(np.quantile(x,.75))) if len(x) else dict(n=0)


def confirmed_files(dataset, root, output):
    folder = root / dataset["name"] / dataset["record"]
    files, receipts = [], []
    for entry in dataset["files"]:
        path = folder / entry["file"]
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "md5").hexdigest()
        if digest != entry["md5"]:
            raise ValueError(f"Source checksum mismatch for {path.name}")
        receipts.append(dict(file=path.name, bytes=path.stat().st_size, md5=digest))
        files.append(path)
    save_table(output/"verified_files.csv", receipts)
    return files


def month_bins(first, last):
    tz = ZoneInfo("Australia/Sydney")
    start = datetime.fromtimestamp(float(first), tz)
    year, month = start.year, start.month
    limits, names = [], []
    while True:
        boundary = int(datetime(year, month, 1, tzinfo=tz).timestamp())
        limits.append(boundary)
        if boundary > last:
            return np.asarray(limits), names
        names.append(f"{year:04}-{month:02}")
        year, month = (year+1,1) if month == 12 else (year,month+1)


def act_device(path):
    names = ("original index","load power (kW)","solar power (kW)","battery power (kW)","battery SoC (kWh)")
    with path.open(encoding="utf-8-sig") as src:
        header = next(csv.reader(src))
        data = np.genfromtxt(src, delimiter=",", usecols=[header.index(c) for c in names], ndmin=2)
    t,load,pv,batt,soc = data.T
    dt = np.diff(t)
    time_ok = np.isfinite(dt) & (dt>0) & (dt<=450)
    ok = time_ok & np.all(np.isfinite(data[:-1]),axis=1) & np.all(np.isfinite(data[1:]),axis=1)
    if np.any(dt[np.isfinite(dt)] < 0):
        raise ValueError(f"Out-of-order timestamps in {path.name}")
    power = (batt[1:]+batt[:-1])*.5
    ds = np.diff(soc)
    valid = ok & (np.abs(power)>0.05)
    corr = np.nan
    if valid.sum() >= 30:
        rate = ds[valid]*3600/dt[valid]
        if np.std(rate)>0 and np.std(power[valid])>0:
            corr = np.corrcoef(power[valid],rate)[0,1]
    signed = np.isfinite(corr) and abs(corr)>=.2
    site = path.stem.split("id_")[-1]
    desc = dict(site=site, samples=len(t), adjacent_intervals=len(dt), valid_intervals=int(ok.sum()),
                cadence_300s=int((dt==300).sum()), nonpositive_intervals=int((dt<=0).sum()),
                long_gap_intervals=int((dt>450).sum()), missing_value_pairs=int((time_ok & ~ok).sum()),
                sign_correlation=float(corr) if np.isfinite(corr) else "", positive_means_charge=(int(corr>0) if signed else ""),
                calendar_months=0, covered_months=0, eligible_months=0, mean_loss_pct="", median_loss_pct="")
    boundaries, labels = month_bins(np.nanmin(t), np.nanmax(t))
    months = np.searchsorted(boundaries,t[:-1],side="right")-1
    months = np.clip(months,0,len(labels)-1)
    # A sample at next-month midnight closes the current month. Do not bridge an off-grid boundary.
    ok &= t[1:]<=boundaries[months+1]
    desc["calendar_months"] = len(labels)
    hours = dt/3600
    load_e = (load[:-1]+load[1:])*.5*hours
    pv_e = (pv[:-1]+pv[1:])*.5*hours
    sign = 1 if signed and corr>0 else -1
    cp = np.maximum(sign*batt,0)
    dp = np.maximum(-sign*batt,0)
    charge = (cp[1:]+cp[:-1])*.5*hours
    discharge = (dp[1:]+dp[:-1])*.5*hours
    rows, properties = [], []
    for im, month in enumerate(labels):
        take = ok & (months==im)
        covered = float(dt[take].sum()/(boundaries[im+1]-boundaries[im]))
        if covered > 1.000001:
            raise ValueError("Overlapping records inflate calendar coverage")
        loads = float(load_e[take].sum())
        eligible = bool(signed and covered>=.8 and loads>0)
        c,d,delta = (float(a[take].sum()) for a in (charge,discharge,ds))
        ratio = 100*(c-d-delta)/loads if eligible else ""
        desc["covered_months"] += int(covered>=.8)
        desc["eligible_months"] += int(eligible)
        if eligible:
            properties.append(ratio)
        solar = float(pv_e[take].sum())
        rows.append(dict(site=site, month=month, coverage=covered, eligible=int(eligible),
                         load_kwh=loads, pv_kwh=solar, charge_kwh=c if signed else "",
                         discharge_kwh=d if signed else "", soc_change_kwh=delta,
                         reconstructed_net_import_kwh=loads-solar+c-d if signed else "",loss_pct=ratio))
    if properties:
        desc["mean_loss_pct"],desc["median_loss_pct"] = float(np.mean(properties)),float(np.median(properties))
    return desc,rows


def australia(files, output):
    devices, months = [], []
    for path in files:
        site, summary = act_device(path)
        devices.append(site)
        months.extend(summary)
    save_table(output/"devices.csv", devices)
    save_table(output/"months.csv", months)
    valid = [r for r in months if r["eligible"]]
    result = dict(sites=len(devices), sign_unresolved=sum(r["positive_means_charge"]=="" for r in devices),
                  positive_means_charge=sum(r["positive_means_charge"]==1 for r in devices),
                  calendar_site_months=len(months), covered_site_months=sum(r["coverage"]>=.8 for r in months),
                  sites_with_eligible_months=sum(r["eligible_months"]>0 for r in devices),
                  eligible_months=len(valid), signed_loss_pct_per_month=stats([r["loss_pct"] for r in valid]),
                  median_monthly_loss_pct_per_site=stats([r["median_loss_pct"] for r in devices if r["eligible_months"]]),
                  negative_loss_months=sum(r["loss_pct"]<0 for r in valid),
                  independent_grid_meter=False, common_cadence_seconds=300, gap_limit_seconds=450,
                  timezone="Australia/Sydney", sign_min_n=30, sign_min_abs_correlation=.2)
    return result


PORTS = ("P_pan","P_imp","P_des","P_pila","P_viv","P_exp","P_car","P_elec","P_comp","P_pur")


def spain(files, output):
    stamps, markers, values = [], [], []
    with files[0].open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream,delimiter=";"):
            stamps.append(datetime.fromisoformat(row["datetime"]))
            markers.append((row["Breaks"] or "").strip().upper())
            values.append([float(row[k]) if row[k].strip() else np.nan for k in PORTS])
    v = np.array(values)
    markers = np.asarray(markers)
    dt = np.diff(np.array(stamps,dtype="datetime64[s]")).astype(float)
    within = (markers[1:]!="OPEN") & (markers[:-1]!="CLOSE")
    contiguous = within & (dt>0) & (dt<=10)
    complete = contiguous & np.isfinite(v[:-1]).all(axis=1) & np.isfinite(v[1:]).all(axis=1)
    rows = []
    for j,k in enumerate(PORTS):
        valid = contiguous & np.isfinite(v[:-1,j]) & np.isfinite(v[1:,j])
        energy = (v[1:,j]+v[:-1,j])*.5*dt/3.6e6
        above = (v[:,j]>50).astype(float)
        hours = (above[1:]+above[:-1])*.5*dt/3600
        rows.append(dict(port=k,valid_hours=float(dt[valid].sum()/3600),
                         energy_kwh=float(energy[valid].sum()), above_50w_hours=float(hours[valid].sum()),
                         common_energy_kwh=float(energy[complete].sum())))
    save_table(output/"ports.csv",rows)
    # Grid balance on identical usable intervals; listed auxiliary or conversion losses can remain.
    balance = (v[:,:4].sum(axis=1)-v[:,4:].sum(axis=1))
    totals = {r["port"]:r["common_energy_kwh"] for r in rows}
    residual = sum(totals[k] for k in PORTS[:4])-sum(totals[k] for k in PORTS[4:])
    measured = (balance[1:]+balance[:-1])*.5*dt/3.6e6
    np.testing.assert_allclose(measured[complete].sum(),residual,atol=1e-6)
    return dict(samples=len(v),start=min(stamps).isoformat(),end=max(stamps).isoformat(),
                calendar_span_hours=(max(stamps)-min(stamps)).total_seconds()/3600,
                opens=int((markers=="OPEN").sum()), closes=int((markers=="CLOSE").sum()),
                boundary_pairs=int((~within).sum()), long_gap_pairs=int((within & (dt>10)).sum()),
                nonpositive_pairs=int((within & (dt<=0)).sum()), contiguous_pairs=int(contiguous.sum()),
                incomplete_port_pairs=int((contiguous & ~complete).sum()),
                common_hours=float(dt[complete].sum()/3600),
                signed_port_balance_kwh=float(residual), net_grid_import_kwh=totals["P_imp"]-totals["P_exp"],
                residual_w_on_common_intervals=stats(((balance[:-1]+balance[1:])*.5)[complete]),
                energy_and_hours=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset",required=True,choices=("act_nextgen","de_figgener","es_novales"))
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a = ap.parse_args()
    dataset = next(d for d in json.loads(a.manifest.read_text()) if d["name"]==a.dataset)
    out = a.out/a.dataset
    out.mkdir(parents=True,exist_ok=True)
    files = confirmed_files(dataset,a.root,out)
    if a.dataset=="de_figgener":
        from x34_germany import germany
        result = germany(files,out)
    else:
        result = (australia if a.dataset=="act_nextgen" else spain)(files,out)
    save_json(out/"summary.json",result)
    print("verified, analysed",a.dataset,len(files),flush=True)


if __name__=="__main__":
    main()
