"""Lock target forecasts on elapsed record clocks. Scoring opens later window ratios separately."""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from e14_windows import SITES

def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def records(folder):
    table={}
    for site in SITES:
        with (folder/(site+".csv")).open() as f:
            series=[]
            for row in csv.DictReader(f):
                for key in ("charge_start","charge_end","discharge_start","discharge_end"):
                    row[key]=float(row[key])
                row["stratum"]=(int(row["charge_class"]),int(row["discharge_class"]))
                series.append(row)
        table[site]=series
    return table

class Ratios:
    def __init__(self,folder):
        self.folder=folder; self.data={}; self.history=[]
    def get(self,row):
        site=row["site"]
        if site not in self.data:
            with np.load(self.folder/(site+".npz"),allow_pickle=False) as f:self.data[site]=(f["t"],f["p"])
        time,power=self.data[site]
        def net(start,end):
            i=np.searchsorted(time,start,side="right");j=np.searchsorted(time,end,side="left")
            t=np.r_[start,time[i:j],end]
            p=np.r_[np.interp(start,time,power),power[i:j],np.interp(end,time,power)]
            return float(np.sum(np.diff(t)*(p[1:]+p[:-1])*.5))
        q=-net(row["charge_start"],row["charge_end"]); d=net(row["discharge_start"],row["discharge_end"])
        self.history.append([site,row["discharge_end"]])
        return d/q if q>0 and d>0 and np.isfinite(q+d) else None

def influences(series,anchor):
    return [r for r in series if r["stratum"]==anchor["stratum"] and r["discharge_end"]<=anchor["discharge_end"]]

def change(first,last,values):
    a=values.get(first);b=values.get(last)
    if a is None or b is None:return None
    return (b-a)/(last["discharge_end"]-first["discharge_end"])

def lock(project):
    out=project/"outputs/field_validation/e14";folder=project/"data/derived/nc/pnnl_windows"
    path=out/"window_predictions.json"
    if path.exists():raise FileExistsError("Forecast lock already exists")
    panel=records(folder);rates=Ratios(folder);forecasts=[]
    for site,windows in panel.items():
        for i,anchor in enumerate(windows):
            moment=anchor["discharge_end"]
            older=[r for r in windows[:i] if r["stratum"]==anchor["stratum"] and r["discharge_end"]<=moment-14*24]
            if not older:continue
            sources=[]
            for ds,series in panel.items():
                if not series or series[0]["family"]==anchor["family"]:continue
                prior=influences(series,anchor)
                if len(prior)>=2 and prior[-1]["discharge_end"]-prior[0]["discharge_end"]>=14*24:
                    sources.append((ds,prior[0],prior[-1]))
            if not sources:continue
            begin=len(rates.history)
            source_slopes=[(ds,change(first,last,rates)) for ds,first,last in sources]
            source_slopes=[(ds,b) for ds,b in source_slopes if b is not None]
            own=change(older[-1],anchor,rates);last=rates.get(anchor)
            if any(t>moment for _,t in rates.history[begin:]):raise ValueError("Source look-ahead")
            forecasts.append(dict(site=site,anchor=moment,stratum=list(anchor["stratum"]),last=last,
                                  own=own,source=float(np.median([b for _,b in source_slopes])) if source_slopes else None,
                                  donors=[ds for ds,b in source_slopes],predecessor=older[-1]["discharge_end"]))
            break
    doc=dict(protocol_sha256=sha(out/"operating_protocol.md"),forecast_clocks="elapsed hours in each site record",
             per_site_windows={s:len(a) for s,a in panel.items()},input_sha256={s:sha(folder/(s+".csv")) for s in SITES},forecasts=forecasts)
    with path.open("x") as f:json.dump(doc,f,indent=2,allow_nan=False);f.write("\n")
    (out/"window_lock.sha256").write_text(sha(path)+"\n")
    print("Locked",len(forecasts),"forecasts",sha(path),flush=True)

def score(project):
    out=project/"outputs/field_validation/e14";folder=project/"data/derived/nc/pnnl_windows"
    result_path=out/"window_results.json"
    if result_path.exists():raise FileExistsError("Score already exists")
    src=out/"window_predictions.json"
    if sha(src)!=(out/"window_lock.sha256").read_text().strip():raise ValueError("Invalid lock")
    lock=json.loads(src.read_text());panel=records(folder);rates=Ratios(folder);results=[];censored=[]
    for fc in lock["forecasts"]:
        site=fc["site"]; t=fc["anchor"]
        if sha(folder/(site+".csv"))!=lock["input_sha256"][site]:raise ValueError("Inventory changed")
        future=[r for r in panel[site] if list(r["stratum"])==fc["stratum"] and r["charge_start"]>=t+30*24 and r["discharge_end"]<=t+365*24]
        if not future:
            censored.append(dict(site=site,reason="no complete matched future window in range"));continue
        row=future[0];obs=rates.get(row);gap=row["discharge_end"]-t
        if obs is None or any(fc[k] is None for k in ("last","own","source")):
            censored.append(dict(site=site,reason="nonpositive or missing energy ratio"));continue
        predictions={"hold":fc["last"],"own":fc["last"]+fc["own"]*gap,"source":fc["last"]+fc["source"]*gap}
        results.append(dict(site=site,days=gap/24,observed=obs,predicted=predictions,
                            errors_pp={k:abs(v-obs)*100 for k,v in predictions.items()}))
    metrics={k:dict(mean=float(np.mean([r["errors_pp"][k] for r in results])),median=float(np.median([r["errors_pp"][k] for r in results]))) for k in ("hold","own","source")} if results else {}
    data=dict(lock_sha256=sha(src),total_systems=len(SITES),window_systems=sum(v>0 for v in lock["per_site_windows"].values()),
              n_windows=sum(lock["per_site_windows"].values()),n_locked=len(lock["forecasts"]),n_scored=len(results),
              sites=[json.loads((folder/(s+".json")).read_text()) for s in SITES],rows=results,censored=censored,errors_pp=metrics)
    with result_path.open("x") as f:json.dump(data,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps({k:v for k,v in data.items() if k!="sites"},indent=1))
if __name__=="__main__":
    args=argparse.ArgumentParser();args.add_argument("stage",choices=["lock","score"]);args.add_argument("project",type=Path)
    a=args.parse_args()
    (lock if a.stage=="lock" else score)(a.project)
