"""Chronological transfer of a repair-risk model to a later, disjoint off-grid fleet."""
import argparse
import csv
import hashlib
import io
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

DAY=86400
RULES=("spec","level","own_trend","source_level","source_level_trend")


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def write_once(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:raise ValueError(f"Different content at sealed path {path}")
        return
    temp=path.with_name(f".{path.name}.{os.getpid()}")
    temp.write_bytes(data)
    os.replace(temp,path)


def table(path,rows):
    s=io.StringIO(newline="")
    wr=csv.DictWriter(s,list(rows[0]),lineterminator="\n")
    wr.writeheader();wr.writerows(rows)
    write_once(path,s.getvalue().encode())


def json_file(path,obj):
    write_once(path,(json.dumps(obj,indent=2,allow_nan=False,sort_keys=True)+"\n").encode())


def read_table(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def uid(value):
    value=str(value).strip()
    return str(int(value)) if value.isdigit() else value


def date(text):
    for fmt in ("%m/%d/%Y","%Y-%m-%d","%m/%d/%y"):
        try:return datetime.strptime(text.strip(),fmt).date()
        except ValueError:pass
    raise ValueError(f"Unrecognised date format {text!r}")


def allocations(meta):
    with meta.open(encoding="utf-8-sig") as f:
        # Activation and the identifier are the only target metadata used to construct scores.
        dates={uid(r["ID"]):date(r["ACTIVATED"]) for r in csv.DictReader(f)}
    if len(dates)!=1027:raise ValueError("Expected 1,027 distinct battery IDs")
    ordered=sorted(dates.values())
    cut=ordered[2*len(ordered)//3]
    return dates,cut


def read_checked(raw,checks,name):
    path=raw/name
    info=json.loads((checks/("oxford_"+name+".json")).read_text())
    if path.stat().st_size!=info["bytes"] or sha(path)!=info["sha256"]:raise ValueError(name)
    return path


def low_voltage(data,first,stop):
    time,current,voltage=data[:,0],data[:,1],data[:,2]
    valid=(time>=first)&(time<stop)&(current>=.2)&(current<=2)&np.isfinite(voltage)&(voltage>0)
    if not valid.any():return None,0,None
    time=time[valid].astype(np.int64)
    bins=time//300; v=voltage[valid]
    order=np.lexsort((v,bins))
    bins,v=bins[order],v[order]
    group,start,n=np.unique(bins,return_index=True,return_counts=True)
    median=(v[start+(n-1)//2]+v[start+n//2])*.5
    days,begin,size=np.unique(group//288,return_index=True,return_counts=True)
    lows=[np.percentile(median[b:b+s],10) for b,s in zip(begin,size) if s>=5]
    return (float(np.median(lows)) if len(lows)>=7 else None),len(lows),int(time.max())


def extract(p,index):
    raw=p/"data/external/e12/oxford";e=p/"outputs/field_validation/e12";d=p/"data/derived/field_validation/e12"
    dates,_=allocations(read_checked(raw,e/"source_checks","meta_data.csv"))
    zpath=read_checked(raw,e/"source_checks",f"set_{index}.zip")
    rows=[]
    with ZipFile(zpath) as archive:
        for member in archive.namelist():
            if not member.lower().endswith(".npz") or "__MACOSX" in member:continue
            stem=Path(member).stem
            i=uid(stem)
            if i not in dates:
                match=re.search(r"(\d+)$",stem)
                if match:i=uid(match.group(1))
            activation=dates[i]
            epoch=int(datetime.combine(activation,datetime.min.time(),tzinfo=timezone.utc).timestamp())
            with archive.open(member) as ref, np.load(io.BytesIO(ref.read()),allow_pickle=False) as obj:
                data=obj["arr_0"]
            if data.ndim!=2 or data.shape[1]<4 or not np.issubdtype(data.dtype,np.number):
                raise ValueError(f"Unexpected telemetry schema {data.shape} {data.dtype}")
            # UNIX dates are in seconds. Data received after the landmark cannot enter either window.
            if not (1e9<float(data[0,0])<2.1e9):raise ValueError("Unexpected timestamp units")
            early,n0,t0=low_voltage(data,epoch+336*DAY,epoch+364*DAY)
            recent,n1,t1=low_voltage(data,epoch+392*DAY,epoch+420*DAY)
            latest=max([v for v in (t0,t1) if v is not None],default=None)
            assert latest is None or latest<epoch+420*DAY
            ok=early is not None and recent is not None
            rows.append(dict(id=i,activation=activation.isoformat(),early_days=n0,recent_days=n1,
                             latest_epoch_used="" if latest is None else latest,eligible=int(ok),
                             x=12-recent if ok else "",d=early-recent if ok else ""))
    if not rows:raise ValueError(f"Empty archive {index}")
    table(d/"features"/f"{index}.csv",rows)
    print("feature shard",index,len(rows),flush=True)


def end_status(row,start):
    repair=str(row["IN_REPAIR_SYSTEM"]).strip()
    repaired=repair.lower() not in ("","nan","nat","na","none","null")
    alive=str(row["STILL_ALIVE"]).strip().lower()
    if alive not in ("true","false","0","1","0.0","1.0"):raise ValueError("Unrecognised alive flag")
    if (alive in ("true","1","1.0"))==repaired:raise ValueError("Repair date and survival flag disagree")
    if repaired:
        when=date(repair)
        if when<=start:return "prior_repair"
        return "case" if when<=start+timedelta(days=120) else "control"
    end=date(row["ACTIVATED"])+timedelta(days=int(float(row["Lifetime"])))
    if end<start:return "prior_end"
    return "control" if end>=start+timedelta(days=120) else "censored"


def fit(values,y):
    centre=values.mean(axis=0);sd=values.std(axis=0)
    sd[sd==0]=1
    z=(values-centre)/sd
    def objective(coefs):
        pred=coefs[0]+z@coefs[1:]
        err=expit(pred)-y
        return np.logaddexp(0,pred).sum()-np.dot(y,pred)+.5*np.dot(coefs[1:],coefs[1:]),np.r_[err.sum(),z.T@err+coefs[1:]]
    est=minimize(objective,np.zeros(z.shape[1]+1),jac=True,method="L-BFGS-B",
                 options=dict(ftol=1e-14,gtol=1e-8,maxiter=400))
    if not est.success:raise ValueError(est.message)
    return dict(centre=centre.tolist(),sd=sd.tolist(),coefficients=est.x.tolist())


def fleet_score(values,model):
    z=(values-np.asarray(model["centre"]))/model["sd"]
    b=np.asarray(model["coefficients"])
    return expit(b[0]+z@b[1:])


def get_scores(values,models):
    x,delta=values.T
    own=x+120/56*delta
    return dict(spec=np.zeros(len(x)),level=x,own_trend=own,
                source_level=fleet_score(values[:,:1],models["level"]) if models else x,
                source_level_trend=fleet_score(values,models["both"]) if models else own)


def predict(p):
    e=p/"outputs/field_validation/e12";d=p/"data/derived/field_validation/e12"
    meta=read_checked(p/"data/external/e12/oxford",e/"source_checks","meta_data.csv")
    lock_info=json.loads((e/"protocol_lock.json").read_text())
    if sha(e/"protocol_e12.md")!=lock_info["sha256"]:raise ValueError("Protocol lock mismatch")
    dates,cut=allocations(meta);lock_day=cut+timedelta(days=420)
    features=[r for n in range(11) for r in read_table(d/"features"/f"{n}.csv")]
    all_ids=[r["id"] for r in features]
    if len(all_ids)!=len(set(all_ids)) or set(all_ids)!=set(dates):raise ValueError("Archive IDs do not partition metadata")
    feats={r["id"]:r for r in features if r["eligible"]=="1"}
    all_src={i for i,day in dates.items() if day<cut}
    mature={i for i in all_src if dates[i]+timedelta(days=540)<lock_day}
    src=[]
    with meta.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            i=uid(row["ID"])
            if i not in mature or i not in feats:continue
            state=end_status(row,dates[i]+timedelta(days=420))
            if state in ("case","control"):src.append((i,int(state=="case")))
    src.sort()
    target=sorted(i for i in feats if i not in all_src)
    def matrix(ids):return np.array([[float(feats[i][k]) for k in ("x","d")] for i in ids],dtype=float).reshape(-1,2)
    y=np.array([v for i,v in src]); v=matrix([i for i,_ in src])
    models={}
    if len(y)>=30 and min((y==1).sum(),(y==0).sum())>=5:
        models={"level":fit(v[:,:1],y),"both":fit(v,y)}
    source_scores=get_scores(v,models)
    thresholds={k:float(np.percentile(s,80)) if len(s) else None for k,s in source_scores.items()}
    test_scores=get_scores(matrix(target),models)
    rows=[]
    for j,i in enumerate(target):
        rows.append(dict(id=i,predict_on=(dates[i]+timedelta(days=420)).isoformat(),
                         **{k:float(test_scores[k][j]) for k in RULES}))
    prediction=d/"sealed_predictions.csv"
    table(prediction,rows)
    info=dict(protocol_sha256=lock_info["sha256"],prediction_sha256=sha(prediction),source_cut=cut.isoformat(),
              lock_day=lock_day.isoformat(),source_candidates=len(all_src),mature_source_candidates=len(mature),
              fitted_sources=len(y),source_positives=int(y.sum()),source_negatives=int((y==0).sum()),used_donor=bool(models),
              source_id_sha256=hashlib.sha256("\n".join(i for i,_ in src).encode()).hexdigest(),
              target_candidates=len(dates)-len(all_src),forecasted=len(rows),models=models,thresholds=thresholds)
    json_file(e/"prediction_lock.json",info)
    print("sealed",len(rows),sha(prediction),"sources",len(y),flush=True)


def auc(pos,neg):
    n=len(pos)
    return float((rankdata(np.r_[pos,neg])[:n].sum()-n*(n+1)/2)/(n*len(neg)))


def evaluate(p):
    e=p/"outputs/field_validation/e12";d=p/"data/derived/field_validation/e12"
    lock=json.loads((e/"prediction_lock.json").read_text())
    pred=d/"sealed_predictions.csv"
    if sha(pred)!=lock["prediction_sha256"]:raise ValueError("Target scores differ from the sealed predictions")
    meta=read_checked(p/"data/external/e12/oxford",e/"source_checks","meta_data.csv")
    forecasts={r["id"]:r for r in read_table(pred)}
    population=[];observed=[];states={}
    for r in read_table(meta):
        i=uid(r["ID"]);active=date(r["ACTIVATED"])
        if active<date(lock["source_cut"]):continue
        state=end_status(r,active+timedelta(days=420))
        has=i in forecasts
        key=("forecast_" if has else "missing_features_")+state
        states[key]=states.get(key,0)+1
        if not has or state.startswith("prior_"):continue
        f=forecasts[i]
        if f["predict_on"]!=(active+timedelta(days=420)).isoformat():raise ValueError("Wrong forecast origin")
        population.append((state,f))
        if state!="censored":observed.append((state,f))
    y=np.array([state=="case" for state,f in observed],dtype=bool)
    scores=np.array([[float(f[k]) for k in RULES] for state,f in observed],dtype=float).reshape(-1,len(RULES))
    pos=scores[y];neg=scores[~y]
    measure=[]
    for col,k in enumerate(RULES):
        threshold=lock["thresholds"][k]
        flagged=[s for s,f in population if threshold is not None and float(f[k])>threshold]
        measure.append(dict(rule=k,auc=auc(pos[:,col],neg[:,col]) if len(pos) and len(neg) else None,
                            alerts=len(flagged),alert_cases=flagged.count("case"),alert_controls=flagged.count("control"),
                            alert_censored=flagged.count("censored")))
    delta=None
    if len(pos) and len(neg):
        rng=np.random.default_rng(20261119);bt=[]
        for _ in range(2000):
            ap=pos[rng.integers(len(pos),size=len(pos))];an=neg[rng.integers(len(neg),size=len(neg))]
            bt.append(auc(ap[:,-1],an[:,-1])-auc(ap[:,2],an[:,2]))
        lo,hi=np.percentile(bt,[2.5,97.5])
        delta=dict(estimate=measure[-1]["auc"]-measure[2]["auc"],lo=float(lo),hi=float(hi),supports_gain=bool(lo>0))
    json_file(e/"repairs.json",dict(prediction_sha256=sha(pred),source_cut=lock["source_cut"],lock_day=lock["lock_day"],
             target_candidates=lock["target_candidates"],coverage=states,at_risk_forecast=len(population),complete=len(y),
             cases=len(pos),controls=len(neg),rules=measure,paired_auc_difference=delta))
    print("repairs scored",len(pos),len(neg),"paired",delta,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("project",type=Path)
    ap.add_argument("stage",choices=("features","predict","score"))
    ap.add_argument("index",nargs="?",type=int)
    a=ap.parse_args()
    if a.stage=="features":extract(a.project,a.index)
    elif a.stage=="predict":predict(a.project)
    else:evaluate(a.project)
