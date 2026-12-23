"""Create timing-only lists of comparable operating windows at the common grid meter."""
import argparse
import csv
import re
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc

SITES=("Avista","ENW","EPRI_LFP1","EPRI_LFP2","EPRI_LFP3","EPRI_NMC1","EPRI_NMC2","EPRI_VRF1","OPALCO","PSE","SnoPUDMESA1","SnoPUDMESA2")
FLOW={"Avista","SnoPUDMESA2","EPRI_VRF1"}
COLS=("HoursElapsed","Meter","Power","SOC","QualityFlag")
FIELDS=("site","family","charge_start","charge_end","discharge_start","discharge_end","charge_class","discharge_class")

def field(batch,name):return batch.column(batch.schema.get_field_index(name))
def vector(batch,name):return field(batch,name).to_numpy(zero_copy_only=False)
def extract(path):
    grid=[];aggregate=[];strings=[];names=set()
    with pa.memory_map(str(path),"r") as handle:
        order=ipc.open_file(handle).schema.names
        opts=ipc.IpcReadOptions(included_fields=sorted(order.index(n) for n in COLS))
        reader=ipc.open_file(handle,options=opts)
        for k in range(reader.num_record_batches):
            batch=reader.get_batch(k)
            meter=field(batch,"Meter")
            if pa.types.is_dictionary(meter.type):meter=pc.cast(meter,pa.string())
            group=sorted(set(pc.unique(meter).to_pylist())-{None})
            names.update(group)
            g=batch.filter(pc.equal(meter,"PGCP"))
            if g.num_rows:
                grid.append((vector(g,"HoursElapsed"),vector(g,"Power"),vector(g,"SOC"),
                             pc.fill_null(field(g,"QualityFlag"),True).to_numpy(zero_copy_only=False)))
            for kinds,buf in [([m for m in group if m=="PDC"],aggregate),
                               ([m for m in group if re.fullmatch(r"PDC[0-9].*",m)],strings)]:
                if not kinds:continue
                sub=batch.filter(pc.is_in(meter,value_set=pa.array(kinds)))
                t=vector(sub,"HoursElapsed");s=vector(sub,"SOC")
                good=(~pc.fill_null(field(sub,"QualityFlag"),True).to_numpy(zero_copy_only=False))&np.isfinite(s)&(s>=0)&(s<=1)
                if not np.any(good):continue
                times,index=np.unique(t[good],return_inverse=True)
                buf.append((times,np.bincount(index,weights=s[good]),np.bincount(index)))
    if not grid:return None,"no PGCP meter",sorted(names)
    t,p,s,bad=[np.concatenate([part[j] for part in grid]) for j in range(4)]
    if len(t)<2 or np.any(np.diff(t)<=0):raise ValueError(path.name+" grid clock")
    if np.any(np.isfinite(s)&~bad):
        sensor="PGCP"
    else:
        groups=aggregate if aggregate else strings
        if not groups:return None,"no unflagged system SOC or DC string SOC",sorted(names)
        need=1 if aggregate else int(np.ceil(sum(bool(re.fullmatch(r"PDC[0-9].*",m)) for m in names)/2))
        num=np.zeros(len(t));cnt=np.zeros(len(t))
        for times,ss,nn in groups:
            pos=np.searchsorted(t,times)
            ok=pos<len(t);ok[ok]=t[pos[ok]]==times[ok]
            np.add.at(num,pos[ok],ss[ok]);np.add.at(cnt,pos[ok],nn[ok])
        s=np.divide(num,cnt,out=np.full_like(num,np.nan),where=cnt>=need)
        sensor="PDC" if aggregate else "mean DC string SOC"
    return (t,p,s,bad),sensor,sorted(names)

def locate(t,p,s,bad,site):
    valid=np.isfinite(t)&np.isfinite(p)&np.isfinite(s)&(s>=0)&(s<=1)&~bad
    dt=np.diff(t);step=np.median(dt[dt>0])
    edges=valid[1:]&valid[:-1]&(dt<=min(3*step*1.01,5/60))&(np.abs(np.diff(s))<=.05+1e-10)
    block=np.r_[0,np.cumsum(~edges)]
    ix=np.flatnonzero(valid&((s<=.35)|(s>=.65)))
    if len(ix)<3:return []
    high=s[ix]>=.65
    cut=np.r_[0,1+np.flatnonzero((np.diff(block[ix])!=0)|(high[1:]!=high[:-1])),len(ix)]
    left,right=ix[cut[:-1]],ix[cut[1:]-1]
    def crossing(i,j,soc):
        return t[i]+(t[j]-t[i])*(soc-s[i])/(s[j]-s[i])
    def leg(i,j,start,end,direction):
        if j<=i+1:return None
        t0=crossing(i,i+1,start);t1=crossing(j-1,j,end)
        if not .15<=t1-t0<=12:return None
        pp=p[i+1:j]
        active=pp[np.abs(pp)>=.02]
        if not len(active) or np.mean(active*direction>0)<.90:return None
        rate=float(np.median(np.abs(active)))
        if not .05<=rate<=1.25:return None
        return float(t0),float(t1),int(np.searchsorted([.25,.60],rate,side="right"))
    windows=[]
    for k in range(len(left)-2):
        if s[left[k]]>.35 or block[left[k]]!=block[left[k+2]]:continue
        up=leg(right[k],left[k+1],.35,.65,-1)
        down=leg(right[k+1],left[k+2],.65,.35,1)
        if up and down and down[1]-up[0]<=36:
            windows.append((site,"flow" if site in FLOW else "lithium",up[0],up[1],down[0],down[1],up[2],down[2]))
    return windows

def main():
    ap=argparse.ArgumentParser();ap.add_argument("project",type=Path);ap.add_argument("index",type=int);a=ap.parse_args()
    p=a.project;site=SITES[a.index];raw=p/"data/external/pnnl_epri/22947521";out=p/"data/derived/nc/pnnl_windows"
    out.mkdir(parents=True,exist_ok=True)
    data,reason,meters=extract(raw/(site+".feather"))
    windows=[]
    if data is not None:
        t,power,soc,bad=data;windows=locate(*data,site)
        if windows:np.savez_compressed(out/(site+".npz"),t=t,p=power)
    with (out/(site+".csv")).open("w",newline="") as f:
        w=csv.writer(f);w.writerow(FIELDS);w.writerows(windows)
    import json
    (out/(site+".json")).write_text(json.dumps(dict(site=site,rows=len(windows),sensor=reason,meters=meters),indent=2)+"\n")
    print(site,reason,len(windows),flush=True)
if __name__=="__main__":main()
