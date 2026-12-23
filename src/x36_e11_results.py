"""Draw and tabulate the CREATE summaries without opening a raw archive or scoring any policies."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from x34_field import save_table


def read(folder,name):
    with gzip.open(folder/(name+".csv.gz"),"rt",newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    p=ap.parse_args().folder
    rows=read(p,"contrasts")
    donors={"battery":"h2","h2":"battery"}
    metrics=("early_per_year","net_per_year")
    selected=[]
    for r in rows:
        if r["world"] not in ("base","flat") or r["train_sites"] not in ("30","pool"): continue
        if r["reference"] not in ("sheet","local","zero"):continue
        keys=["world","target","train_sites","draws","rule","reference"]
        keys += [m+s for m in metrics for s in ("","_lo","_hi","_draw05","_draw95")]
        keys += ["operating_per_year","commitment_per_year","purchases_per_home","avoidable_per_home"]
        selected.append({k:r[k] for k in keys})
    save_table(p/"key_comparisons.csv",selected)
    groups=defaultdict(list)
    for r in rows:
        if r["world"].startswith("ens"):
            groups[(r["target"],r["train_sites"],r["rule"],r["reference"])].append(r)
    ensemble=[]
    for (target,size,rule,ref),worlds in groups.items():
        if len(worlds)!=100:raise ValueError("Incomplete ensemble")
        for m in metrics:
            v=[float(r[m]) for r in worlds]
            ensemble.append(dict(target=target,train_sites=size,rule=rule,reference=ref,metric=m,worlds=len(worlds),
                                 positive=int(np.sum(np.array(v)>1e-9)),negative=int(np.sum(np.array(v)<-1e-9)),
                                 low_above_zero=sum(float(r[m+"_lo"])>1e-9 for r in worlds),
                                 high_below_zero=sum(float(r[m+"_hi"])< -1e-9 for r in worlds),
                                 p05=float(np.percentile(v,5)),median=float(np.median(v)),p95=float(np.percentile(v,95))))
    save_table(p/"ensemble_comparisons.csv",ensemble)
    fig,axes=plt.subplots(2,2,figsize=(9.4,6.1),sharex=True,layout="constrained")
    for col,(target,donor) in enumerate(donors.items()):
        for row,m in enumerate(metrics):
            ax=axes[row,col]
            other_label = "Slow-fade hydrogen source" if target=="battery" else "Battery source"
            for rule,color,label in [(f"borrow_{donor}","#08675f",other_label),("borrow_h2fast","#ae4e22","Fast-fade hydrogen source")]:
                base=sorted((r for r in rows if r["world"]=="base" and r["target"]==target and r["reference"]=="sheet"
                             and r["rule"]==rule and r["train_sites"]!="pool"),key=lambda r:int(r["train_sites"]))
                xs=[int(r["train_sites"]) for r in base]
                vals=[float(r[m]) for r in base]
                ax.fill_between(xs,[float(r[m+"_lo"]) for r in base],[float(r[m+"_hi"]) for r in base],color=color,alpha=.13)
                ax.plot(xs,vals,"o-",color=color,ms=3,lw=1.5,label=label)
                varied=sorted((r for r in ensemble if r["target"]==target and r["reference"]=="sheet" and
                               r["rule"]==rule and r["metric"]==m and r["train_sites"]!="pool"),key=lambda r:int(r["train_sites"]))
                ax.plot([int(r["train_sites"]) for r in varied],[r["median"] for r in varied],ls=":",lw=1.4,color=color)
            ax.axhline(0,lw=.8,color="0.30")
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",lw=.45,alpha=.27)
            ax.set_xscale("log")
            ax.set_xticks([5,10,30,75,150],labels=["5","10","30","75","150"])
            if row==0:
                ax.set_title(("Battery" if target=="battery" else "Slow-fade hydrogen")+" target")
                ax.legend(loc="upper left",fontsize=8,frameon=False)
            if col==0:ax.set_ylabel(("First three decision years" if row==0 else "Full decision horizon")+"\nA$ / exposed home-year")
            if row==1:ax.set_xlabel("Target training homes")
    fig.legend(handles=[Line2D([],[],color=".3",marker="o",markersize=3,label="Time-of-use base case"),
                        Patch(facecolor=".75",alpha=.6,label="95% paired bootstrap interval"),
                        Line2D([],[],color=".3",linestyle=":",label="Median of 100 perturbed scenarios")],
               loc="outside lower center",ncol=3,fontsize=8,frameon=False)
    fig.suptitle("Decision value gained or lost relative to target specifications",fontsize=14)
    for suffix in ("pdf","png"):
        fig.savefig(p/("decision_value."+suffix),dpi=170,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
