"""Draw the NC main figure from paired household contrasts on CREATE."""
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def main(project):
    out=project/"outputs/field_validation/e15"
    doc=json.loads((out/"results.json").read_text())
    lookup={(r["refund"],r["metric"]):r for r in doc["rows"] if r["source"]=="fast" and r["tariff"]=="base"}
    def plot(ax,key,color,label,mark,shift):
        rows=[lookup[q,key] for q in (0,.5,1)]
        y=np.array([r["mean"] for r in rows])
        err=[y-np.array([r["low"] for r in rows]),np.array([r["high"] for r in rows])-y]
        ax.errorbar(np.arange(3)+shift,y,yerr=err,label=label,fmt=mark+"-",lw=1.45,ms=5,
                    color=color,capsize=3,elinewidth=1.0)
    with plt.rc_context({"pdf.fonttype":42,"font.size":9,"axes.spines.right":False,"axes.spines.top":False}):
        fig,axes=plt.subplots(1,2,figsize=(7.2,3.05),layout="constrained")
        a,b=axes
        plot(a,"operating","#267466","Operating savings","o",-.05)
        plot(a,"payments","#B05A32","Payments after refunds","s",.05)
        plot(a,"net","#303747","Net savings","D",0)
        plot(b,"purchases","#574582","All purchases","o",-.03)
        plot(b,"avoidable","#AC6236","Avoidable purchases","s",.03)
        for ax,title in zip(axes,["a   Value of the borrowed trend","b   Additional purchases"]):
            ax.set_title(title,loc="left",fontweight="bold",fontsize=10.5)
            ax.set_xticks([0,1,2],["0%","50%","100%"])
            ax.set_xlim(-.25,2.25);ax.axhline(0,lw=.7,color="#808080")
            ax.set_xlabel("Remaining payments refunded")
            ax.legend(frameon=False,fontsize=8,loc="upper left")
            ax.grid(axis="y",alpha=.15)
        a.set_ylabel("Difference (A$ per exposed home-year)")
        b.set_ylabel("Difference per 100 homes")
        a.set_ylim(-13,47);b.set_ylim(-10,240)
        fig.savefig(out/"fig_contract.pdf",bbox_inches="tight")
        plt.close(fig)
if __name__=="__main__":main(Path(sys.argv[1]))
