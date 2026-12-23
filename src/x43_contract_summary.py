"""Paired household estimates and tables from verified E15 per-site outputs, computed on CREATE."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

def main(project):
    raw=project/"data/derived/nc/e15"
    out=project/"outputs/field_validation/e15"
    out.mkdir(parents=True,exist_ok=True)
    rows=[]; interactions=[]
    def stats(delta,den,weights,mult):
        ok=den>0
        b=(weights@delta)/(weights@den)*mult
        lo,hi=np.quantile(b,[.025,.975])
        return dict(mean=float(mult*delta.sum()/den.sum()),median=float(np.median(mult*delta[ok]/den[ok])),
                    low=float(lo),high=float(hi))
    for world in ("base","flat"):
        parts={}; scores={}
        for share in (0,.5,1):
            with np.load(raw/f"{world}_r{share:g}.npz") as f:
                arr=f["sites"].mean(axis=1)
                if share==0: install=f["install"];ids=f["customer"]
                else:
                    np.testing.assert_array_equal(ids,f["customer"]); np.testing.assert_array_equal(install,f["install"])
            life=15-install;early=np.maximum(0,3-install)
            assert len(set(ids))==299
            weights=np.random.default_rng(20261121).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=2000)
            quantities=[("net",arr[...,0]-arr[...,1],life,1),("operating",arr[...,0],life,1),
                        ("payments",arr[...,1],life,1),("purchases",arr[...,2],np.ones_like(life),100),
                        ("avoidable",arr[...,3],np.ones_like(life),100),("early",arr[...,4],early,1)]
            for rule,name in enumerate(("matched","fast"),1):
                for metric,values,den,mult in quantities:
                    delta=values[:,rule]-values[:,0]
                    row=dict(tariff=world,refund=share,source=name,metric=metric,**stats(delta,den,weights,mult))
                    rows.append(row)
                    if metric=="net": parts[share,name]=delta
                    scores[share,name,metric]=row
                np.testing.assert_allclose(scores[share,name,"net"]["mean"],scores[share,name,"operating"]["mean"]-scores[share,name,"payments"]["mean"],atol=1e-9)
        for name in ("fast","matched"):
            interactions.append(dict(tariff=world,source=name,**stats(parts[1,name]-parts[0,name],life,weights,1)))
    obj=dict(households=len(ids),exposed_home_years=int(life.sum()),bootstrap=2000,rows=rows,interactions=interactions)
    (out/"results.json").write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    with (out/"contrasts.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    def cell(x):
        return f"{x['mean']:.2f} ({x['low']:.2f}, {x['high']:.2f})"
    idx={(r["tariff"],r["refund"],r["source"],r["metric"]):r for r in rows}
    lines=[]
    for world in ("base","flat"):
        for share in (0,.5,1):
            for name in ("matched","fast"):
                fld=lambda m:idx[world,share,name,m]
                values=["TOU" if world=="base" else "Flat",f"{100*share:g}",name,
                        f"{fld('operating')['mean']:.2f}",f"{fld('payments')['mean']:.2f}",cell(fld('net')),
                        f"{fld('purchases')['mean']:.1f}",f"{fld('avoidable')['mean']:.1f}",cell(fld('early'))]
                lines.append(" & ".join(values)+r" \\")
    header=[r"\begin{tabular}{@{}lrlrrrrrr@{}}\toprule",
            r"Tariff & Refund (\%) & Source & Operating & Payments & Net (95\% interval) & Purchases & Avoidable & Early (95\% interval)\\ \midrule"]
    (out/"contract_rows.tex").write_text("\n".join(header+lines+[r"\bottomrule\end{tabular}"])+"\n")
    inter=interactions[0]
    macros={"interaction":inter["mean"],"interactionLo":inter["low"],"interactionHi":inter["high"],
            "fastFull":idx["base",1,"fast","net"]["mean"],"fastFullLo":idx["base",1,"fast","net"]["low"],
            "fastFullHi":idx["base",1,"fast","net"]["high"], "fastHalf":idx["base",.5,"fast","net"]["mean"],
            "flatInteraction":interactions[2]["mean"], "flatLo":interactions[2]["low"], "flatHi":interactions[2]["high"]}
    text="".join(r"\newcommand{\contract"+k+"}{"+f"{v:.2f}"+"}\n" for k,v in macros.items())
    for label,refund,metric,decimals in (("FullPay",1,"payments",2),("FullOp",1,"operating",2),
              ("ZeroBuy",0,"purchases",1),("FullBuy",1,"purchases",1),
              ("ZeroAvoid",0,"avoidable",1),("FullAvoid",1,"avoidable",1)):
        num=idx["base",refund,"fast",metric]["mean"]
        text+=r"\newcommand{\contract"+label+"}{"+f"{num:.{decimals}f}"+"}\n"
    (out/"contract_numbers.tex").write_text(text)
    print("Interaction",interactions,flush=True)
    print("\n".join(lines),flush=True)
if __name__=="__main__":main(Path(sys.argv[1]))
