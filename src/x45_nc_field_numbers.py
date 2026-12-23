"""Typeset the counts and all locked field errors in the manuscript and supplement."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

def receipt(path,url):
    with path.open("rb") as f: sha=hashlib.file_digest(f,"sha256").hexdigest()
    return dict(file=path.name,url=url,bytes=path.stat().st_size,sha256=sha)
def main(project):
    out=project/"outputs/field_validation/e14"
    get=lambda f:json.loads((out/f).read_text())
    ferc=get("financial_feasibility.json");win=get("window_results.json")
    lock=get("window_predictions.json")
    if ferc["passed_named_panel"] or any(r[2]!="total" for r in ferc["unknown_named_rows"]):
        raise ValueError("Financial eligibility or interpretation changed")
    if win["n_scored"]!=len(win["rows"]):raise ValueError("Scored cohort")
    metrics=win["errors_pp"]; r=win["rows"]; families={"Avista","EPRI_VRF1","SnoPUDMESA2"}
    result={"finSites":ferc["named_three_year_sites"],"finUtilities":ferc["three_year_utilities"],
            "fieldSites":win["total_systems"],"fieldN":len(r),"fieldWindows":win["n_windows"],
            "fieldFlow":sum(x["site"] in families for x in r),"fieldLi":sum(x["site"] not in families for x in r),
            "fieldWon":sum(x["errors_pp"]["source"]<x["errors_pp"]["hold"] for x in r),
            "fieldOwnWon":sum(x["errors_pp"]["source"]<x["errors_pp"]["own"] for x in r),
            "minDay":f"{min(x['days'] for x in r):.0f}","maxDay":f"{max(x['days'] for x in r):.0f}",
            "overOne":sum(x["observed"]>1 for x in r)}
    for key in ("hold","own","source"):
        for stat in ("mean","median"):result[key+stat.title()]=f"{metrics[key][stat]:.2f}"
    lines=[]
    for row in r:
        e=row["errors_pp"]; ps=row["predicted"];fc=next(f for f in lock["forecasts"] if f["site"]==row["site"])
        vals=[row["site"].replace("_",r"\_"),str(len(fc["donors"])),f"{row['days']:.1f}",f"{100*row['observed']:.1f}",
              *(f"{e[k]:.2f}" for k in ("hold","own","source"))]
        lines.append(" & ".join(vals)+r" \\")
    header=[r"\begin{tabular}{@{}lrrrrrr@{}}\toprule",
            r"Target & Donors & Days ahead & Observed (\%) & Persistence & Own trend & Borrowed trend\\ \midrule"]
    (out/"window_rows.tex").write_text("\n".join(header+lines+[r"\bottomrule\end{tabular}"])+"\n")
    (out/"field_numbers.tex").write_text("".join(r"\newcommand{\nc"+k+"}{"+str(v)+"}\n" for k,v in result.items()))
    meta=project/"data/external/pnnl_epri/22947521/record.json"
    fercmeta=next((project/"data/external/us_eia_pudl").glob("*/zenodo_record.json"))
    (out/"metadata_receipts.json").write_text(json.dumps([receipt(meta,"https://zenodo.org/api/records/22947521"),
        receipt(fercmeta,"https://zenodo.org/api/records/24119965")],indent=2)+"\n")
if __name__=="__main__":main(Path(sys.argv[1]))
