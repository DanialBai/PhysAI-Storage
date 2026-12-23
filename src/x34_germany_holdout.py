"""Forecast the last capacity test using only information available at the preceding test."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from x34_field import save_json, save_table, stats
from x34_germany import daily_values, excel_date, slope, workbook


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    results=a.out
    release=a.raw/"12091223/Metadata_and_Code.zip"
    with ZipFile(release) as z:
        path=next(x for x in z.namelist() if x.endswith("Metadata_Systems.xlsx"))
        rows=workbook(BytesIO(z.read(path)))["Metadata"]
    nominal={int(r["A"]):r["B"] for r in rows[1:]}
    tests={i:[] for i in nominal}
    source=next((a.raw/"s41560-024-01620-9").glob("*MOESM2_ESM.xlsx"))
    with source.open("rb") as stream:
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
    rows=workbook(source,select={"Fig 8 a)-d)"})["Fig 8 a)-d)"]
    for r in rows[1:]:
        if all(isinstance(r.get(k),(int,float)) for k in ("A","B","D")):
            i=int(r["B"])
            tests[i].append((excel_date(r["A"]),100*r["D"]/nominal[i]))
    days={i:daily_values(v) for i,v in tests.items()}
    pairs=[]
    for i,history in days.items():
        if len(history)<3:continue
        (start,level),(end,y)=history[-2:]
        others=[[r for r in v if r[0]<start] for j,v in days.items() if j!=i]
        betas=[slope(v) for v in others if len(v)>=2]
        if not betas:continue
        n=(end-start).days
        pairs.append(dict(site=i,observed_target_test_days=len(history)-1,donors=len(betas),forecast_origin=start.isoformat(),
                          outcome_date=end.isoformat(),horizon_days=n,hold_error_pp=abs(level-y),
                          own_error_pp=abs(level+n*slope(history[:-1])-y),
                          donor_error_pp=abs(level+n*np.mean(betas)-y)))
    if pairs:save_table(results/"last_test_devices.csv",pairs)
    diff=[r["donor_error_pp"]-r["hold_error_pp"] for r in pairs]
    save_json(results/"last_test_summary.json",dict(available_sites=len(days),sites_with_three_tests=sum(len(v)>=3 for v in days.values()),
            fully_paired=len(pairs), forecast_horizon_days=stats([r["horizon_days"] for r in pairs]),
            hold_error_pp=stats([r["hold_error_pp"] for r in pairs]),own_error_pp=stats([r["own_error_pp"] for r in pairs]),
            donor_error_pp=stats([r["donor_error_pp"] for r in pairs]),donor_minus_hold_error_pp=stats(diff),
            donor_beats_hold=int(sum(v<0 for v in diff)),donor_beats_own=int(sum(r["donor_error_pp"]<r["own_error_pp"] for r in pairs)),
            data_sha256=digest,source="Supplementary Data 1, Fig 8 a)-d)"))
    print("last-test validation",len(pairs),"eligible of",len(days))


if __name__=="__main__":
    main()
