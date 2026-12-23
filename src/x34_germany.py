"""Read original numeric cells from Figgener et al.'s release and figure source data."""
import calendar
import hashlib
import re
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import numpy as np

from x34_field import save_table, stats


XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
LINK = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def workbook(src, limit=None, select=None):
    with ZipFile(src) as book:
        root = ET.fromstring(book.read("xl/workbook.xml"))
        rels = {x.get("Id"):x.get("Target") for x in ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))}
        def string(cell):
            return "".join(t.text or "" for t in cell.iter(XML+"t"))
        strings = [string(it) for it in ET.fromstring(book.read("xl/sharedStrings.xml"))] if "xl/sharedStrings.xml" in book.namelist() else []
        sheets = {}
        for sh in root.iter(XML+"sheet"):
            if select and sh.get("name") not in select:
                continue
            name = rels[sh.get(LINK)]
            name = name.lstrip("/") if name.startswith("/") else "xl/"+name
            rows = []
            with book.open(name) as f:
                for _,row in ET.iterparse(f,events=("end",)):
                    if row.tag!=XML+"row":
                        continue
                    fields = {}
                    for c in row.iter(XML+"c"):
                        col = re.sub(r"[0-9]+$","",c.get("r"))
                        t = c.get("t")
                        v = c.findtext(XML+"v",default="")
                        if t=="s":
                            v = strings[int(v)]
                        elif t=="inlineStr":
                            v = string(c)
                        elif v and t not in ("str","e","b"):
                            v = float(v)
                        if v!="":
                            fields[col] = v
                    rows.append(fields)
                    row.clear()
                    if limit and len(rows)>=limit:
                        break
            sheets[sh.get("name")] = rows
        return sheets


def excel_date(serial):
    # Both publisher workbooks use the Excel 1900 date system.
    return (datetime(1899,12,30)+timedelta(days=float(serial))).date()


def anniversary(date):
    return date.replace(year=date.year+2, day=min(date.day,calendar.monthrange(date.year+2,date.month)[1]))


def daily_values(records):
    by_date = {}
    for date,value in records:
        by_date.setdefault(date,[]).append(value)
    return sorted((date,float(np.mean(v))) for date,v in by_date.items())


def slope(records):
    days = np.array([(d-records[0][0]).days for d,v in records],dtype=float)
    vals = np.array([v for d,v in records])
    days -= days.mean()
    return float(np.dot(days,vals-vals.mean())/np.dot(days,days))


def germany(files, output):
    metadata = next(p for p in files if p.name=="Metadata_and_Code.zip")
    with ZipFile(metadata) as z:
        def table(name):
            member = next(m for m in z.namelist() if m.endswith("/"+name+".xlsx"))
            return next(iter(workbook(BytesIO(z.read(member))).values()))
        systems, schedule = table("Metadata_Systems"),table("Capacity_Tests")
    attach = metadata.parent.parent/"s41560-024-01620-9"
    supplementary = next(attach.glob("*MOESM2_ESM.xlsx"))
    fig = workbook(supplementary,select={"Fig 8 a)-d)"})["Fig 8 a)-d)"]
    if fig[0].get("D")!="Capacity_Ah" or systems[0].get("B")!="Capacity_nominal_in_Ah":
        raise ValueError("Unexpected capacity units")
    publications = []
    for f in sorted(attach.glob("*.xlsx")):
        with f.open("rb") as stream:
            digest=hashlib.file_digest(stream,"sha256").hexdigest()
        publications.append(dict(file=f.name,bytes=f.stat().st_size,sha256=digest,
                source_url="https://static-content.springer.com/esm/art%3A10.1038%2Fs41560-024-01620-9/MediaObjects/"+f.name))
    save_table(output/"publication_sources.csv",publications)
    installed, nominal, chemistry = {}, {}, {}
    for r in systems[1:]:
        i=int(r["A"])
        installed[i]=datetime.fromtimestamp(r["M"],ZoneInfo("Europe/Berlin")).date()
        nominal[i]=r["B"]
        chemistry[i]=r["K"]
    scheduled = {i:[] for i in installed}
    for r in schedule[1:]:
        if "B" in r and "A" in r:
            scheduled[int(r["B"])].append(excel_date(r["A"]))
    measured = {i:[] for i in installed}
    matched = {i:0 for i in installed}
    unmatched = {i:0 for i in installed}
    age_diffs = []
    for r in fig[1:]:
        if not all(isinstance(r.get(k),(int,float)) for k in ("A","B","D")):
            continue
        i = int(r["B"])
        date = excel_date(r["A"])
        if r["D"]<=0 or nominal[i]<=0:
            raise ValueError("Non-positive measured or nominal capacity")
        age_diffs.append(abs((date-installed[i]).days/365.25 - r["G"]))
        if any(abs((date-d).days)<=2 for d in scheduled[i]):
            matched[i] += 1
        else:
            unmatched[i] += 1
        measured[i].append((date,100*r["D"]/nominal[i]))
    by_unit = {i:daily_values(records) for i,records in measured.items()}
    early = {i:[r for r in records if installed[i]<=r[0]<anniversary(installed[i])] for i,records in by_unit.items()}
    late = {i:[r for r in records if r[0]>=anniversary(installed[i])] for i,records in by_unit.items()}
    months = {}
    for path in files:
        if path.name.startswith("Data_ID_"):
            with ZipFile(path) as z:
                months[int(path.stem.rsplit("_",1)[1])] = len([f for f in z.namelist() if f.lower().endswith(".csv")])
    devices, forecasts = [], []
    for i, first in early.items():
        cutoff = anniversary(installed[i])
        donors = {j:[v for v in records if v[0]<cutoff] for j,records in early.items() if j!=i}
        betas = [slope(r) for r in donors.values() if len(r)>=2]
        own_possible = len(first)>=2 and bool(late[i])
        eligible = own_possible and bool(betas)
        rec = dict(site=i, chemistry=chemistry[i], installed=installed[i].isoformat(), early_cutoff=cutoff.isoformat(),
                   archive_months=months[i], scheduled_tests=len(scheduled[i]), capacity_points=len(measured[i]),
                   matched_test_dates=matched[i], date_unmatched=unmatched[i], early_test_days=len(first),
                   late_test_days=len(late[i]), mature_donors=len(betas), own_vs_hold_eligible=int(own_possible),
                   three_way_eligible=int(eligible), hold_mae_pp="", own_mae_pp="", donor_mae_pp="")
        if own_possible:
            last,val = first[-1]
            estimates = [("hold",0.),("own",slope(first))]
            if eligible:
                estimates.append(("donor",float(np.mean(betas))))
            for name,rate in estimates:
                errors=[]
                for date,y in late[i]:
                    prediction=val+(date-last).days*rate
                    errors.append(abs(prediction-y))
                    forecasts.append(dict(site=i,rule=name,forecast_origin=cutoff.isoformat(),outcome_date=date.isoformat(),
                                          months_since_install=round((date-installed[i]).days/30.4375,2),
                                          absolute_error_pp=errors[-1]))
                rec[name+"_mae_pp"]=float(np.mean(errors))
        devices.append(rec)
    save_table(output/"devices.csv",devices)
    if forecasts:
        save_table(output/"paired_errors.csv",forecasts)
    paired = [r for r in devices if r["three_way_eligible"]]
    return dict(systems=len(devices),archive_months=sum(months.values()), scheduled_tests=sum(map(len,scheduled.values())),
                published_capacity_points=sum(map(len,measured.values())), matched_within_two_days=sum(matched.values()),
                unmatched_capacity_points=sum(unmatched.values()), max_abs_difference_published_age_years=max(age_diffs),
                early_test_counts={str(k):sum(len(v)==k for v in early.values()) for k in sorted(set(map(len,early.values())))},
                sites_with_late_test=sum(bool(v) for v in late.values()), own_vs_hold_eligible=sum(r["own_vs_hold_eligible"] for r in devices),
                three_way_eligible=len(paired),late_tests_in_three_way=sum(r["late_test_days"] for r in paired),
                mae_pp={k:stats([r[k+"_mae_pp"] for r in paired]) for k in ("hold","own","donor")},
                donor_minus_hold_mae_pp=stats([r["donor_mae_pp"]-r["hold_mae_pp"] for r in paired]),
                capacity_source="Supplementary Data 1, Fig 8 a)-d), Capacity_Ah / system nominal Ah",
                dated_schedule_source="Capacity_Tests.xlsx",donor_cutoff="strictly before target's second installation anniversary")
