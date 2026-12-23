"""Count sites with jointly reported financial fields without reading their values."""
import collections
import csv
import json
import re
import shutil
import sqlite3
import sys
from pathlib import Path
from zipfile import ZipFile

def rows_as_dict(db, query):
    cur=db.execute(query)
    return [dict(zip([x[0] for x in cur.description], row)) for row in cur]

def normal(name):
    return re.sub(r"[^a-z0-9]+"," ",(name or "").lower()).strip()

def main(project):
    work=project/"data/derived/nc"
    out=project/"outputs/field_validation/e14"
    raw=next((project/"data/external/us_ferc1").glob("*/ferc1_dbf.sqlite.zip"))
    # The source catalogue includes legacy spellings such as 'stg' and 'strg'.
    # Expose only table and column names for choosing an equivalent schedule.
    with ZipFile(raw) as z:
        item,=[x for x in z.namelist() if x.endswith(".sqlite")]
        tmp=work/"dbf_inventory.part"
        with z.open(item) as src,tmp.open("wb") as dst: shutil.copyfileobj(src,dst,16<<20)
    db=sqlite3.connect(tmp)
    names=[n for n, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    cat={n:[r[1] for r in db.execute(f'pragma table_info("{n}")')] for n in names}
    (out/"dbf_catalogue.json").write_text(json.dumps(cat,indent=1)+"\n")
    candidates=[n for n,cols in cat.items() if re.search("stor|strg|stg|enrgy.*op|battery",n,re.I) or
                any(re.search("(reven|rev_|purch).*(stor|strg|stg)|(stor|strg|stg).*(reven|rev_|purch)",c,re.I) for c in cols)]
    with sqlite3.connect(work/"ferc_dbf.sqlite") as small:
        small.execute("attach database ? as original",(str(tmp),))
        for n in candidates:
            small.execute(f'CREATE TABLE IF NOT EXISTS "{n}" AS SELECT * FROM original."{n}"')
        small.commit()
    db.close(); tmp.unlink()
    with sqlite3.connect(work/"ferc_xbrl.sqlite") as x:
        ids=rows_as_dict(x,"SELECT DISTINCT entity_id, filing_name, lower(form_type) AS form,report_period,report_year,respondent_legal_name FROM identification_001_duration")
        lookup=collections.defaultdict(list)
        for row in ids:
            if row["report_year"] is not None: lookup[row["filing_name"]].append(row)
        sched=rows_as_dict(x,"""SELECT entity_id,filing_name,publication_time,start_date,end_date,
            energy_storage_operations_axis AS axis,coalesce(energy_storage_project_name_large_plants,energy_storage_project_name) AS name,
            coalesce(project_location_large_plants,project_location) AS location,
            functional_classification_energy_storage_operations AS classification,
            revenues_from_energy_storage_operations IS NOT NULL AS has_revenue,
            (power_purchased_for_storage_operations_large_plants IS NOT NULL OR power_purchased_for_storage_operations IS NOT NULL) AS has_charging
            FROM energy_storage_operations_large_plants_414_duration""")
    latest={}
    periods=collections.Counter()
    for row in sched:
        year=int(row["end_date"][:4])
        if row["start_date"][:10]!=f"{year}-01-01" or row["end_date"][:10]!=f"{year}-12-31": continue
        identity=[i for i in lookup[row["filing_name"]] if str(i["report_year"])==str(year)]
        if not identity: continue
        idrow=identity[0]
        periods[str((idrow["form"],idrow["report_period"]))]+=1
        key=(row["entity_id"],year,row["axis"])
        entry=dict(row,year=year,utility=idrow["respondent_legal_name"])
        if key not in latest or str(row["publication_time"])>str(latest[key]["publication_time"]):
            latest[key]=entry
    ordered=sorted(latest.values(),key=lambda x:(x["entity_id"],x["year"],str(x["axis"])))
    if not ordered: raise ValueError("No identified annual filings: inspect schema before applying any threshold")
    with (out/"site_inventory.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(ordered[0])); writer.writeheader();writer.writerows(ordered)
    panel=collections.defaultdict(set)
    for r in ordered:
        if r["has_revenue"] and r["has_charging"]:
            panel[(r["entity_id"],normal(r["name"]) or str(r["axis"]))].add(r["year"])
    triples=[(k,sorted(v)) for k,v in panel.items() if any({y+1,y+2}<=v for y in v)]
    summary=dict(xbrl_all_rows=len(sched),identified_annual_rows=len(ordered),filing_periods=periods,
        both_rows=sum(int(r["has_revenue"] and r["has_charging"]) for r in ordered),named_project_series=len(panel),
        three_year_named_series=len(triples),three_year_utilities=len({k[0] for k,v in triples}),
        three_year_names=[dict(entity=k[0],name=k[1],years=v) for k,v in triples],
        legacy_tables=candidates,legacy_table_names=names)
    (out/"inventory.json").write_text(json.dumps(summary,indent=2)+"\n")
    print({k:v for k,v in summary.items() if k not in ("legacy_table_names","three_year_names")},flush=True)
    print("financial fields available in:",[(k,v) for k,v in triples],flush=True)
if __name__=="__main__": main(Path(sys.argv[1]))
