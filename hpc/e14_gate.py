"""Audit the structural FERC gate without examining financial amounts or fitting forecasts."""
import collections
import csv
import json
import re
import sys
from pathlib import Path

def main(project):
    out=project/"outputs/field_validation/e14"
    rows=list(csv.DictReader((out/"site_inventory.csv").open()))
    inv=json.loads((out/"inventory.json").read_text())
    clean=lambda v:" ".join(re.findall(r"[a-z0-9]+",v.lower()))
    examples={"elkhorn","mira loma unit a","mira loma unit b","center peaker","grapeland peaker"}
    series=collections.defaultdict(set); firm=collections.defaultdict(set)
    site_counts=collections.Counter()
    missing=[]
    for r in rows:
        if not (int(r["has_revenue"]) and int(r["has_charging"])):continue
        name=clean(r["name"]); year=int(r["year"]); entity=r["entity_id"]
        if not name:
            missing.append([entity,year,r["axis"]]);continue
        if name in {"total","totals","none","n a","na","not applicable"}:continue
        if name in examples:continue
        series[entity,name].add(year);firm[entity].add(year)
        site_counts[entity,year]+=1
    def triples(ys):return [y for y in sorted(ys) if y+1 in ys and y+2 in ys]
    target=[dict(entity=k[0],site=k[1],years=sorted(ys)) for k,ys in sorted(series.items()) if triples(ys)]
    entity_upper=[e for e,ys in firm.items() if triples(ys)]
    checks=dict(named_three_year_sites=len(target),three_year_utilities=len(set(s["entity"] for s in target)),
                utilities_ignoring_site_aliases=entity_upper,known_examples=sorted(examples),targets=target,
                named_all_series=[dict(entity=k[0],site=k[1],years=sorted(ys)) for k,ys in sorted(series.items())],
                unknown_named_rows=missing,years=sorted(set(int(r["year"]) for r in rows)),
                storage_dollar_fields_examined=False,old_dbf_tables=inv["legacy_tables"],
                n_legacy_tables=len(inv["legacy_table_names"]),small_schedule_no_revenue=True,
                minimum_targets=15,minimum_utilities=3,
                passed_named_panel=len(target)>=15 and len(set(s["entity"] for s in target))>=3)
    (out/"financial_feasibility.json").write_text(json.dumps(checks,indent=2)+"\n")
    print("three-year projects",len(target),"utilities",checks["three_year_utilities"],"possible utilities before site matching",entity_upper,"unnamed rows",len(missing))
    print("all candidate names",[(k,sorted(v)) for k,v in series.items()])
if __name__=="__main__":main(Path(sys.argv[1]))
