"""Inventory public PNNL/EPRI systems, file structure and test labels before any efficiency calculation."""
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pyarrow as pa
import pyarrow.compute as pc
from pyarrow import ipc

def download(url,path):
    subprocess.run(["curl","-fLsS","--retry","5","--retry-delay","4","--connect-timeout","30",
                    "--max-time","3600","--output",str(path),url],check=True)

def digest(path,kind):
    with path.open("rb") as f: return hashlib.file_digest(f,kind).hexdigest()

def manifest_file(spec):
    dest,entry=spec
    if not dest.is_file():
        tmp=dest.with_suffix(dest.suffix+".part")
        download(entry["links"]["self"],tmp)
        if tmp.stat().st_size!=entry["size"] or "md5:"+digest(tmp,"md5")!=entry["checksum"]:
            raise IOError(entry["key"]+" failed publisher checksum")
        os.replace(tmp,dest)
    if dest.stat().st_size!=entry["size"] or "md5:"+digest(dest,"md5")!=entry["checksum"]:raise IOError(dest.name)
    return dict(file=dest.name,url=entry["links"]["self"],bytes=dest.stat().st_size,md5=entry["checksum"],sha256=digest(dest,"sha256"))

def main(project):
    raw=project/"data/external/pnnl_epri/22947521"
    out=project/"outputs/field_validation/e14"
    raw.mkdir(parents=True,exist_ok=True)
    meta=raw/"record.json"
    download("https://zenodo.org/api/records/22947521",meta)
    info=json.loads(meta.read_text())
    specs=[(raw/e["key"],e) for e in info["files"]]
    receipts=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for receipt in pool.map(manifest_file,specs):
            receipts.append(receipt)
            (out/"pnnl_sources.json").write_text(json.dumps(receipts,indent=2)+"\n")
    inventory={}
    for path in sorted(raw.glob("*.feather")):
        with pa.memory_map(str(path),"r") as file:
            reader=ipc.open_file(file)
            schema=reader.schema.names
            cols={};nr=0
            possible=[n for n in schema if re.search("test|cycle|protocol|window|mode|elapsed|time|date",n,re.I)]
            for idx in range(reader.num_record_batches):
                batch=reader.get_batch(idx);nr+=batch.num_rows
                for n in possible:
                    arr=batch.column(schema.index(n))
                    summary=cols.setdefault(n,dict(min=None,max=None,labels=[],distinct_over_limit=False))
                    if pa.types.is_string(arr.type) or pa.types.is_dictionary(arr.type):
                        if not summary["distinct_over_limit"]:
                            labels=sorted(set(summary["labels"])|set(str(v) for v in pc.unique(arr).to_pylist() if v is not None))
                            summary["distinct_over_limit"]=len(labels)>120
                            summary["labels"]=labels[:120]
                    elif pa.types.is_integer(arr.type) or pa.types.is_floating(arr.type) or pa.types.is_temporal(arr.type):
                        mm=pc.min_max(arr).as_py()
                        if mm["min"] is not None:
                            lo,hi=mm["min"],mm["max"]
                            if pa.types.is_temporal(arr.type):lo,hi=str(lo),str(hi)
                            summary["min"]=lo if summary["min"] is None else min(lo,summary["min"])
                            summary["max"]=hi if summary["max"] is None else max(hi,summary["max"])
            inventory[path.stem]=dict(rows=nr,columns=schema,timing_and_test_metadata=cols)
    readme={}
    for p in raw.glob("*.R"):
        readme[p.name]=[s[:300] for s in p.read_text(errors="replace").splitlines() if re.search("reference performance|round.trip|time stamp|elapsed|^#.*test|chemistry|installation|system age",s,re.I)][:45]
    (out/"pnnl_inventory.json").write_text(json.dumps(dict(systems=inventory,source_documentation=readme),indent=2)+"\n")
    for k,v in inventory.items(): print(k,v["rows"],v["columns"][:26],list(v["timing_and_test_metadata"]),flush=True)

if __name__=="__main__":main(Path(sys.argv[1]))
