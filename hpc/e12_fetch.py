"""Stage the two E12 releases on the shared filesystem without reading study outcomes."""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
from pathlib import Path
from zipfile import ZipFile


def fetch(root, receipts, group, name, url, size=None):
    folder=root/group
    folder.mkdir(parents=True,exist_ok=True)
    receipts.mkdir(parents=True,exist_ok=True)
    dest=folder/name
    record=receipts/(group+"_"+name+".json")
    with (folder/("."+name+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        working=dest if dest.exists() else folder/("."+name+".part")
        if working!=dest:
            subprocess.run(["curl","--fail","--location","--silent","--show-error","--retry","4",
                "--retry-delay","4","--connect-timeout","20","--max-time","1800","--user-agent",
                "Mozilla/5.0 academic research","--output",str(working),url],check=True)
        actual=working.stat().st_size
        if size is not None and size!=actual:raise ValueError(f"{name}: expected {size} bytes, received {actual}")
        if name.endswith(".zip"):
            with ZipFile(working) as archive:
                if archive.testzip() is not None:raise ValueError(f"Invalid ZIP CRC: {name}")
        if name.endswith(".pdf"):
            with working.open("rb") as f:
                if f.read(5)!=b"%PDF-":raise ValueError("DTU response is not a PDF")
        with working.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
        if record.exists() and json.loads(record.read_text())["sha256"]!=digest:
            raise ValueError(f"File differs from the previous acquisition: {name}")
        if working!=dest:os.replace(working,dest)
        temp=record.with_suffix(".part")
        temp.write_text(json.dumps(dict(source=url,file=name,bytes=actual,sha256=digest),indent=2)+"\n")
        os.replace(temp,record)
        print(group,name,actual,digest,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("project",type=Path)
    ap.add_argument("manifest",type=Path)
    ap.add_argument("index",type=int,choices=range(6))
    a=ap.parse_args()
    sources=json.loads(a.manifest.read_text())
    raw=a.project/"data/external/e12"
    receipts=a.project/"outputs/field_validation/e12/source_checks"
    if a.index==5:
        fetch(raw,receipts,"dtu","Thingvad_2021.pdf",sources["dtu"]["capacity_table_url"])
    elif a.index==4:
        fetch(raw,receipts,"dtu","ACES_2020.pdf",sources["dtu"]["url"])
    else:
        d=sources["oxford"]
        for name,ident,size in d["files"][a.index::4]:
            fetch(raw,receipts,"oxford",name,d["base"]+ident,size)


if __name__=="__main__":
    main()
