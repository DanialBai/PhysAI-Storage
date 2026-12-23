"""Fetch versioned archives and copy only storage schedules. No financial outcomes printed."""
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

project = Path(sys.argv[1])
record = next((project / "data/external/us_eia_pudl").glob("*/zenodo_record.json"))
release = json.loads(record.read_text())
raw = project / "data/external/us_ferc1" / release["metadata"]["version"]
out = project / "outputs/field_validation/e14"
work = project / "data/derived/nc"
raw.mkdir(parents=True, exist_ok=True)
work.mkdir(parents=True, exist_ok=True)
out.mkdir(parents=True, exist_ok=True)
def digest(path, method):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, method).hexdigest()
receipts = []
schema = {}
for tag in ("xbrl", "dbf"):
    name = f"ferc1_{tag}.sqlite.zip"
    entry = next(item for item in release["files"] if item["key"] == name)
    dest = raw / name
    if not dest.exists():
        part = dest.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "4", "--connect-timeout", "30", "-o", str(part), entry["links"]["self"]], check=True)
        if part.stat().st_size != entry["size"] or "md5:" + digest(part, "md5") != entry["checksum"]:
            raise ValueError("Incomplete published archive: " + name)
        os.replace(part, dest)
    if dest.stat().st_size != entry["size"] or "md5:" + digest(dest, "md5") != entry["checksum"]:
        raise ValueError("Stored archive does not match release: " + name)
    receipts.append(dict(file=name, url=entry["links"]["self"], release=release["metadata"]["version"], bytes=entry["size"], md5=entry["checksum"], sha256=digest(dest,"sha256")))
    (out / "sources.json").write_text(json.dumps(receipts,indent=2)+"\n")
    with ZipFile(dest) as archive:
        member, = [item for item in archive.namelist() if item.endswith(".sqlite")]
        big = work / ("ferc_" + tag + "_extract.part")
        with archive.open(member) as src, big.open("wb") as dst:
            shutil.copyfileobj(src, dst, 16<<20)
    with sqlite3.connect(big) as source, sqlite3.connect(work / ("ferc_" + tag + ".sqlite")) as small:
        small.execute("ATTACH DATABASE ? AS original", (str(big),))
        names = [r[0] for r in source.execute("select name from sqlite_master where type='table'")]
        related = [n for n in names if ("storage" in n and ("operation" in n or "plant" in n)) or ("stor" in n and tag=="dbf") or n in ("identification_001_duration","f1_respondent_id")]
        schema[tag]={"tables":{},"storage_names":[n for n in names if "stor" in n]}
        for n in related:
            small.execute(f'CREATE TABLE IF NOT EXISTS "{n}" AS SELECT * FROM original."{n}"')
            cols=[r[1] for r in small.execute(f'pragma table_info("{n}")')]
            schema[tag]["tables"][n]={"columns":cols,"rows":small.execute(f'SELECT count(*) FROM "{n}"').fetchone()[0]}
        small.commit()
    big.unlink()
    print(tag, list(schema[tag]["tables"]), flush=True)
    (out / "schema.json").write_text(json.dumps(schema,indent=2)+"\n")
