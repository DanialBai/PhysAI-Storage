"""E13, step 1: stage the PUDL release of the EIA forms on the project space and cut out the storage tables.

Reads no outcome. It downloads one file of a versioned Zenodo record, checks it against the
publisher's size and MD5, records its SHA-256, copies the tables named below out of pudl.sqlite
into a small database for the feasibility count, and writes the list of tables and columns.

    python e13_fetch.py PROJECT RECORD_ID FILE

PROJECT is model_and_analysis/ on the project space. The raw file stays in
data/external/us_eia_pudl/<version>/, the small database in data/derived/field_validation/e13/,
and the receipt and the schema in outputs/field_validation/e13/. The unpacked pudl.sqlite is
removed at the end; the archive it came from is kept.
"""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path
from zipfile import ZipFile

AGENT = "Mozilla/5.0 academic research"
# Copied whole. A name that the release does not hold is reported as missing, not guessed at.
WHOLE = [
    "core_eia923__monthly_energy_storage",
    "core_eia860__scd_generators_energy_storage",
    "core_eia860__scd_generators",
    "core_eia__entity_generators",
    "core_eia__entity_plants",
    "core_eia860__scd_plants",
    "core_eia860m__changelog_generators",
    "core_pudl__codes_data_maturities",
]
CODES = ("storage", "prime_movers", "operational_status", "energy_sources", "reporting_frequencies", "sector")
# Storage prime movers: battery, pumped storage, flywheel, compressed air.
STORAGE_PM = ("BA", "PS", "FW", "CE")


def curl(url, dest, limit):
    subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "5",
                    "--retry-delay", "10", "--connect-timeout", "30", "--max-time", str(limit),
                    "--user-agent", AGENT, "--output", str(dest), url], check=True)


def digest(path, kind):
    with path.open("rb") as f:
        return hashlib.file_digest(f, kind).hexdigest()


def columns(con, schema, table):
    return [r[1] for r in con.execute(f'PRAGMA {schema}.table_info("{table}")')]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", type=Path)
    ap.add_argument("record")
    ap.add_argument("file")
    a = ap.parse_args()
    t0 = time.time()

    out = a.project / "outputs/field_validation/e13"
    (out / "source_checks").mkdir(parents=True, exist_ok=True)
    meta_tmp = out / "source_checks/zenodo_record.part"
    curl(f"https://zenodo.org/api/records/{a.record}", meta_tmp, 120)
    rec = json.loads(meta_tmp.read_text())
    version = rec["metadata"]["version"]
    entry = next(f for f in rec["files"] if f["key"] == a.file)
    kind, published = entry["checksum"].split(":")
    if kind != "md5":
        raise ValueError(f"publisher's checksum is {kind}, expected md5")

    raw = a.project / "data/external/us_eia_pudl" / version
    raw.mkdir(parents=True, exist_ok=True)
    os.replace(meta_tmp, raw / "zenodo_record.json")
    dest = raw / a.file
    if not dest.exists():
        part = raw / ("." + a.file + ".part")
        curl(entry["links"]["self"], part, 3 * 3600)
        os.replace(part, dest)
    size = dest.stat().st_size
    if size != entry["size"]:
        raise ValueError(f"{a.file}: publisher lists {entry['size']} bytes, received {size}")
    md5 = digest(dest, "md5")
    if md5 != published:
        raise ValueError(f"{a.file}: MD5 {md5} differs from the publisher's {published}")
    sha = digest(dest, "sha256")
    receipt = dict(source=entry["links"]["self"], record=f"https://zenodo.org/records/{a.record}",
                   doi=rec.get("doi"), concept_doi=rec.get("conceptdoi"), title=rec["metadata"]["title"],
                   version=version, published=rec["metadata"].get("publication_date"),
                   licence=(rec["metadata"].get("license") or {}).get("id"),
                   file=a.file, bytes=size, md5=md5, md5_matches_publisher=True, sha256=sha,
                   stored=str(dest))
    (out / "source_checks" / (a.file + ".json")).write_text(json.dumps(receipt, indent=2) + "\n")
    print("staged", a.file, size, "md5 ok", "sha256", sha, f"{time.time() - t0:.0f}s", flush=True)

    derived = a.project / "data/derived/field_validation/e13"
    tmp = derived / "tmp_extract"
    tmp.mkdir(parents=True, exist_ok=True)
    with ZipFile(dest) as z:
        members = [m for m in z.infolist() if m.filename.endswith("pudl.sqlite")]
        if len(members) != 1:
            raise ValueError(f"expected one pudl.sqlite in the archive, found {[m.filename for m in members]}")
        big = tmp / "pudl.sqlite"
        with z.open(members[0]) as src, big.open("wb") as dst:
            shutil.copyfileobj(src, dst, 16 << 20)
        if big.stat().st_size != members[0].file_size:
            raise ValueError("unpacked size differs from the archive's entry")
    print("unpacked", big.stat().st_size, "bytes", f"{time.time() - t0:.0f}s", flush=True)

    small = derived / "eia_storage.sqlite"
    work = derived / "eia_storage.sqlite.part"
    work.unlink(missing_ok=True)
    con = sqlite3.connect(work)
    con.execute("ATTACH DATABASE ? AS src", (str(big),))
    have = [r[0] for r in con.execute("SELECT name FROM src.sqlite_master WHERE type='table' ORDER BY name")]
    wanted = list(WHOLE) + [n for n in have if n.startswith("core_eia__codes_") and any(c in n for c in CODES)]
    missing = [n for n in WHOLE if n not in have]
    for n in wanted:
        if n in have:
            con.execute(f'CREATE TABLE main."{n}" AS SELECT * FROM src."{n}"')
    # Generation and fuel rows of the storage prime movers: what the forms hold for the years
    # before the storage schedule existed (net generation only).
    for n in have:
        if "eia923__monthly_generation_fuel" in n and "prime_mover_code" in columns(con, "src", n):
            marks = ",".join("?" * len(STORAGE_PM))
            con.execute(f'CREATE TABLE main."{n}__storage_pm" AS SELECT * FROM src."{n}" '
                        f"WHERE prime_mover_code IN ({marks})", STORAGE_PM)
    con.commit()

    tables = {}
    for (n,) in con.execute("SELECT name FROM main.sqlite_master WHERE type='table' ORDER BY name").fetchall():
        cols = columns(con, "main", n)
        info = dict(columns=cols, rows=con.execute(f'SELECT COUNT(*) FROM main."{n}"').fetchone()[0])
        if "report_date" in cols:
            info["report_date"] = list(con.execute(f'SELECT MIN(report_date), MAX(report_date) FROM main."{n}"').fetchone())
        tables[n] = info
    related = [n for n in have if any(k in n for k in ("eia923", "eia860", "storage"))]
    con.execute("DETACH DATABASE src")
    con.execute("VACUUM")
    con.close()
    os.replace(work, small)
    shutil.rmtree(tmp)

    schema = dict(release=version, doi=rec.get("doi"), archive_sha256=sha, tables_in_release=len(have),
                  missing=missing, copied=tables, related_table_names=related,
                  small_database=str(small), small_database_bytes=small.stat().st_size,
                  small_database_sha256=digest(small, "sha256"))
    (out / "schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    print("copied", len(tables), "tables; missing", missing, "; small database", small.stat().st_size,
          "bytes", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
