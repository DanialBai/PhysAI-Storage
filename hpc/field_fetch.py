"""Fetch the pinned public releases on CREATE and verify each file before publishing it."""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def acquire(folder, record, entry):
    path = folder / entry["file"]
    partial = path.with_name(path.name + ".part")
    expected = entry["md5"]
    with path.with_name(path.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if checksum(path) != expected:
                raise ValueError(f"Existing published file has an unexpected MD5: {path}")
            return path.stat().st_size
        filename = quote(path.name)
        urls = [f"https://zenodo.org/records/{record}/files/{filename}?download=1",
                f"https://zenodo.org/api/records/{record}/files/{filename}/content"]
        for url in urls:
            args = ["curl", "--fail", "--location", "--silent", "--show-error", "--connect-timeout", "20",
                    "--speed-time", "150", "--speed-limit", "1024", "--max-time", "3600",
                    "--retry", "2", "--retry-delay", "10", "--continue-at", "-", "--output", str(partial), url]
            completed = subprocess.run(args, check=False)
            if completed.returncode:
                if completed.returncode in (33, 36) and partial.exists():
                    partial.rename(partial.with_name(f"{partial.name}.unresumable-{time.time_ns()}"))
                continue
            if partial.exists() and checksum(partial) == expected:
                os.replace(partial, path)
                return path.stat().st_size
            if partial.exists():
                partial.rename(partial.with_name(f"{partial.name}.bad-md5-{time.time_ns()}"))
        raise RuntimeError(f"Download or checksum failed for {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("shard", type=int, choices=range(7))
    args = parser.parse_args()
    records = {d["name"]: d for d in json.loads(args.manifest.read_text())}
    if args.shard == 0:
        data, files = records["es_novales"], records["es_novales"]["files"]
    elif args.shard <= 3:
        data = records["de_figgener"]
        ordered = sorted(data["files"], key=lambda f: (f["file"] != "Metadata_and_Code.zip", f["file"]))
        files = ordered[args.shard - 1::3]
    else:
        data = records["act_nextgen"]
        files = data["files"][args.shard - 4::3]
    folder = args.root / data["name"] / data["record"]
    folder.mkdir(parents=True, exist_ok=True)
    errors = 0
    for entry in files:
        try:
            size = acquire(folder, data["record"], entry)
            print("verified", entry["file"], size, entry["md5"], flush=True)
        except (OSError, RuntimeError, ValueError) as exc:
            print(str(exc), file=sys.stderr, flush=True)
            errors += 1
    return int(errors > 0)


if __name__ == "__main__":
    sys.exit(main())
