#!/usr/bin/env python3
"""Download selected R2 archives. Verify SHA-256 before optional extraction."""
import argparse
import hashlib
import json
import shutil
import tempfile
import time
import http.client
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ASSETS = json.loads((ROOT / "release-assets.json").read_text(encoding="utf-8"))["assets"]
BY_NAME = {r["filename"]: r for r in ASSETS}


def digest(reader):
    h = hashlib.sha256()
    for block in iter(lambda: reader.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def verify(path, row):
    with path.open("rb") as stream:
        if path.stat().st_size != row["bytes"] or digest(stream) != row["sha256"]:
            raise ValueError(f"Archive checksum mismatch: {path}")


def unpack(path, row):
    target = path.with_suffix("")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != row["members"] or len(names) != len(set(names)):
            raise ValueError("Unexpected archive members")
        checks = {}
        for line in archive.read("SHA256SUMS.txt").decode("utf-8-sig").splitlines():
            value, name = line.split("  ", 1)
            checks[name] = value
        if set(names) != set(checks) | {"SHA256SUMS.txt"}:
            raise ValueError("Archive inventory mismatch")
        for name in names:
            if (
                PurePosixPath(name).is_absolute()
                or ".." in PurePosixPath(name).parts
                or "\\" in name
                or ":" in name
            ):
                raise ValueError("Non-portable member name")
        # Keep existing run directories intact. A second invocation checks their files.
        with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
            root = target if target.exists() else Path(scratch) / "unpacked"
            if root != target:
                archive.extractall(root)
            for name, checksum in checks.items():
                with (root / name).open("rb") as src:
                    if digest(src) != checksum:
                        raise ValueError(f"Member mismatch: {name}")
            if root != target:
                root.rename(target)
    print(f"{target.name}/: {len(checks)} member checks passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=sorted(BY_NAME), default=sorted(BY_NAME))
    parser.add_argument("--base-url", help="Optional mirror for these exact archives")
    parser.add_argument("--output", type=Path, default=ROOT / "assets")
    parser.add_argument("--extract", action="store_true", help="Extract to <output>/<archive stem>")
    parser.add_argument("--offline", action="store_true", help="Require already downloaded ZIPs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        if Path(name).name != name:
            raise ValueError("Archive name must be a filename")
        row = BY_NAME[name]
        path = args.output / name
        if not path.exists() and not args.offline:
            url = args.base_url.rstrip("/") + "/" + name if args.base_url else row["url"]
            with tempfile.TemporaryDirectory(dir=args.output) as scratch:
                archive = Path(scratch) / name
                # Retry interrupted transfers before installing a verified archive.
                for attempt in range(3):
                    try:
                        with urllib.request.urlopen(url, timeout=180) as src, archive.open("wb") as dst:
                            shutil.copyfileobj(src, dst, length=1024 * 1024)
                        verify(archive, row)
                        break
                    except (OSError, http.client.HTTPException, ValueError):
                        if attempt == 2:
                            raise
                        time.sleep(2 ** attempt)
                archive.rename(path)
        verify(path, row)
        print(f"{name}: {row['bytes']} bytes, SHA-256 verified", flush=True)
        if args.extract:
            unpack(path, row)


if __name__ == "__main__":
    main()
