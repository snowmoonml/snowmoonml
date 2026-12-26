#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import stat
import subprocess
import tarfile


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def freeze(root, destination):
    revision = git(root, "rev-parse", "HEAD").decode().strip()
    status = git(root, "status", "--porcelain=v1", "-z")
    tracked = git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z")
    paths = sorted(set(tracked.rstrip(b"\0").split(b"\0")))
    count = 0
    with destination.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for entry in paths:
                if not entry:
                    continue
                name = entry.decode("utf-8", "surrogateescape")
                source = root / name
                info = tarfile.TarInfo(name)
                if source.is_symlink():
                    info.type, info.linkname = tarfile.SYMTYPE, str(source.readlink())
                    info.mode = 0o777
                    archive.addfile(info)
                elif source.is_file():
                    first = source.stat()
                    contents = source.read_bytes()
                    last = source.stat()
                    if first.st_mtime_ns != last.st_mtime_ns or first.st_size != len(contents):
                        raise RuntimeError(f"file changed during candidate freeze: {source}")
                    info.mode = 0o755 if first.st_mode & stat.S_IXUSR else 0o644
                    info.size = len(contents)
                    archive.addfile(info, io.BytesIO(contents))
                elif not source.exists():
                    continue
                else:
                    raise RuntimeError(f"unsupported candidate entry: {source}")
                count += 1
    if git(root, "status", "--porcelain=v1", "-z") != status:
        raise RuntimeError(f"working tree status changed during candidate freeze: {root}")
    checksum = hashlib.sha256()
    with destination.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    return {"revision": revision, "dirty": bool(status), "files": count,
            "archive": destination.name, "sha256": checksum.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description="Freeze the engine and docs working trees for qualification.")
    parser.add_argument("engine", type=Path)
    parser.add_argument("docs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    engine = freeze(args.engine.resolve(), args.output / "engine.tar.gz")
    docs = freeze(args.docs.resolve(), args.output / "docs.tar.gz")
    data = {"format": 1, "engine": engine, "docs": docs}
    (args.output / "candidate.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(engine["sha256"], engine["archive"])
    print(docs["sha256"], docs["archive"])


if __name__ == "__main__":
    main()
