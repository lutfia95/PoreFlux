"""Versioned acquisition and integrity checks."""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import tarfile
import tempfile
import time
from http.client import IncompleteRead
from pathlib import Path
from urllib.request import Request, urlopen

RECORD = "https://zenodo.org/api/records/7695412"
CATALOG = {
    "hg002": RECORD,
    "ont-open-data": "https://registry.opendata.aws/ont-open-data/",
    "garvan": "https://registry.opendata.aws/gtgseq/",
    "ena-hg002": "https://www.ebi.ac.uk/ena/browser/view/ERR12997168",
    "giab": "https://www.nist.gov/programs-projects/genome-bottle",
}


def digest(path, algorithm="sha256"):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write("\n")
    os.replace(out.name, path)


def inspect_record(timeout=30):
    with urlopen(RECORD, timeout=timeout) as response:
        record = json.load(response)
    if str(record["id"]) != "7695412":
        raise ValueError("unexpected Zenodo version")
    files = []
    for item in record["files"]:
        name = item["key"]
        if Path(name).name != name or name in {"", ".", "..", "manifest.json"}:
            raise ValueError("unsafe filename")
        files.append(
            dict(
                name=name,
                size=item["size"],
                checksum=item["checksum"],
                url=item["links"]["self"],
            )
        )
    return dict(record=RECORD, metadata=record["metadata"], files=files)


def matches(path, item):
    algorithm, expected = item["checksum"].split(":", 1)
    return (
        path.is_file()
        and path.stat().st_size == item["size"]
        and digest(path, algorithm) == expected
    )


def fetch(item, directory, timeout=60, retries=3):
    path = directory / item["name"]
    if matches(path, item):
        return path
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(retries):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset >= item["size"]:
                partial.unlink(missing_ok=True)
                offset = 0
            request = Request(
                item["url"], headers={"Range": f"bytes={offset}-"} if offset else {}
            )
            with urlopen(request, timeout=timeout) as source:
                resume = source.status == 206
                if resume and not re.fullmatch(
                    rf"bytes {offset}-{item['size'] - 1}/{item['size']}",
                    source.headers.get("Content-Range", ""),
                ):
                    raise ValueError("inconsistent HTTP range")
                count = offset if resume else 0
                with partial.open("ab" if resume else "wb") as target:
                    while block := source.read(1024**2):
                        count += len(block)
                        if count > item["size"]:
                            raise ValueError("response exceeds declared size")
                        target.write(block)
                        if count // (64 << 20) != (count - len(block)) // (64 << 20):
                            logging.info(
                                "%s: %d / %d bytes", path.name, count, item["size"]
                            )
            if not matches(partial, item):
                raise OSError(f"incomplete or corrupt download: {path.name}")
            partial.replace(path)
            return path
        except (OSError, IncompleteRead):
            if attempt + 1 == retries:
                raise
            time.sleep(2**attempt)


def extract(path, destination, limit):
    """Validate all members and stage on the destination filesystem."""
    if destination.exists():
        raise FileExistsError(destination)
    with (
        tempfile.TemporaryDirectory(dir=destination.parent) as temp,
        tarfile.open(path) as archive,
    ):
        root = Path(temp) / "contents"
        root.mkdir()
        total = 0
        for member in archive:
            name = Path(member.name)
            if (
                name.is_absolute()
                or ".." in name.parts
                or not (member.isdir() or member.isfile())
            ):
                raise ValueError(f"unsafe archive member: {name}")
            total += member.size
            if total > limit:
                raise ValueError("archive exceeds extraction budget")
            archive.extract(member, root, filter="data")
        root.rename(destination)


def acquire(directory, max_gb, timeout):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".acquisition.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest_path = directory / "manifest.json"
        if manifest_path.exists():
            cached = json.loads(manifest_path.read_text())
            if cached.get("record") != RECORD:
                raise ValueError("destination belongs to a different dataset")
            verify(directory, cached)
            return
        manifest = inspect_record(timeout)
        total = sum(item["size"] for item in manifest["files"])
        if total > max_gb * 1e9 or 2 * total > shutil.disk_usage(directory).free:
            raise ValueError("download exceeds storage budget")
        for item in manifest["files"]:
            path = fetch(item, directory, timeout)
            if tarfile.is_tarfile(path):
                folder = directory / path.stem
                if not folder.exists():
                    extract(
                        path,
                        folder,
                        min(shutil.disk_usage(directory).free, int(max_gb * 1e9)),
                    )
                # Reconstruct the manifest from the checksum-verified archive on retry.
                with tarfile.open(path) as archive:
                    for member in archive:
                        if member.isfile():
                            name = Path(member.name)
                            if name.is_absolute() or ".." in name.parts:
                                raise ValueError("unsafe archive member")
                            with archive.extractfile(member) as stream:
                                checksum = hashlib.file_digest(
                                    stream, "sha256"
                                ).hexdigest()
                            manifest.setdefault("members", {})[
                                str((folder / name).relative_to(directory))
                            ] = checksum
        verify(directory, manifest)
        write_json(manifest_path, manifest)


def verify(directory, manifest):
    for item in manifest["files"]:
        if not matches(directory / item["name"], item):
            raise ValueError(f"checksum or size mismatch: {item['name']}")
    for name, checksum in manifest.get("members", {}).items():
        if digest(directory / name) != checksum:
            raise ValueError(f"extracted member changed: {name}")
