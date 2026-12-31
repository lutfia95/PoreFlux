"""Processed reads, indexed by a Parquet catalog and grouped into HDF5 shards."""

from __future__ import annotations

import json
import re
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .acquisition import digest, write_json


@dataclass
class AlignedRead:
    sequence: str
    current: np.ndarray
    boundaries: np.ndarray
    valid: np.ndarray
    metadata: dict

    def validate(self):
        n = len(self.sequence)
        b = self.boundaries
        m = self.metadata
        if (
            not n
            or b.shape != (n + 1,)
            or b.dtype.kind not in "iu"
            or b[0] != 0
            or np.any(np.diff(b.astype("int64")) < 0)
        ):
            raise ValueError("invalid event boundaries")
        if (
            self.current.shape != (int(b[-1]),)
            or not b[-1]
            or not np.isfinite(self.current).all()
        ):
            raise ValueError("invalid calibrated signal")
        if (
            self.valid.shape != (n,)
            or self.valid.dtype != bool
            or not (self.valid & (np.diff(b) > 0)).any()
        ):
            raise ValueError("invalid event mask")
        if (
            m["end"] - m["start"] != n
            or m["start"] < 0
            or m["strand"] not in ("+", "-")
        ):
            raise ValueError("inconsistent reference interval")


def store(reads, out, shard_size=128):
    if out.exists() or shard_size < 1:
        raise ValueError("choose a new output directory and positive shard size")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp, ExitStack() as stack:
        root = Path(tmp) / "dataset"
        root.mkdir()
        catalog, seen = [], set()
        for i, read in enumerate(reads):
            read.validate()
            rid = read.metadata["read_id"]
            if rid in seen:
                raise ValueError(f"duplicate molecule {rid}")
            seen.add(rid)
            if i % shard_size == 0:
                stack.close()
                shard = f"reads-{i // shard_size:05d}.h5"
                file = stack.enter_context(h5py.File(root / shard, "w"))
            key = str(i % shard_size)
            group = file.create_group(key)
            group.create_dataset("sequence", data=np.bytes_(read.sequence))
            for field in ("current", "boundaries", "valid"):
                group.create_dataset(
                    field, data=getattr(read, field), compression="lzf"
                )
            catalog.append(
                dict(**read.metadata, samples=len(read.current), shard=shard, key=key)
            )
        stack.close()
        if not catalog:
            raise ValueError("no aligned reads passed filtering")
        pq.write_table(pa.Table.from_pylist(catalog), root / "index.parquet")
        write_json(
            root / "integrity.json",
            {p.name: digest(p) for p in root.iterdir() if p.is_file()},
        )
        root.rename(out)


class Dataset:
    def __init__(self, path):
        self.path = Path(path)
        rows = pq.read_table(self.path / "index.parquet").to_pylist()
        self.rows = {r["read_id"]: r for r in rows}
        if len(rows) != len(self.rows):
            raise ValueError("duplicate read IDs in index")

    def __getitem__(self, rid):
        row = self.rows[rid]
        with h5py.File(self.path / row["shard"], "r") as file:
            group = file[row["key"]]
            return AlignedRead(
                group["sequence"][()].decode(),
                group["current"][:],
                group["boundaries"][:],
                group["valid"][:],
                row,
            )

    def stats(self, validate=False):
        if validate:
            for name, checksum in json.loads(
                (self.path / "integrity.json").read_text()
            ).items():
                if digest(self.path / name) != checksum:
                    raise ValueError(f"dataset file changed: {name}")
            for rid in self.rows:
                self[rid].validate()
        return dict(
            reads=len(self.rows),
            samples=sum(r["samples"] for r in self.rows.values()),
            bases=sum(r["end"] - r["start"] for r in self.rows.values()),
        )


def partition(dataset, strategy, seed, out, region_size=1_000_000):
    if region_size <= 0:
        raise ValueError("region size must be positive")
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    excluded = {}
    for rid, row in sorted(dataset.rows.items()):
        chrom = re.sub(r"_(MATERNAL|PATERNAL|MAT|PAT)$", "", row["contig"], flags=re.I)
        if strategy == "region":
            first, last = row["start"] // region_size, (row["end"] - 1) // region_size
            if first != last:
                excluded[rid] = "crosses region boundary"
                continue
            group = f"{chrom}:{first}"
        elif strategy == "chromosome":
            group = chrom
        elif strategy == "read":
            group = rid
        else:
            group = row[strategy]
            if not group:
                raise ValueError(f"missing {strategy} metadata")
        groups[group].append(rid)
    if len(groups) < 3:
        raise ValueError(f"{strategy} split needs at least three observed groups")
    names = list(groups)
    rng.shuffle(names)
    names.sort(key=lambda g: -sum(dataset.rows[r]["samples"] for r in groups[g]))
    counts = np.zeros(3)
    targets = np.array([0.8, 0.1, 0.1]) * sum(
        dataset.rows[r]["samples"] for g in groups.values() for r in g
    )
    partitions = {key: [] for key in ("train", "validation", "test")}
    for i, group in enumerate(names):
        remaining = len(names) - i
        empty = np.flatnonzero(counts == 0)
        idx = empty[0] if remaining == len(empty) else np.argmax(targets - counts)
        partitions[list(partitions)[idx]].extend(groups[group])
        counts[idx] += sum(dataset.rows[r]["samples"] for r in groups[group])
    manifest = dict(
        strategy=strategy,
        seed=seed,
        region_size=region_size,
        excluded=excluded,
        index_sha256=digest(dataset.path / "index.parquet"),
        partitions=partitions,
    )
    write_json(out / "split.json", manifest)
    return manifest


def load_split(dataset, path):
    split = json.loads(path.read_text())
    ids = [r for part in split["partitions"].values() for r in part] + list(
        split["excluded"]
    )
    if (
        split["index_sha256"] != digest(dataset.path / "index.parquet")
        or len(ids) != len(set(ids))
        or set(ids) != dataset.rows.keys()
    ):
        raise ValueError("split manifest and dataset disagree")
    return split["partitions"]
