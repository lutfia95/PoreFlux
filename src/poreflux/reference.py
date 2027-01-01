"""FAI-backed access to plain FASTA in zero-based half-open coordinates."""

import gzip
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .acquisition import digest, write_json

URL = "https://s3-us-west-2.amazonaws.com/human-pangenomics/T2T/HG002/assemblies/hg002v1.1.fasta.gz"


def revcomp(seq):
    return seq.upper().translate(str.maketrans("ACGTRYMKSWBDHVN", "TGCAYRKMSWVHDBN"))[
        ::-1
    ]


class Reference:
    def __init__(self, path):
        self.path = Path(path)
        self.index = {}
        for line in Path(str(path) + ".fai").read_text().splitlines():
            name, *fields = line.split("\t")
            self.index[name] = tuple(map(int, fields[:4]))

    def fetch(self, name, start, end, strand="+"):
        length, offset, bases, width = self.index[name]
        if not 0 <= start < end <= length or strand not in ("+", "-"):
            raise ValueError("invalid genomic interval")

        def position(i):
            return offset + i // bases * width + i % bases

        with self.path.open("rb") as stream:
            stream.seek(position(start))
            seq = (
                b"".join(stream.read(position(end - 1) - position(start) + 1).split())
                .decode()
                .upper()
            )
        if len(seq) != end - start:
            raise ValueError("FASTA index disagrees with sequence")
        return seq if strand == "+" else revcomp(seq)


def download(directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "hg002v1.1.fasta"
    if path.exists():
        raise FileExistsError(path)
    if shutil.disk_usage(directory).free < 10_000_000_000:
        raise ValueError("HG002 diploid reference needs 10 GB of free staging space")
    with TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp) / path.name
        with (
            urlopen(URL, timeout=60) as response,
            gzip.GzipFile(fileobj=response) as seq,
            staged.open("wb") as target,
        ):
            shutil.copyfileobj(seq, target)
        subprocess.run(["samtools", "faidx", staged], check=True)
        reference = Reference(staged)
        provenance = dict(
            url=URL,
            assembly="T2T-HG002v1.1",
            paternal="GCA_018852605.3",
            maternal="GCA_018852615.3",
            sha256=digest(staged),
            coordinates="0-based half-open",
            contigs=list(reference.index),
        )
        staged.rename(path)
        Path(str(staged) + ".fai").rename(str(path) + ".fai")
        write_json(directory / "reference.json", provenance)
