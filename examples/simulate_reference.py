#!/usr/bin/env python3
"""Generate a current trace from a supplied FASTA interval using a fitted prior."""

import argparse
from pathlib import Path
import numpy as np
from poreflux.reference import Reference
from poreflux.simulation import Generator

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("contig")
    p.add_argument("start", type=int)
    p.add_argument("end", type=int)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    sequence = Reference(args.reference).fetch(args.contig, args.start, args.end)
    gen = Generator(args.checkpoint, "gaussian", "cpu")
    current, dwell, _ = gen.generate(sequence, 42, 8192, 1024, 1, "ddim")
    np.savez_compressed(
        args.out, sequence=sequence, current_pa=current, dwell_samples=dwell
    )
