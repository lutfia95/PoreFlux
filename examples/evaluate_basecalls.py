#!/usr/bin/env python3
"""Evaluate basecalls from an existing simulation run against molecular truth."""

import argparse
from pathlib import Path
from poreflux.evaluation import evaluate_calls

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    evaluate_calls(
        args.run / "truth.fasta", args.run / "basecalls.bam", args.run / "evaluation"
    )
