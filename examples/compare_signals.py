#!/usr/bin/env python3
"""Summarize a held-out read alongside a conditional realization."""

import argparse
import json
from pathlib import Path
import numpy as np
from poreflux.evaluation import describe
from poreflux.simulation import Generator
from poreflux.storage import Dataset, load_split

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "split", "checkpoint"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    dataset = Dataset(args.dataset)
    read = dataset[load_split(dataset, args.split)["test"][0]]
    gen = Generator(args.checkpoint, "diffusion", "cpu")
    rate = read.metadata["rate"]
    x, d, _ = gen.generate(
        read.sequence,
        42,
        gen.cfg.window,
        gen.cfg.window // 8,
        min(50, gen.cfg.steps),
        "ddim",
    )
    print(
        json.dumps(
            {
                "measured": describe(read.current, np.diff(read.boundaries), rate),
                "generated": describe(x, d, rate),
            },
            indent=2,
        )
    )
