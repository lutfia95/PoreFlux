"""PoreFlux command line interface."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from pathlib import Path

from . import acquisition


def parser():
    top = argparse.ArgumentParser(
        prog="poreflux", description="Nanopore current simulation and evaluation"
    )
    commands = top.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "doctor", help="inspect hardware, Python dependencies and external tools"
    )
    data = commands.add_parser("data").add_subparsers(dest="action", required=True)
    data.add_parser("list")
    inspect = data.add_parser("inspect")
    inspect.add_argument("dataset", choices=["hg002"])
    get = data.add_parser("download")
    get.add_argument("dataset", choices=["hg002"])
    get.add_argument("--max-download-gb", type=float, default=5)
    get.add_argument("--timeout", type=float, default=60)
    get.add_argument("--out", type=Path, required=True)
    data.add_parser("verify").add_argument("--manifest", type=Path, required=True)
    conv = data.add_parser("convert")
    conv.add_argument(
        "--input", type=Path, required=True, help="BLOW5, SLOW5 or acquisition manifest"
    )
    conv.add_argument("--format", choices=["pod5"], default="pod5")
    conv.add_argument("--out", type=Path, required=True)
    for name in ("validate", "stats"):
        data.add_parser(name).add_argument("--input", type=Path, required=True)
    ref = commands.add_parser("reference").add_subparsers(dest="action", required=True)
    ref.add_parser("index").add_argument("--reference", type=Path, required=True)
    dl = ref.add_parser("download")
    dl.add_argument("dataset", choices=["hg002"])
    dl.add_argument("--out", type=Path, required=True)
    bc = commands.add_parser("basecall")
    for flag in ("input", "reference", "out"):
        bc.add_argument("--" + flag, type=Path, required=True)
    bc.add_argument(
        "--model",
        required=True,
        help="local Dorado model path or chemistry-aware alias",
    )
    bc.add_argument("--device", default="cpu")
    bc.add_argument("--executable", default="dorado")
    bc.add_argument("--max-reads", type=int)
    align = commands.add_parser(
        "align-signal", help="refine reference mappings and write aligned read shards"
    )
    for flag in ("reads", "bam", "reference", "levels", "out"):
        align.add_argument("--" + flag, type=Path, required=True)
    align.add_argument("--backend", choices=["remora"], default="remora")
    align.add_argument("--min-mapq", type=int, default=20)
    prep = commands.add_parser(
        "prepare", help="prepare aligned shards using YAML input settings"
    )
    prep.add_argument("--dataset", choices=["hg002"], default="hg002")
    prep.add_argument("--config", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    split = commands.add_parser("split")
    split.add_argument("--input", type=Path, required=True)
    split.add_argument(
        "--strategy",
        choices=["read", "chromosome", "region", "run", "individual", "species"],
        default="chromosome",
    )
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--region-size", type=int, default=1000000)
    split.add_argument("--out", type=Path, required=True)
    train = commands.add_parser(
        "train", help="fit train-only priors and train conditional diffusion"
    )
    train.add_argument("--config", required=True, type=Path)
    train.add_argument(
        "--model", choices=["pore", "duration", "diffusion"], default="diffusion"
    )
    train.add_argument("--resume", type=Path)
    sim = commands.add_parser(
        "simulate", help="generate current, molecular truth and optional POD5"
    )
    for flag in ("reference", "checkpoint", "out"):
        sim.add_argument("--" + flag, type=Path, required=True)
    sim.add_argument(
        "--template", type=Path, help="POD5 supplying calibration and run settings"
    )
    sim.add_argument("--format", choices=["pod5", "hdf5"], default="pod5")
    sim.add_argument(
        "--method", choices=["gaussian", "empirical", "diffusion"], default="diffusion"
    )
    num = sim.add_mutually_exclusive_group(required=True)
    num.add_argument("--coverage", type=float)
    num.add_argument("--reads", type=int)
    sim.add_argument("--min-length", type=int, default=1000)
    sim.add_argument("--max-length", type=int, default=20000)
    sim.add_argument("--lengths", type=Path, help="empirical lengths, one per line")
    sim.add_argument("--median-length", type=float, default=8000.0)
    sim.add_argument("--log-length-sd", type=float, default=0.7)
    sim.add_argument("--forward-probability", type=float, default=0.5)
    sim.add_argument("--device", default="cpu")
    sim.add_argument("--seed", type=int, default=42)
    sim.add_argument(
        "--shard-reads",
        type=int,
        default=0,
        help="maximum reads per POD5 file; zero writes a single file",
    )
    sim.add_argument("--intervals", type=Path, help="disjoint BED intervals to sample")
    sim.add_argument("--overlap", type=int)
    sim.add_argument("--steps", type=int)
    sim.add_argument("--sampler", choices=["ddpm", "ddim"], default="ddim")
    sim.add_argument(
        "--batch",
        type=int,
        default=1,
        help="reads whose diffusion windows share each network call",
    )
    sim.add_argument("--max-output-gb", type=float, default=50.0)
    pipeline = commands.add_parser(
        "pipeline",
        parents=[sim],
        add_help=False,
        help="simulate, basecall, sort, export FASTQ and evaluate calls",
    )
    pipeline.add_argument(
        "--model", required=True, help="Dorado model path or chemistry-aware alias"
    )
    pipeline.add_argument("--executable", default="dorado")
    pipeline.add_argument("--threads", type=int, default=2)
    ev = commands.add_parser("evaluate").add_subparsers(dest="action", required=True)
    for kind in ("signal", "dataset"):
        p = ev.add_parser(kind)
        for flag in ("real", "simulated", "split", "out"):
            p.add_argument("--" + flag, required=True, type=Path)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--bootstrap", type=int, default=500)
    calls = ev.add_parser("reads")
    for flag in ("truth", "basecalls", "out"):
        calls.add_argument("--" + flag, required=True, type=Path)
    paired = ev.add_parser(
        "paired", help="compare models on repeated, matched held-out sequences"
    )
    for flag in ("real", "split", "out"):
        paired.add_argument("--" + flag, type=Path, required=True)
    paired.add_argument(
        "--models", nargs="+", required=True, metavar="LABEL=METHOD=CHECKPOINT"
    )
    for flag, default in [
        ("limit", 32),
        ("replicates", 3),
        ("bootstrap", 500),
        ("steps", 50),
        ("seed", 42),
    ]:
        paired.add_argument("--" + flag, type=int, default=default)
    paired.add_argument("--device", default="cpu")
    plot = commands.add_parser(
        "plot", help="plot a paired comparison from its numerical results"
    )
    plot.add_argument("--input", type=Path, required=True)
    plot.add_argument("--out", type=Path, required=True)
    return top


def dispatch(a):
    if a.command == "doctor":
        from .environment import inspect

        return inspect()
    if a.command == "data":
        if a.action == "list":
            return acquisition.CATALOG
        if a.action == "inspect":
            return acquisition.inspect_record()
        if a.action == "download":
            return acquisition.acquire(a.out, a.max_download_gb, a.timeout)
        if a.action == "verify":
            return acquisition.verify(
                a.manifest.parent, json.loads(a.manifest.read_text())
            )
        if a.action == "convert":
            from .raw import convert

            return convert(a.input, a.out)
        from .storage import Dataset

        return Dataset(a.input).stats(a.action == "validate")
    if a.command == "reference":
        from .reference import download

        if a.action == "download":
            return download(a.out)
        subprocess.run(["samtools", "faidx", a.reference], check=True)
    if a.command == "basecall":
        from .preprocessing import basecall

        return basecall(
            a.input, a.reference, a.model, a.device, a.out, a.executable, a.max_reads
        )
    if a.command in ("align-signal", "prepare"):
        from .preprocessing import align

        if a.command == "prepare":
            import yaml

            cfg = yaml.safe_load(a.config.read_text())
            unknown = set(cfg) - {
                "reads",
                "reference",
                "bam",
                "levels",
                "min_mapq",
                "shard_size",
            }
            if unknown:
                raise ValueError(f"unknown preparation settings: {sorted(unknown)}")
            return align(
                **{
                    k: Path(v)
                    for k, v in cfg.items()
                    if k in ("reads", "bam", "reference", "levels")
                },
                out=a.out,
                min_mapq=cfg.get("min_mapq", 20),
                shard_size=cfg.get("shard_size", 128),
            )
        return align(a.reads, a.bam, a.reference, a.levels, a.out, a.min_mapq)
    if a.command == "split":
        from .storage import Dataset, partition

        return partition(Dataset(a.input), a.strategy, a.seed, a.out, a.region_size)
    if a.command == "train":
        from .training import Config, train

        return train(Config.load(a.config), a.model, a.resume)
    if a.command == "pipeline":
        from .simulation import simulate
        from .preprocessing import basecall, basecall_outputs
        from .evaluation import evaluate_calls

        if a.format != "pod5":
            raise ValueError("the basecalling pipeline requires POD5")
        simulate(a)
        bam = a.out / "basecalls.bam"
        basecall(a.out, a.reference, a.model, a.device, bam, a.executable)
        basecall_outputs(bam, a.threads)
        return evaluate_calls(a.out / "truth.fasta", bam, a.out / "evaluation")
    if a.command == "simulate":
        from .simulation import simulate

        return simulate(a)
    if a.command == "plot":
        from .benchmark import plot

        return plot(a.input, a.out)
    if a.command == "evaluate":
        if a.action == "paired":
            from .benchmark import paired

            return paired(a)
        from .evaluation import compare, evaluate_calls

        if a.action == "reads":
            return evaluate_calls(a.truth, a.basecalls, a.out)
        return compare(
            a.real, a.simulated, a.split, a.out, a.action, a.seed, a.bootstrap
        )


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = parser()
    args = p.parse_args(argv)
    try:
        result = dispatch(args)
    except (
        OSError,
        ValueError,
        TypeError,
        ImportError,
        subprocess.CalledProcessError,
    ) as error:
        p.exit(1, f"poreflux: {error}\n")
    if result is not None:
        print(json.dumps(result, indent=2))
    return 0
