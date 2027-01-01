"""Reference-aware Remora alignment for simplex DNA with Dorado move tags."""

import subprocess
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .acquisition import digest, write_json
from .raw import calibrate
from .reference import Reference
from .storage import AlignedRead, store


def basecall(
    input_path, reference, model, device, out, executable="dorado", max_reads=None
):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [
        executable,
        "basecaller",
        str(model),
        str(input_path),
        "--emit-moves",
        "--reference",
        str(reference),
        "--device",
        device,
        "--recursive",
    ]
    if max_reads:
        command.extend(["--max-reads", str(max_reads)])
    tool_version = (
        subprocess.check_output([executable, "--version"], stderr=subprocess.STDOUT)
        .decode()
        .strip()
    )
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        bam = Path(tmp) / "calls.bam"
        with bam.open("wb") as stream:
            subprocess.run(command, stdout=stream, check=True)
        subprocess.run(["samtools", "quickcheck", bam], check=True)
        header = subprocess.check_output(["samtools", "view", "-H", bam]).decode()
        write_json(
            out.with_suffix(".basecaller.json"),
            dict(
                command=command,
                version=tool_version,
                reference_sha256=digest(reference),
                read_groups=[s for s in header.splitlines() if s.startswith("@RG")],
            ),
        )
        bam.rename(out)


def agreement_mask(record, reference):
    """Mask reference positions lacking an agreeing query base, in signal order."""
    valid = np.zeros(len(reference), dtype=bool)
    query = record.query_sequence.upper()
    for q, r in record.get_aligned_pairs(matches_only=True):
        pos = r - record.reference_start
        valid[pos] = query[q] == reference[pos] and reference[pos] in "ACGT"
    return valid[::-1].copy() if record.is_reverse else valid


def align(reads, bam, reference, levels, out, min_mapq=20, shard_size=128):
    import pod5
    import pysam
    from remora import RemoraError
    from remora.io import Read
    from remora.refine_signal_map import SigMapRefiner

    ref = Reference(reference)
    refiner = SigMapRefiner(
        kmer_model_filename=str(levels), do_rough_rescale=True, scale_iters=1
    )
    if not refiner.is_loaded:
        raise ValueError("Remora failed to load pore levels")
    rejected = Counter()

    def aligned():
        with (
            pod5.DatasetReader(reads) as source,
            pysam.AlignmentFile(bam, "rb") as mappings,
        ):
            for rec in mappings.fetch(until_eof=True):
                if (
                    rec.is_secondary
                    or rec.is_supplementary
                    or rec.is_unmapped
                    or rec.mapping_quality < min_mapq
                ):
                    rejected["nonprimary, unmapped or low MAPQ"] += 1
                    continue
                if rec.has_tag("pi") or rec.has_tag("sp"):
                    rejected["split molecule"] += 1
                    continue
                if not all(rec.has_tag(t) for t in ("mv", "MD")):
                    rejected["missing mv or MD"] += 1
                    continue
                raw = source.get_read(rec.query_name)
                if raw is None:
                    rejected["missing POD5 read"] += 1
                    continue
                try:
                    rr = Read.from_pod5_and_alignment(raw, rec)
                    anchor = rr.into_remora_read(use_reference_anchor=True)
                    inputs = (anchor.seq_to_sig_map, anchor.int_seq, anchor.dacs)
                    shift, scale = refiner.rough_rescale(
                        anchor.shift, anchor.scale, *inputs
                    )
                    refined, _, _ = refiner.refine_sig_map(shift, scale, *inputs)
                    bounds = np.asarray(refined, dtype=np.int64) + rr.ref_to_signal[0]
                    offset = rec.get_tag("ts") if rec.has_tag("ts") else 0
                    bounds = bounds + offset
                    if bounds[0] < 0 or bounds[-1] > raw.num_samples:
                        raise ValueError("mapping outside raw read")
                    forward = ref.fetch(
                        rec.reference_name, rec.reference_start, rec.reference_end
                    )
                    if rec.get_reference_sequence().upper() != forward:
                        raise ValueError("BAM and FASTA disagree")
                    mask = agreement_mask(rec, forward)
                    info = raw.run_info
                    record = AlignedRead(
                        rr.ref_seq,
                        calibrate(
                            raw.signal[bounds[0] : bounds[-1]],
                            raw.calibration.scale,
                            raw.calibration.offset,
                        ),
                        bounds - bounds[0],
                        mask,
                        dict(
                            read_id=rec.query_name,
                            basecall=rec.get_forward_sequence(),
                            contig=rec.reference_name,
                            start=rec.reference_start,
                            end=rec.reference_end,
                            strand="-" if rec.is_reverse else "+",
                            sample_start=int(bounds[0]),
                            raw_samples=raw.num_samples,
                            mapq=rec.mapping_quality,
                            qscore=rec.get_tag("qs") if rec.has_tag("qs") else None,
                            rate=info.sample_rate,
                            run=info.acquisition_id,
                            kit=info.sequencing_kit,
                            flow_cell=info.flow_cell_product_code,
                            scale=raw.calibration.scale,
                            offset=raw.calibration.offset,
                            individual="HG002",
                            species="human",
                        ),
                    )
                    record.validate()
                except (ValueError, IndexError, RemoraError) as error:
                    rejected[str(error)] += 1
                    continue
                yield record

    try:
        store(aligned(), out, shard_size)
    finally:
        write_json(
            out.with_name(out.name + ".alignment.json"),
            dict(
                rejected=dict(rejected),
                backend="remora",
                version=version("ont-remora"),
                levels_sha256=digest(levels),
                reference_sha256=digest(reference),
                bam=str(bam),
                reads=str(reads),
                min_mapq=min_mapq,
                scale_iters=1,
            ),
        )


def basecall_outputs(bam, threads):
    """Produce coordinate-sorted and indexed BAM and FASTQ in molecule orientation."""
    import gzip

    if threads < 1:
        raise ValueError("threads must be positive")
    sorted_bam = bam.with_suffix(".sorted.bam")
    fastq = bam.parent / "reads.fastq.gz"
    if sorted_bam.exists() or fastq.exists():
        raise FileExistsError("basecall derivative outputs exist")
    with tempfile.TemporaryDirectory(dir=bam.parent) as temp:
        tmp = Path(temp)
        subprocess.run(
            ["samtools", "sort", "-@", str(threads), "-o", tmp / sorted_bam.name, bam],
            check=True,
        )
        subprocess.run(["samtools", "index", tmp / sorted_bam.name], check=True)
        # Pass plain stdout through the compressor; subprocesses cannot write directly to GzipFile.
        with (
            gzip.open(tmp / fastq.name, "wb") as out,
            subprocess.Popen(
                ["samtools", "fastq", "-F", "2304", bam], stdout=subprocess.PIPE
            ) as proc,
        ):
            import shutil

            shutil.copyfileobj(proc.stdout, out)
            if proc.wait():
                raise ValueError("samtools fastq failed")
        for path in tmp.iterdir():
            path.rename(bam.parent / path.name)
