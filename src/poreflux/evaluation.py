"""Read-level comparisons. Current is measured in pA and dwell in samples."""

import csv
import json
import re
import subprocess
from collections import Counter, defaultdict

import h5py
import numpy as np
from scipy.signal import welch
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

from .acquisition import write_json
from .storage import Dataset, load_split


def describe(current, durations, rate):
    x = np.asarray(current, dtype=float)
    freq, power = welch(x, fs=rate, nperseg=min(256, len(x)))
    centered = x - x.mean()
    energy = centered @ centered
    return dict(
        mean_pa=x.mean(),
        std_pa=x.std(),
        p10_pa=np.quantile(x, 0.1),
        p90_pa=np.quantile(x, 0.9),
        lag1=float(centered[:-1] @ centered[1:] / energy) if energy else 0.0,
        drift_pa=x[-min(256, len(x)) :].mean() - x[:256].mean(),
        mean_dwell_samples=np.mean(durations),
        bases_per_second=rate * len(durations) / len(x),
        high_frequency_power_pa2=float(
            power[freq > rate / 4].sum() * (freq[1] - freq[0])
        )
        if len(freq) > 1
        else 0.0,
    )


def nx(lengths, fraction):
    ordered = np.sort(lengths)[::-1]
    return int(ordered[np.searchsorted(ordered.cumsum(), fraction * ordered.sum())])


def compare(real, simulated, split, out, kind, seed=42, repetitions=500):
    data = Dataset(real)
    ids = load_split(data, split)["test"]
    rng = np.random.default_rng(seed)
    sim_meta = json.loads((simulated / "simulation.json").read_text())
    with (simulated / "truth.tsv").open() as f:
        truth = list(csv.DictReader(f, delimiter="\t"))
    if kind == "dataset":
        result = {}
        for label, rows in [
            ("held_out", [data.rows[i] for i in ids]),
            ("simulated", truth),
        ]:
            lengths = [int(r["end"]) - int(r["start"]) for r in rows]
            result[label] = dict(
                reads=len(rows),
                bases=sum(lengths),
                samples=sum(int(r["samples"]) for r in rows),
                N50=nx(lengths, 0.5),
                N90=nx(lengths, 0.9),
                strands=dict(Counter(r["strand"] for r in rows)),
            )
        write_json(out / "dataset.json", result)
        return
    measurements = {"held_out": [], "simulated": []}
    amplitudes = {key: [] for key in measurements}

    def add(label, x, d, rate):
        measurements[label].append(describe(x, d, rate))
        # Equal weight per molecule for the amplitude-distribution comparison.
        amplitudes[label].extend(rng.choice(x, 128, replace=True).tolist())

    for rid in ids:
        r = data[rid]
        if tuple(r.metadata[k] for k in ("flow_cell", "kit", "rate")) != tuple(
            sim_meta["chemistry"]
        ):
            raise ValueError("incompatible chemistry or sampling rate")
        d = np.diff(r.boundaries)
        # Keep contiguous valid runs together for autocorrelation and PSD.
        valid = np.repeat(r.valid, d)
        edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
        a, b = max(zip(edges[::2], edges[1::2]), key=lambda v: v[1] - v[0])
        events = (r.boundaries[:-1] >= a) & (r.boundaries[1:] <= b) & r.valid
        add("held_out", r.current[a:b], d[events], r.metadata["rate"])
    with h5py.File(simulated / "signals.h5", "r") as signals:
        for row in truth:
            g = signals[row["read_id"]]
            add("simulated", g["current"][:], g["dwell"][:], g.attrs["rate"])
    real_x, sim_x = amplitudes.values()
    bins = np.histogram_bin_edges([min(real_x + sim_x), max(real_x + sim_x)], bins=64)
    result = dict(
        definition="Independent read-level percentile bootstrap of simulated minus held-out mean; exploratory, unmatched sequence mixture",
        seed=seed,
        repetitions=repetitions,
        amplitude_wasserstein_pa=wasserstein_distance(real_x, sim_x),
        amplitude_js_divergence_bits=jensenshannon(
            np.histogram(real_x, bins)[0], np.histogram(sim_x, bins)[0], base=2
        )
        ** 2,
        metrics={},
    )
    for key in measurements["held_out"][0]:
        a, b = [np.array([r[key] for r in rows]) for rows in measurements.values()]
        diffs = [
            rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean()
            for _ in range(repetitions)
        ]
        result["metrics"][key] = dict(
            real=float(a.mean()),
            simulated=float(b.mean()),
            difference=float(b.mean() - a.mean()),
            bootstrap_95=np.quantile(diffs, [0.025, 0.975]).tolist(),
        )
    write_json(out / "per_read.json", measurements)
    write_json(out / "signal.json", result)


def score_alignment(
    truth, call, quality, cigar, quality_bins, context_bins, homopolymers
):
    """Summarize a global extended CIGAR in the molecular 5'-to-3' orientation."""
    counts = Counter()
    query = ref = 0
    called_by_position = np.zeros(len(truth), dtype=np.int32)
    for length, op in re.findall(r"(\d+)([=XID])", cigar):
        n = int(length)
        counts[op] += n
        if op != "D" and quality != "*":
            for ch in quality[query : query + n]:
                q = ord(ch) - 33
                quality_bins[q]["bases"] += 1
                quality_bins[q]["errors"] += int(op != "=")
        if op == "I":
            # Assign same-base insertions to the adjacent truth run when identifiable.
            for base in call[query : query + n]:
                if ref and truth[ref - 1] == base:
                    called_by_position[ref - 1] += 1
                elif ref < len(truth) and truth[ref] == base:
                    called_by_position[ref] += 1
        else:
            for j in range(n):
                pos = ref + j
                if 0 < pos < len(truth) - 1:
                    ctx = truth[pos - 1 : pos + 2]
                    context_bins[ctx]["truth_bases"] += 1
                    context_bins[ctx]["substitutions"] += int(op == "X")
                    context_bins[ctx]["deletions"] += int(op == "D")
            if op == "=":
                called_by_position[ref : ref + n] += 1
            ref += n
        if op != "D":
            query += n
    if (query, ref) != (len(call), len(truth)) or (
        quality != "*" and len(quality) != len(call)
    ):
        raise ValueError("global alignment disagrees with molecular lengths")
    for run in re.finditer(r"([ACGT])\1+", truth):
        length = run.end() - run.start()
        delta = int(called_by_position[run.start() : run.end()].sum()) - length
        homopolymers[(run[1], length, delta)] += 1
    return dict(
        matches=counts["="],
        substitutions=counts["X"],
        insertions=counts["I"],
        deletions=counts["D"],
        truth_bases=len(truth),
        call_bases=len(call),
        length_ratio=len(call) / len(truth),
        truth_gc=(truth.count("G") + truth.count("C")) / len(truth),
        identity=counts["="] / sum(counts.values()),
    )


def evaluate_calls(truth, bam, out):
    """Align called sequences directly to their own strand-oriented molecular truth."""
    import edlib
    from .reference import revcomp

    sequences = {}
    name = None
    with truth.open() as stream:
        for line in stream:
            if line.startswith(">"):
                name = line[1:].split()[0]
                if name in sequences:
                    raise ValueError("duplicate truth ID")
                sequences[name] = ""
            else:
                sequences[name] += line.strip()
    if not sequences or not all(sequences.values()):
        raise ValueError("empty molecular truth")
    rows = {}
    quality_bins, context_bins = defaultdict(Counter), defaultdict(Counter)
    homopolymers = Counter()
    with subprocess.Popen(
        ["samtools", "view", "-F", "2304", bam], stdout=subprocess.PIPE, text=True
    ) as proc:
        for line in proc.stdout:
            rid, flag, _, _, _, mapping_cigar, _, _, _, seq, qual, *_ = (
                line.rstrip().split("\t")
            )
            if rid not in sequences or rid in rows:
                raise ValueError(f"unknown or duplicate primary basecall {rid}")
            if seq == "*":
                continue
            flag = int(flag)
            call = revcomp(seq) if flag & 16 else seq
            result = edlib.align(call, sequences[rid], mode="NW", task="path")
            rows[rid] = score_alignment(
                sequences[rid],
                call,
                qual[::-1] if flag & 16 else qual,
                result["cigar"],
                quality_bins,
                context_bins,
                homopolymers,
            )
            rows[rid].update(
                mapped=not bool(flag & 4),
                reverse=bool(flag & 16),
                soft_clipped_bases=sum(
                    int(n) for n in re.findall(r"(\d+)S", mapping_cigar)
                ),
            )
        if proc.wait():
            raise ValueError("samtools failed to read basecalls")
    denominator = sum(r["truth_bases"] for r in rows.values())
    write_json(
        out / "reads.json",
        dict(
            truth_reads=len(sequences),
            called=len(rows),
            failed_fraction=1 - len(rows) / len(sequences),
            mapped_fraction_of_called=sum(r["mapped"] for r in rows.values())
            / len(rows)
            if rows
            else None,
            quality_bins={
                q: dict(
                    **counts,
                    observed_error_fraction=counts["errors"] / counts["bases"],
                    predicted_error_probability=10 ** (-q / 10),
                )
                for q, counts in quality_bins.items()
            },
            quality_denominator="called bases with quality; errors are substitutions and insertions",
            trinucleotide_counts=dict(context_bins),
            homopolymer_counts=[
                dict(base=b, truth_length=n, same_base_count_delta=d, runs=count)
                for (b, n, d), count in sorted(homopolymers.items())
            ],
            called_fraction=len(rows) / len(sequences),
            definition="Error rates per truth base among called molecules; global alignment to truth by read ID",
            rates={
                k: sum(r[k] for r in rows.values()) / denominator
                if denominator
                else None
                for k in ("substitutions", "insertions", "deletions")
            },
            per_read=rows,
        ),
    )
