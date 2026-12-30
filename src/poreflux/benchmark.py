"""Generate repeated signals for identical held-out molecular sequences."""

import csv
from collections import defaultdict

import numpy as np
from scipy.stats import wasserstein_distance

from .acquisition import digest, write_json
from .evaluation import describe
from .simulation import Generator
from .storage import Dataset, load_split


def paired(args):
    dataset = Dataset(args.real)
    test = load_split(dataset, args.split)["test"]
    methods = {}
    for spec in args.models:
        label, method, checkpoint = spec.split("=", 2)
        if label in methods:
            raise ValueError(f"duplicate model label {label}")
        gen = Generator(checkpoint, method, args.device)
        if gen.split_hash != digest(args.split):
            raise ValueError(f"model {label} uses a different split manifest")
        methods[label] = gen
    if min(args.limit, args.replicates, args.bootstrap) < 1:
        raise ValueError("positive benchmark sizes required")
    rng = np.random.default_rng(args.seed)
    ids = rng.choice(sorted(test), min(args.limit, len(test)), replace=False)
    args.out.mkdir(parents=True, exist_ok=False)
    scores = defaultdict(lambda: defaultdict(list))
    with (args.out / "paired.tsv").open("w") as stream:
        writer = None
        for rid in ids:
            read = dataset[rid]
            # Longest contiguous valid reference interval; identical interval for every method.
            edges = np.flatnonzero(np.diff(np.r_[False, read.valid, False]))
            first, last = max(
                zip(edges[::2], edges[1::2]),
                key=lambda v: read.boundaries[v[1]] - read.boundaries[v[0]],
            )
            seq = read.sequence[first:last]
            x = read.current[read.boundaries[first] : read.boundaries[last]]
            d = np.diff(read.boundaries[first : last + 1])
            rate = read.metadata["rate"]
            measured = describe(x, d, rate)
            for _ in range(args.replicates):
                seed = int(rng.integers(2**63 - 1))
                for label, gen in methods.items():
                    if (
                        tuple(read.metadata[k] for k in ("flow_cell", "kit", "rate"))
                        != gen.pore.chemistry
                    ):
                        raise ValueError("incompatible chemistry")
                    y, dwell, joins = gen.generate(
                        seq,
                        seed,
                        gen.cfg.window,
                        max(1, gen.cfg.window // 8),
                        min(args.steps, gen.cfg.steps),
                        "ddim",
                    )
                    predicted = describe(y, dwell, rate)
                    distance = wasserstein_distance(x, y)
                    scores[label][str(rid)].append(distance)
                    row = dict(
                        read_id=rid,
                        first_base=first,
                        end_base=last,
                        model=label,
                        seed=seed,
                        current_wasserstein_pa=distance,
                        dwell_wasserstein_samples=wasserstein_distance(d, dwell),
                        join_count=len(joins),
                        mean_join_jump_pa=np.mean(
                            abs(y[np.array(joins)] - y[np.array(joins) - 1])
                        )
                        if joins
                        else None,
                    )
                    row.update({"real_" + k: v for k, v in measured.items()})
                    row.update({"sim_" + k: v for k, v in predicted.items()})
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row, delimiter="\t")
                        writer.writeheader()
                    writer.writerow(row)
    baseline = next(iter(methods))
    averages = {
        model: np.array([np.mean(values[str(rid)]) for rid in ids])
        for model, values in scores.items()
    }
    contrast = {}
    for label, values in averages.items():
        differences = values - averages[baseline]
        means = [
            rng.choice(differences, len(ids)).mean() for _ in range(args.bootstrap)
        ]
        contrast[label] = dict(
            mean_distance_pa=values.mean(),
            difference_pa=differences.mean(),
            paired_read_bootstrap_95_pa=np.quantile(means, [0.025, 0.975]).tolist(),
        )
    write_json(
        args.out / "paired.json",
        dict(
            reference_method=baseline,
            held_out_reads=len(ids),
            replicates=args.replicates,
            seed=args.seed,
            bootstrap=args.bootstrap,
            models=args.models,
            split_sha256=digest(args.split),
            method="Within-read mean across seeds, followed by paired bootstrap of read-level differences",
            results=contrast,
        ),
    )


def plot(path, output):
    import matplotlib.pyplot as plt

    with path.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["model"]][row["read_id"]].append(
            float(row["current_wasserstein_pa"])
        )
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for label, values in grouped.items():
        distances = np.sort([np.mean(v) for v in values.values()])
        ax.step(
            distances,
            np.arange(1, len(distances) + 1) / len(distances),
            where="post",
            label=label,
        )
    ax.set(
        xlabel="Read-level current Wasserstein distance (pA)",
        ylabel="Cumulative fraction of held-out reads",
        ylim=(0, 1.02),
    )
    ax.legend(frameon=False)
    fig.savefig(output)
    plt.close(fig)
