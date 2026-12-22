# PoreFlux

PoreFlux simulates nanopore electrical current from molecular DNA sequences. It fits sequence-dependent current and dwell distributions to reference-aligned measurements, then trains a conditional diffusion model on the remaining current variation. Molecular sequence and genomic origin are saved before basecalling. The initial experimental target is HG002 simplex DNA sequenced on PromethION with R10.4.1 and LSK114.

**Validation status.** The offline CPU tests exercise data storage, leakage controls, training, checkpoint recovery, seeded synthesis, truth BAM generation and evaluation. Both simulation modes have been trained on small controlled fixtures. The HG002 archive, diploid reference, nanopore Python bindings and Dorado were unavailable on the development machine. Experimental refinement, POD5 conversion/export, Dorado basecallability and realism relative to baseline models await integration testing. No pretrained HG002 checkpoint or measured sequencing benchmark is included.

## Installation

Use Python 3.12 or later. A CPU environment is sufficient for tests. The larger configuration targets a CUDA system. On Linux ARM64/GB10, first verify that the installed PyTorch build supports the GPU and can execute a tensor operation. Preserve the environment's vendor-compatible CUDA build. CPU validation here used Python 3.14.6, PyTorch 2.15.0, NumPy 2.4.6, PyArrow 23.0.1, h5py 3.16.0 and samtools 1.23.1 on Apple ARM64. GPU execution and binary availability on GB10 have yet to be verified.

```bash
python -m pip install -e '.[training,dev]'
python -m poreflux doctor
OMP_NUM_THREADS=1 python -m pytest -q
```

The optional Conda environment supplies the scientific Python stack and samtools. Install the package into it after selecting the appropriate PyTorch build. Experimental preprocessing uses the `nanopore` extra, Dorado, samtools and blue-crab. Read-error evaluation uses the `evaluation` extra. Install external tools for the architecture on which they will run. Preprocessing may run on another computer and the resulting HDF5 shards, Parquet index and split manifest can be transferred together for training. Check package-specific build support if preparing a separate environment for Remora.

```bash
python -m pip install -e '.[nanopore,evaluation]'
poreflux doctor
```

## Acquire HG002 and the molecular reference

The Zenodo v1 deposit describes a 20,000-read subset sequenced from sheared HG002 DNA. It lists the approximately 1.4 GB archive `hg2_prom_lsk114_subsubsample.tar` under CC0, with MD5 `4d338e1cffd6dbf562cc55d9fcca040c`. Acquisition queries the versioned record for exact sizes, file URLs, checksums and licensing metadata. The archive is retained and extracted files receive SHA-256 entries in the manifest. [Zenodo record](https://zenodo.org/records/7695412) · [Dryad dataset](https://doi.org/10.5061/dryad.905qfttq9)

```bash
poreflux data list
poreflux data inspect hg002
poreflux data download hg002 --out data/raw/hg002 --max-download-gb 5
poreflux data verify --manifest data/raw/hg002/manifest.json
poreflux reference download hg002 --out data/references
```

The reference command downloads both haplotypes of T2T-HG002 v1.1, checks the gzip stream, indexes the FASTA with samtools and records the local SHA-256, contigs and GenBank accessions GCA_018852605.3 and GCA_018852615.3. All Python coordinates and truth-table intervals are zero-based, half-open. An existing plain FASTA can be indexed with `poreflux reference index --reference path/to/assembly.fa`. [Assembly release](https://github.com/marbl/HG002)

## Prepare training reads

```bash
poreflux data convert --input data/raw/hg002/manifest.json --format pod5 --out data/raw/hg002/pod5
poreflux basecall --input data/raw/hg002/pod5 --reference data/references/hg002v1.1.fasta \
    --model sup --device cuda:0 --out data/basecalls/hg002.bam
```

Conversion checks every read ID, raw sample digest, sample rate, offset and scale. The calibration is in pA per ADC unit. For SLOW5/BLOW5, scale is range divided by digitisation. For POD5 it comes from the read's calibration record. Dorado's model selection uses the converted run metadata. Inspect the flow cell, kit, sampling rate and resolved model in the BAM read-group header before choosing the Remora levels table. For offline execution, supply the already downloaded model directory to `--model`. [Dorado simplex calling](https://software-docs.nanoporetech.com/dorado/latest/basecaller/simplex/) · [blue-crab](https://github.com/Psy-Fer/blue-crab)

Set `levels` in `configs/prepare_hg002.yaml` to a compatible **Remora-format k-mer level table**. This external table guides alignment. Its units and centering must match the selected chemistry and Remora settings. The fitted PoreFlux current model is independently estimated in pA. The raw read, BAM and FASTA paths in this configuration must refer to the same experiment. [Remora](https://github.com/nanoporetech/remora) · [ONT k-mer models](https://github.com/nanoporetech/kmer_models)

```bash
poreflux prepare --dataset hg002 --config configs/prepare_hg002.yaml --out data/processed/hg002
poreflux data validate --input data/processed/hg002
poreflux data stats --input data/processed/hg002
poreflux split --input data/processed/hg002 --strategy chromosome --seed 42 --out data/splits/hg002
```

The equivalent explicit alignment command is `poreflux align-signal --backend remora --reads DIR --bam BAM --reference FASTA --levels TABLE --out DIR`. Move tags and CIGAR provide the initial mapping in Remora. Signal refinement uses reference anchoring, rough rescaling and a banded mapping update. BAM reference bases must agree with the FASTA. Ambiguous bases, deletions and mismatches are masked. The read-level filtering report is written beside the dataset. Reference-based masking can preferentially retain easier regions. Refinement boundaries are estimates of base occupancy, and zero-sample events are retained.

Each shard stores complete aligned pA segments, oriented molecular sequences, event boundaries and validity masks. The Parquet index includes the original signal offset, reference interval, calibration and mapping metadata. Both haplotypes of a chromosome share a partition. Group assignment uses observed sample counts with an approximate 80/10/10 target. Inspect the realized allocation, especially for small datasets. Region splitting excludes reads crossing block boundaries. Region indices on divergent haplotypes do not establish sequence independence. The chromosome strategy is preferable for this diploid assembly. Repeat-associated redundancy can persist across chromosomes.

## Train and resume

```bash
poreflux train --model pore --config configs/hg002.yaml
poreflux train --model duration --config configs/hg002.yaml
poreflux train --config configs/smoke_test.yaml
poreflux train --config configs/residual_diffusion.yaml
poreflux train --config configs/full_diffusion.yaml
# Resume an interrupted run with its original configuration and split.
poreflux train --config configs/residual_diffusion.yaml --resume models/hg002/latest.pt
```

The pore and duration fits use the same training-only sufficient statistics. Either prior checkpoint contains both pieces needed for simulation. Per-context mean current, within-read variance, zero-dwell frequency and positive log-dwell moments are estimated from aligned samples. Unseen contexts fall back to pooled estimates. The configured k is a statistical context width. Embedding indices distinguish unknown/edge context from padding. Read-wide current shift, linear drift and log-speed offsets are fitted jointly as a profile and resampled together per generated molecule. Set `drift: false` for constant-shift conditioning. Positive dwell samples use a rounded log-normal approximation.

The denoiser is a 1D convolutional U-Net. Sample-level conditioning includes learned k-mer embeddings, expected current, event duration and read effects. It predicts Gaussian forward-process noise with a masked squared-error objective. The residual mode uses a training-set residual scale. The full mode uses training-set physical current mean and standard deviation. Both transformations are reversible. The HG002 configuration contains 23,823,169 denoiser parameters, 8,192-sample windows and a 1,000-step cosine schedule. The smaller smoke configuration runs four optimizer updates. These settings are starting points for an experiment. Validation loss uses a fixed sampled validation batch, so it is only a development diagnostic.

AdamW, cosine learning-rate decay, gradient accumulation, clipping, optional BF16 and EMA are configurable. Set `workers` for prefetching, `patience` for validation-based early stopping, or `tensorboard: true` when TensorBoard is installed. Checkpoints include the fitted priors, optimizer, scheduler, EMA weights, noise-generator state and deterministic window indices and split fingerprint. Training writes one replaceable checkpoint and JSONL metrics. Resume from trusted local checkpoints. [DDPM](https://arxiv.org/abs/2006.11239) · [DDIM](https://arxiv.org/abs/2010.02502)

## Simulate and basecall

Select a converted POD5 from the training run to supply instrument calibration and acquisition metadata. The simulator checks its chemistry and sampling rate against the checkpoint. Set `TEMPLATE` to that file's actual path.

```bash
poreflux simulate --reference data/references/hg002v1.1.fasta --checkpoint models/hg002/latest.pt \
    --reads 10 --min-length 1000 --max-length 20000 --seed 42 --device cuda \
    --template "$TEMPLATE" --out results/hg002_simulation

poreflux basecall --input results/hg002_simulation/reads.pod5 --reference data/references/hg002v1.1.fasta \
    --model sup --device cuda:0 --out results/hg002_simulation/basecalls.bam
```

Use `--coverage` in place of `--reads` for a total-base target across the selected intervals (or the indexed reference), including both haplotypes when present. A positive storage budget can be set with `--max-output-gb`. Use `--intervals targets.bed` to sample disjoint regions and `--shard-reads 1000` to bound each POD5 shard. The length model is clipped log-normal, or an empirical sample supplied with `--lengths`. For each length, the sampler weights contigs by their number of valid start positions. Strand is sampled independently. Set `--format hdf5` for current-only work without a POD5 template. The `pipeline` command accepts the same simulation arguments plus `--model` and also produces basecalls, sorted BAM, an index, compressed FASTQ and read-error metrics.

Diffusion uses overlapping windows and conditions the next reverse trajectory on a forward-noised copy of the preceding overlap. Previously generated overlap samples are retained. The assumed read profile and sampled durations persist across windows. Use `--method gaussian` or `--method empirical` to select fitted baseline generators. Use `--sampler ddpm --steps 1000` for a 1,000-step checkpoint, or `--sampler ddim --steps 50` for accelerated inference. `--batch N` advances the windows of N reads through each network call. Every read keeps its own noise stream, so reads and durations are unchanged and current differs from `--batch 1` only by floating-point rounding. On CPU and Apple MPS it gave little or no speedup, so the default is 1. Determinism is tested on CPU with fixed software and seeds. Cross-device numerical identity is unverified.

Outputs include `truth.fasta`, `truth.tsv`, `truth.bam`, `signals.h5`, settings and runtime statistics. The BAM contains perfect alignments of the original molecular sequences. HDF5 retains dwell arrays and sample positions where a generated window extends an earlier one. POD5 export quantizes using the template's calibration and ADC limits, records clipping and rereads the file to check every generated ADC digest. The read IDs and run acquisition ID are generated. Template-based instrument metadata and the single-channel timing model are simplifications.

## Compare methods

```bash
poreflux evaluate paired --real data/processed/hg002 --split data/splits/hg002/split.json \
    --models gaussian=gaussian=models/hg002/latest.pt empirical=empirical=models/hg002/latest.pt \
             residual=diffusion=models/hg002/latest.pt full=diffusion=models/full_diffusion/latest.pt \
    --limit 32 --replicates 3 --bootstrap 500 --seed 42 --device cuda --out results/paired
poreflux plot --input results/paired/paired.tsv --out results/paired/distances.pdf

poreflux evaluate signal --real data/processed/hg002 --split data/splits/hg002/split.json \
    --simulated results/hg002_simulation --out results/signal
poreflux evaluate dataset --real data/processed/hg002 --split data/splits/hg002/split.json \
    --simulated results/hg002_simulation --out results/dataset
poreflux evaluate reads --truth results/hg002_simulation/truth.fasta \
    --basecalls results/hg002_simulation/basecalls.bam --out results/reads
```

The paired benchmark takes the longest contiguous valid interval of each selected test molecule. Every method receives the same sequence and replicate seed. The TSV records amplitude and dwell Wasserstein distances, lag-one correlation, drift, spectral summaries, speed and boundary jumps. Replicate distances are averaged within a molecule before estimating differences from the first method. The percentile bootstrap resamples whole reads. Dependence within a sequencing run limits generalization to new runs. The plot accepts PDF, PNG or SVG output.

The unpaired signal report describes distribution shifts across the two read mixtures. Its amplitude histograms sample equal numbers of observations per molecule. Dataset metrics report counts, yield, N50, N90 and strand. Read evaluation reports soft clipping, orientation, trinucleotide errors, same-base homopolymer count differences and empirical error by reported Phred score. It globally aligns each called molecule to its own independently saved sequence with edlib. Error rates use called truth bases as the denominator, and calling yield uses all truth molecules. Downstream variant calling on this 20,000-read subset would require a separate design with sufficient coverage and appropriate truth regions.

## Python API and validation

```python
from pathlib import Path
from poreflux.storage import Dataset, load_split
from poreflux.simulation import Generator

data = Dataset("data/processed/hg002")
held_out = load_split(data, Path("data/splits/hg002/split.json"))["test"]
read = data[held_out[0]]
model = Generator("models/hg002/latest.pt", "diffusion", "cpu")
current_pa, dwell_samples, joins = model.generate(
    read.sequence, seed=7, window=8192, overlap=1024, steps=50, sampler="ddim"
)
```

Ordinary tests use temporary directories. The opt-in tests in `tests/test_experimental.py` run when their `POREFLUX_RAW`, `POREFLUX_POD5`, `POREFLUX_BAM`, `POREFLUX_REFERENCE`, `POREFLUX_LEVELS`, `POREFLUX_MODEL`, `POREFLUX_TEMPLATE` and `POREFLUX_CHECKPOINT` inputs are supplied. Offline mathematical and structural tests include Gaussian forward-process moments, masking, reverse sampling, mid-run checkpoint restoration, matching seed behavior, same-sequence comparisons and windowed generation at 1, 10, 50 and 100 kb. These long-read tests measure structural consistency on fixtures.

The current implementation uses one chemistry per fit and an empirical current lookup. Additional acquisition artefacts, modified bases, RNA, cross-run validation and whole-genome benchmarking remain research extensions. The principal experimental question is whether conditioned residual diffusion improves held-out signal and basecalling error distributions over the fitted baselines.
