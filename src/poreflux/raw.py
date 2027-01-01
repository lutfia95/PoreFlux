from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Signal:
    read_id: str
    adc: np.ndarray
    scale: float
    offset: float
    rate: float
    metadata: dict

    @property
    def current(self):
        return calibrate(self.adc, self.scale, self.offset)


def calibrate(adc, scale, offset):
    if not np.isfinite([scale, offset]).all() or scale <= 0:
        raise ValueError("invalid calibration")
    return (np.asarray(adc, dtype=np.float32) + offset) * scale


def quantize(current, scale, offset, low=-32768, high=32767):
    calibrate([], scale, offset)
    values = np.rint(np.asarray(current) / scale - offset)
    if not np.isfinite(values).all() or low < -32768 or high > 32767 or low > high:
        raise ValueError("invalid current or ADC limits")
    return values.clip(low, high).astype(np.int16), int(
        np.count_nonzero((values < low) | (values > high))
    )


def reads(path, ids=None):
    path = Path(path)
    if path.suffix == ".pod5":
        import pod5

        with pod5.Reader(path) as source:
            for read in source.reads(selection=ids):
                info = read.run_info
                yield Signal(
                    str(read.read_id),
                    read.signal,
                    read.calibration.scale,
                    read.calibration.offset,
                    info.sample_rate,
                    dict(
                        run=info.acquisition_id,
                        flow_cell=info.flow_cell_product_code,
                        kit=info.sequencing_kit,
                        channel=read.pore.channel,
                        start_sample=read.start_sample,
                    ),
                )
    elif path.suffix in {".blow5", ".slow5"}:
        import pyslow5

        source = pyslow5.Open(str(path), "r")
        try:
            records = (
                source.seq_reads(aux="all")
                if ids is None
                else (source.get_read(i, aux="all") for i in ids)
            )
            for record in records:
                group = record["read_group"]
                header = source.get_all_headers(read_group=group)
                yield Signal(
                    record["read_id"],
                    record["signal"],
                    record["range"] / record["digitisation"],
                    record["offset"],
                    record["sampling_rate"],
                    dict(
                        header=header,
                        group=group,
                        channel=record.get("channel_number"),
                        start_sample=record.get("start_time"),
                    ),
                )
        finally:
            source.close()
    else:
        raise ValueError(f"unsupported signal file: {path}")


def signatures(path):
    result = {}
    for read in reads(path):
        if read.read_id in result:
            raise ValueError("duplicate read id")
        result[read.read_id] = (
            hashlib.sha256(read.adc.astype("<i2").tobytes()).digest(),
            (read.rate, read.scale, read.offset),
        )
    if not result:
        raise ValueError("empty signal file")
    return result


def convert(source, out):
    if source.suffix == ".json":
        entries = json.loads(source.read_text())["members"]
        inputs = [
            source.parent / k for k in entries if Path(k).suffix in {".slow5", ".blow5"}
        ]
    else:
        inputs = [source]
    if not inputs:
        raise ValueError("manifest contains no raw reads")
    out.mkdir(parents=True, exist_ok=True)
    for path in inputs:
        target = out / (path.stem + ".pod5")
        if target.exists():
            raise FileExistsError(target)
        with tempfile.TemporaryDirectory(dir=out) as temp:
            staged = Path(temp) / target.name
            subprocess.run(["blue-crab", "s2p", path, "-o", staged], check=True)
            a, b = signatures(path), signatures(staged)
            if a.keys() != b.keys() or any(
                a[k][0] != b[k][0] or not np.allclose(a[k][1], b[k][1], rtol=1e-6)
                for k in a
            ):
                raise ValueError("conversion changed read IDs, samples or calibration")
            staged.rename(target)
