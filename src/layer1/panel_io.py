"""Portable PLINK 1 SNP-major BED I/O for a de-identified benchmark submission."""
from pathlib import Path

import numpy as np
import pandas as pd

DECODE = np.array([0, -1, 1, 2], dtype=np.int8)
ENCODE = np.array([1, 0, 2, 3], dtype=np.uint8)  # indexed by dosage + 1


def write_panel(prefix, calls, coordinates=None):
    prefix = Path(prefix)
    n, m = calls.shape
    if np.any((calls < -1) | (calls > 2)):
        raise ValueError("Expected -1, 0, 1 or 2 dosage codes")
    with prefix.with_suffix(".bed").open("wb") as bed:
        bed.write(bytes((108, 27, 1)))
        for lo in range(0, m, 2048):
            encoded = ENCODE[calls[:, lo:lo+2048].T + 1]
            padded = np.pad(encoded, ((0, 0), (0, (-n) % 4)))
            packed = (padded[:, 0::4] | (padded[:, 1::4] << 2) |
                      (padded[:, 2::4] << 4) | (padded[:, 3::4] << 6))
            bed.write(packed.tobytes())
    with prefix.with_suffix(".bim").open("w", encoding="ascii") as bim:
        for j in range(m):
            chrom, pos = (0, 0) if coordinates is None else divmod(int(coordinates[j]), 10**9)
            bim.write(f"{chrom}\tv{j}\t0\t{pos}\t0\t0\n")
    with prefix.with_suffix(".fam").open("w", encoding="ascii") as fam:
        for i in range(n):
            fam.write(f"0 {prefix.name}{i} 0 0 0 -9\n")


def read_panel(prefix):
    prefix = Path(prefix)
    fam = pd.read_csv(prefix.with_suffix(".fam"), sep=r"\s+", header=None, dtype=str)
    bim = pd.read_csv(prefix.with_suffix(".bim"), sep=r"\s+", header=None, dtype=str)
    if fam.shape[1] != 6 or bim.shape[1] != 6 or fam.duplicated([0, 1]).any():
        raise ValueError(f"Invalid participant or marker table for {prefix.name}")
    n = len(fam)
    stride = (n + 3) // 4
    raw = np.fromfile(prefix.with_suffix(".bed"), dtype=np.uint8)
    if tuple(raw[:3]) != (108, 27, 1) or raw.size != 3 + len(bim) * stride:
        raise ValueError(f"Invalid SNP-major BED file for {prefix.name}")
    matrix = raw[3:].reshape(len(bim), stride)
    calls = np.empty((n, len(bim)), dtype=np.int8)
    for offset in range(4):
        group = calls[offset::4]
        group[:] = DECODE[(matrix[:, :len(group)] >> (2 * offset)) & 3].T
    coordinates = bim[0].astype(np.int64).to_numpy() * 10**9 + bim[3].astype(np.int64).to_numpy()
    return calls, coordinates
