"""Audit two submitted BED panels using fitting/verification pairs. No gold input."""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

from map_engine import recover
from panel_io import read_panel


def scan(left, right, positions, reference, queries):
    order = np.argsort(positions)
    selected = []
    previous = -10**12
    for j in order:
        if positions[j] - previous >= 100000:
            selected.append(j)
            previous = positions[j]
    selected = np.asarray(selected, dtype=int)
    parity = (positions[selected] // 10**9) % 2
    eligible = len(order) >= 600 and np.bincount(parity, minlength=2).min() >= 250
    linked = np.full(len(queries), -1, dtype=int)
    if not eligible:
        return linked, False
    match = np.ones((len(reference), len(queries)), dtype=bool)
    for half in (0, 1):
        cols = selected[parity == half]
        a, b = left[np.ix_(reference, cols)], right[np.ix_(queries, cols)]
        a_call, b_call = (a >= 0).astype("f4"), (b >= 0).astype("f4")
        a_het, b_het = (a == 1).astype("f4"), (b == 1).astype("f4")
        n = a_call @ b_call.T
        one, two = a_het @ b_call.T, a_call @ b_het.T
        wrong = one + two - 2*(a_het @ b_het.T)
        match &= (n >= 200) & (np.minimum(one, two) >= 20) & (wrong <= .02*n)
    i, j = np.nonzero(match)
    ok = (match.sum(1)[i] == 1) & (match.sum(0)[j] == 1)
    linked[j[ok]] = reference[i[ok]]
    return linked, True


def prepare_engine(method):
    if method in {"packed", "unpruned"}:
        from packed_match import packed_search
        # Load compiled code or compile it once. CLI latency includes this stage.
        sample = np.zeros((30, 2), dtype=np.int8)
        packed_search(sample, sample, prune=method=="packed")
    if method == "hnsw":
        import faiss
        faiss.omp_set_num_threads(1)


def run(folder, destination, method):
    prepare_engine(method)
    process = psutil.Process()
    io_start = process.io_counters()
    cpu_start, start = time.process_time(), time.perf_counter()
    left, coordinates = read_panel(folder/"left")
    query, _ = read_panel(folder/"query")
    anchors = pd.read_csv(folder/"anchors.tsv", sep="\t").to_numpy(dtype=int)
    if (anchors.shape != (45, 2) or np.any(anchors < 0) or np.any(anchors[:, 0] >= len(left))
            or np.any(anchors[:, 1] >= len(query)) or any(len(np.unique(v)) != 45 for v in anchors.T)):
        raise ValueError("Supply 30 distinct fitting and 15 distinct verification pairs")
    fit, check = anchors[:30], anchors[30:]
    ingested = time.perf_counter()
    i, j, flips, candidates = recover(left[fit[:, 0]], query[fit[:, 1]], left[check[:, 0]],
                                       query[check[:, 1]], method)
    mapped = time.perf_counter()
    ref = np.setdiff1d(np.arange(len(left)), anchors[:, 0])
    test = np.setdiff1d(np.arange(len(query)), anchors[:, 1])
    # Heterozygote status is invariant to the inferred dosage orientation.
    linked, eligible = scan(left[:, i], query[:, j], coordinates[i], ref, test)
    scanned = time.perf_counter()
    destination.mkdir(parents=True, exist_ok=True)
    map_rows = pd.DataFrame(dict(left_row=i, query_row=j, reverse=flips.astype(int))).sort_values("left_row")
    report = pd.DataFrame(dict(query_row=test, left_row=linked,
                               action=np.where(linked >= 0, "link", "refer" if eligible else "insufficient_map")))
    for data, name in [(map_rows, "map.tsv"), (report, "queries.tsv")]:
        with (destination/name).open("w", encoding="utf-8", newline="") as out:
            data.to_csv(out, sep="\t", index=False)
            out.flush()
            os.fsync(out.fileno())
    end = time.perf_counter()
    cpu_end = time.process_time()
    io_end = process.io_counters()
    memory = process.memory_info()
    if hasattr(memory, "peak_wset"):
        peak_mb = memory.peak_wset / 2**20
    else:
        import resource
        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = raw / (2**20 if platform.system() == "Darwin" else 1024)
    return dict(file_to_report_s=end-start, cpu_s=cpu_end-cpu_start, ingest_s=ingested-start,
                mapping_s=mapped-ingested, scan_s=scanned-mapped, report_s=end-scanned,
                process_peak_mib=peak_mb, os_read_bytes=io_end.read_bytes-io_start.read_bytes,
                os_write_bytes=io_end.write_bytes-io_start.write_bytes,
                method_candidates=candidates, audit_eligible=bool(eligible))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=["packed", "unpruned", "dense", "multi", "hnsw"], required=True)
    args = parser.parse_args()
    with threadpool_limits(1):
        print(json.dumps(run(args.input, args.output, args.method)))
