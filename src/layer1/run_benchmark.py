"""Random-order paired benchmark, aggregate scoring and provenance."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from map_engine import recover

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["multi", "hnsw", "dense", "unpruned", "packed"]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_exact():
    # Regression against the reference implementation on missing calls, reversals,
    # duplicate columns, low-information columns and complete ties.
    with threadpool_limits(1):
        for seed in range(5):
            rng = np.random.default_rng(seed)
            a = rng.integers(0, 3, (45, 96), dtype=np.int8)
            a[:, :3] = 0
            a[:, 6:10] = a[:, [5]]
            b = np.where(rng.random(96) < .5, 2-a, a)[:, rng.permutation(96)].copy()
            a[rng.random(a.shape) < .04] = -1
            b[rng.random(b.shape) < .09] = -1
            b[:3, :4] = np.roll(b[:3, :4], 1, axis=0)
            values = [recover(a[:30], b[:30], a[30:], b[30:], method) for method in ("dense", "unpruned", "packed")]
            assert values[0][3] == values[1][3] == values[2][3]
            assert set(zip(*values[0][:3])) == set(zip(*values[1][:3])) == set(zip(*values[2][:3]))
            assert len(values[0][0]) > 0


def score(gold_path, report_dir, claimed_shared):
    with np.load(gold_path) as z:
        left, right, flip, group, mate = [z[x] for x in ("left_keys", "query_keys", "reverse", "group", "mate")]
    mapping = pd.read_csv(report_dir/"map.tsv", sep="\t")
    i, j, reverse = mapping.to_numpy(dtype=int).T
    assert len(set(i)) == len(i) == len(set(j))
    assert np.all((0 <= i) & (i < len(left))) and np.all((0 <= j) & (j < len(right)))
    assert len(np.intersect1d(left, right)) == claimed_shared
    good_pos = left[i] == right[j]
    good = good_pos & (flip[j] == reverse)
    query = pd.read_csv(report_dir/"queries.tsv", sep="\t")
    q, hits = query.query_row.to_numpy(int), query.left_row.to_numpy(int)
    assert np.array_equal(q, np.flatnonzero(group != "anchor"))
    positive = hits >= 0
    assert len(set(hits[positive])) == positive.sum()
    part, target = group[q], mate[q]
    represented = part == "represented"
    counts = dict(linked_markers=len(i), correct_markers=int(good.sum()),
                  wrong_locus=int((~good_pos).sum()), wrong_orientation=int((good_pos & ~good).sum()),
                  true_id=int((represented & positive & (target == hits)).sum()),
                  represented_wrong=int((represented & positive & (target != hits)).sum()),
                  map_sha256=file_hash(report_dir/"map.tsv"), calls_sha256=file_hash(report_dir/"queries.tsv"))
    for level in ["represented", "omitted", "screen_negative", "indeterminate"]:
        counts[level] = int((part == level).sum())
        counts[level+"_linked"] = int(((part == level) & positive).sum())
    return counts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    dest = args.out
    dest.mkdir(parents=True, exist_ok=True)
    frozen = {p.name: file_hash(p) for p in sorted((ROOT/"code").glob("*.py"))
              if p.stem in ("audit_cli", "map_engine", "packed_match", "panel_io", "prepare_challenges", "run_benchmark")}
    design = json.loads((args.work/"design.json").read_text())
    (dest/"benchmark_design.json").write_text(json.dumps(design, indent=2))
    check_exact()
    versions = {name: importlib.metadata.version(name) for name in
                ("numpy", "pandas", "scipy", "numba", "llvmlite", "faiss-cpu", "psutil", "threadpoolctl")}
    environment = dict(python=sys.version.split()[0], platform=platform.platform(), cpu=platform.processor(),
                       threads=1, cpu_count=os.cpu_count(), packages=versions, libraries=threadpool_info(),
                       programs_sha256=frozen, order_seed=61031,
                       timer="Pre-read submitted files, isolated processes, fsync reports; warm OS input cache")
    (dest/"benchmark_environment.json").write_text(json.dumps(environment, indent=2))
    order = np.random.default_rng(61031)
    cases = [case for case in design["cases"] if case["status"] == "ready"]
    results = []
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    blocks = [(case, 0) for case in cases]
    for case in cases:
        if (case["size"], case["condition"], case["seed"]) == (10000, "primary", 0):
            blocks.extend((case, repetition) for repetition in range(1, 5))
    for block_ix in order.permutation(len(blocks)):
        case, repetition = blocks[block_ix]
        name = case["case"]
        folder = args.work/"blinded"/name
        outputs = {}
        for method in order.permutation(METHODS):
            method = str(method)
            # Explicitly pre-read each submitted file for every arm; no admin cache manipulation.
            for f in folder.iterdir():
                f.read_bytes()
            run_dir = args.work/"predictions"/name/method
            command = [sys.executable, str(ROOT/"code/audit_cli.py"), "--input", str(folder),
                       "--output", str(run_dir), "--method", method]
            start = time.perf_counter()
            received = subprocess.run(command, env=env, capture_output=True, text=True)
            cli_seconds = time.perf_counter()-start
            if received.returncode:
                raise RuntimeError(received.stderr)
            metrics = json.loads(received.stdout)
            scored = score(args.work/"gold"/(name+".npz"), run_dir, case["shared"])
            outputs[method] = scored
            results.append(dict(**case, method=method, repetition=repetition,
                                execution=len(results)+1, cli_s=cli_seconds, **metrics, **scored))
        for key in ("map_sha256", "calls_sha256"):
            if not (outputs["dense"][key] == outputs["packed"][key] == outputs["unpruned"][key]):
                raise ValueError(f"Dense/packed {key} disagree in {name}")
        # Atomic progress; no partial table enters a successful package.
        partial = dest/"benchmark_runs.partial.csv"
        pd.DataFrame(results).to_csv(partial, index=False)
        print(name, len(results), flush=True)
    partial.replace(dest/"benchmark_runs.csv")


if __name__ == "__main__":
    main()
