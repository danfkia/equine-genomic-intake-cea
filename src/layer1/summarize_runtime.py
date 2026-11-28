"""Summarize the fixed-seed repeated timing block in the released benchmark."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parent
METHODS = ("packed", "unpruned", "dense", "multi", "hnsw")
PAIRS = ("ABC_Mousavi", "ABC_Sadeghi", "BazvandExotic_Petersen")


def summarize(runs):
    with runs.open(encoding="utf-8-sig", newline="") as stream:
        measurements = [
            row for row in csv.DictReader(stream)
            if row["size"] == "10000" and row["condition"] == "primary"
            and row["seed"] == "0" and row["status"] == "ready"
        ]
    rows = []
    for pair in PAIRS:
        packed = {
            r["repetition"]: float(r["file_to_report_s"])
            for r in measurements if r["pair"] == pair and r["method"] == "packed"
        }
        for method in METHODS:
            block = [
                r for r in measurements if r["pair"] == pair and r["method"] == method
            ]
            if len(block) != 5 or {r["repetition"] for r in block} != set(packed):
                raise ValueError(f"Incomplete matched timing runs for {pair} / {method}")
            if len({r["input_sha256"] for r in measurements if r["pair"] == pair}) != 1:
                raise ValueError(f"The repeated runs use different inputs for {pair}")
            row = {"pair": pair, "method": method, "runs": len(block)}
            for column in ("file_to_report_s", "process_peak_mib", "cli_s"):
                values = [float(r[column]) for r in block]
                row[f"{column}_median"] = statistics.median(values)
                row[f"{column}_min"] = min(values)
                row[f"{column}_max"] = max(values)
            row["paired_file_time_ratio_to_packed_median"] = statistics.median(
                float(r["file_to_report_s"]) / packed[r["repetition"]] for r in block
            )
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT.parent /
                        "CEA_Submission_Package" / "results" / "benchmark_runs.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "runtime_benchmark_summary.csv")
    args = parser.parse_args()
    rows = summarize(args.runs)
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

