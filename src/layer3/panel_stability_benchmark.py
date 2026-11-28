"""Fit the multi-statistic and compact-panel classifier recipes on each verified composition."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from openset_panel_benchmark import GROUP_COLUMNS, Design, SOURCES, TARGETS, datasets
from compact_panels import TEMPLATE_BUDGETS, make_panels


def fit_fold(root, source, variant):
    private = root / "private_alignment"
    meta = pd.read_csv(private / "records.csv")
    meta["comp"] = meta[GROUP_COLUMNS[variant]]
    fit, _, _, _, query, targets, _ = datasets(meta, Design(f"file_{source}", "file", source))
    supported = all((fit.target == target).sum() >= 8 and
                    fit.loc[fit.target == target, "comp"].nunique() >= 5 for target in targets)
    if not supported:
        return [], [], []
    raw = np.load(private / "raw_matrix.npy", mmap_mode="r")
    keys = np.load(private / "raw_keys.npy")
    reversals = pd.read_csv(root / "Audit/replicated_relative_reversals.csv")
    keep = ~np.isin(keys, reversals.key)
    matrix = raw if keep.all() else raw[:, keep]
    with threadpool_limits(1):
        bench, overlap, _, _, ranked = make_panels(
            matrix, keys[keep], fit.row.to_numpy(), query.row.to_numpy(),
            pd.Categorical(meta.target, categories=TARGETS).codes,
            query[["target"]].reset_index(drop=True), fit.comp.to_numpy(), source,
        )
    for table in (bench, overlap, ranked):
        for record in table:
            record["variant"] = variant
    return bench, overlap, ranked


def write_comparisons(ranked, output):
    rows = []
    ranked = ranked[ranked.ranking.isin(["Delta", "FST", "In"])]
    for (source, selector), subset in ranked.groupby(["source", "ranking"]):
        arms = {variant: frame.sort_values("rank") for variant, frame in subset.groupby("variant")}
        for variant in GROUP_COLUMNS.keys() - {"primary"}:
            for budget in TEMPLATE_BUDGETS:
                primary = arms["primary"].head(budget)
                alternative = arms[variant].head(budget)
                if min(len(primary), len(alternative)) < budget:
                    continue
                # The harmonized key also contains the allele class. A coordinate may
                # repeat in other datasets. Require unique positions before comparing.
                left = set(zip(primary.chromosome, primary.position))
                right = set(zip(alternative.chromosome, alternative.position))
                if len(left) != budget or len(right) != budget:
                    raise ValueError("Nonunique positions require allele-level keys for comparison")
                shared = len(left & right)
                rows.append(dict(held_release=source, ranking=selector, nominal_SNPs=budget,
                                 sensitivity=variant, shared_loci=shared,
                                 shared_fraction=shared/budget, jaccard=shared/len(left | right)))
    result = pd.DataFrame(rows).sort_values(["held_release", "ranking", "nominal_SNPs", "sensitivity"])
    result.to_csv(output, index=False, float_format="%.10g")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = {(variant, source): pool.submit(fit_fold, args.run, source, variant)
                 for variant in GROUP_COLUMNS for source in SOURCES}
        results = []
        for key, task in tasks.items():
            result = task.result()
            print(*key, len(result[0]), "model rows", flush=True)
            results.append(result)
    rows, overlaps, rankings = (pd.DataFrame([row for table in tables for row in table])
                                for tables in zip(*results))
    rows.to_csv(args.out / "closed_set_models.csv", index=False, float_format="%.10g")
    overlaps.to_csv(args.out / "full_fit_rank_overlap.csv", index=False)
    write_comparisons(rankings, args.out / "rank_agreement_with_primary.csv")


if __name__ == "__main__":
    main()
