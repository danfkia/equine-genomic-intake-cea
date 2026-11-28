"""Matched missingness patterns on the same native assay, anchors, model and horses."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import fixed_panel_rescue as rescue

HERE = Path(__file__).resolve().parent
N_DRAWS = 12
SEED = 582691
METHODS = ("packed", "repair", "uniform_score", "oracle")


def perturb_pair(native, rng):
    rows, loci = native.shape
    batch_rows = rng.choice(rows, int(.4 * rows), replace=False)
    batch_cols = rng.choice(loci, int(.25 * loci), replace=False)
    cell_budget = len(batch_rows) * len(batch_cols)
    block = np.zeros(native.shape, dtype=bool)
    block[np.ix_(batch_rows, batch_cols)] = True
    scattered = np.zeros(native.shape, dtype=bool)
    scattered.ravel()[rng.choice(native.size, cell_budget, replace=False)] = True
    valid = native >= 0
    if scattered.sum() != block.sum():
        raise AssertionError("Masks must have identical cell budgets")
    jointly_available = np.flatnonzero(valid & ~scattered & ~block)
    # Perturb exactly the same genotypes by the same amount in both conditions.
    nerror = int(.01 * min(np.count_nonzero(valid & ~m) for m in (scattered, block)))
    err_idx = rng.choice(jointly_available, nerror, replace=False)
    noisy = native.copy()
    noisy.ravel()[err_idx] = (noisy.ravel()[err_idx] + rng.integers(1, 3, nerror, dtype=np.int8)) % 3
    conditions = {}
    for label, mask in (("scattered", scattered), ("block", block)):
        query = noisy.copy()
        query[mask] = -1
        changes = np.count_nonzero((query >= 0) & (query != native))
        if changes != nerror:
            raise AssertionError("Observed genotype-error counts differ")
        conditions[label] = (query, int((valid & mask).sum()))
    affected = np.isin(np.arange(rows), batch_rows)
    return conditions, affected, cell_budget, nerror


def summary_table(all_actions):
    metrics = ["mapped", "correct_oriented", "wrong_mapping", "known_qc", "outside_qc",
               "known_correct", "known_wrong", "outside_accepted", "known_referrals",
               "outside_referrals", "known_qc_inside_block", "known_qc_outside_block"]
    outputs = []
    for (site, geometry, method), group in all_actions.groupby(["source","geometry","method"], sort=False):
        if group.draw.nunique() != N_DRAWS or len(group) != N_DRAWS:
            raise ValueError("Missing technical draw")
        for metric in metrics:
            s = group[metric]
            outputs.append(dict(source=site, geometry=geometry, method=method, metric=metric,
                                draws=len(s), minimum=s.min(), median=s.median(), maximum=s.max(),
                                draws_above_zero=int((s > 0).sum())))
    return pd.DataFrame(outputs)


def run(args):
    b = rescue.bridge
    sys.path.insert(0, str(args.release / "sources/windows_study/Code"))
    import benchmark_panels as study
    from calibration import calibrate
    from compact_panels import estimators, genotype_scale
    from sources import digest, read_bim
    sys.path.insert(0, str(args.release / "code"))
    from panel_io import read_panel
    from map_engine import recover

    align = args.cache / "private_alignment"
    records = pd.read_csv(align / "records.csv").assign(comp=lambda d: d.component)
    calls = np.load(align / "raw_matrix.npy", mmap_mode="r")
    keys = np.load(align / "raw_keys.npy")
    reverse_exclusion = pd.read_csv(args.cache / "Audit/replicated_relative_reversals.csv").key
    if len(reverse_exclusion):
        keep = ~np.isin(keys, reverse_exclusion)
        keys, calls = keys[keep], calls[:, keep]
    y = pd.Categorical(records.target, categories=study.TARGETS).codes
    pairs = {p["pair"]: p for p in json.loads((args.work / "design.json").read_text())["pairs"]}
    locked = pd.read_csv(args.release / "results/benchmark_runs.csv")
    abc_path = args.data / "ABC/ABC_dataset"
    if digest(abc_path.with_suffix(".bim")) != pairs["ABC_Mousavi"]["source_hashes"]["ABC/ABC_dataset.bim"]:
        raise ValueError("Trusted panel mismatch")
    abc, _ = read_bim(abc_path, "ABC")
    ref_keys = abc.set_index("coordinate", verify_integrity=True).key
    actions, pairs_out = [], []
    for site_index, site in enumerate(b.SITES):
        name = "ABC_" + site
        case = name + "_10000_observed_0"
        folder = args.work / "blinded" / case
        expected = locked[locked.case.eq(case) & locked.method.eq("packed") & locked.repetition.eq(0)].iloc[0]
        inputs_hash = hashlib.sha256("".join(digest(f) for f in sorted(folder.iterdir())).encode()).hexdigest()
        if inputs_hash != expected.input_sha256:
            raise ValueError("Blinded input checksum mismatch")
        left, coords = read_panel(folder / "left")
        native, _ = read_panel(folder / "query")
        anchors = pd.read_csv(folder / "anchors.tsv", sep="\t").to_numpy(int)
        a, v = anchors[:30], anchors[30:]
        train, _, _, cal, holdout, _, _ = study.datasets(records, study.Design("file_" + site, "file", site))
        fit, cal = train.row.to_numpy(), cal.row.to_numpy()
        ranks, _, _ = study.rank_fit(calls, keys, fit, y)
        universe = ref_keys.loc[coords].to_numpy()
        ordered = ranks["In"]
        panel = ordered[np.isin(keys[ordered], universe)][:b.BUDGET]
        col = pd.Series(np.arange(len(universe)), index=universe).loc[keys[panel]].to_numpy()
        if len(col) != 192:
            raise ValueError("Missing fixed assay")
        raw_fit, raw_cal = calls[np.ix_(fit, panel)], calls[np.ix_(cal, panel)]
        fit_x, cal_x = genotype_scale(raw_fit, [raw_cal])
        model = estimators("RF", study.SEED, len(fit)).fit(fit_x, y[fit])
        unc = 1 - model.predict_proba(cal_x).max(axis=1)
        cutoff = calibrate(np.column_stack([np.zeros_like(unc), unc]), "confidence", y[cal], np.arange(len(cal)))

        def assess(query, mapping):
            dosage, available = b.signed_panel(query, mapping, col)
            _, x = genotype_scale(raw_fit, [dosage])
            return b.decisions(model, x, dosage, cutoff), int(available.sum())

        # The evaluator has truth access. Marker recovery functions see only anchors.
        metadata, _ = b.validate_row_order(site, pairs[name], args.work, calls, keys, records, read_panel)
        truth = y[metadata.row.to_numpy()]
        eligible = metadata.row.isin(holdout.row).to_numpy() & ~np.isin(np.arange(len(native)), anchors[:,1])
        known, outside = eligible & (truth >= 0), eligible & (truth < 0)
        with np.load(args.work / "gold" / (case + ".npz")) as gold:
            if not np.array_equal(universe, gold["left_keys"]):
                raise ValueError("Oracle reference is inconsistent")
            oracle = b.oracle_map(gold)
        for draw in range(N_DRAWS):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, site_index, draw]))
            damaged, affected, masked, errors = perturb_pair(native, rng)
            paired = {}
            for geometry, (query, newly_missing) in damaged.items():
                left_idx, right_idx, rev, _ = recover(left[a[:,0]], query[a[:,1]], left[v[:,0]],
                                                       query[v[:,1]], method="packed")
                base = pd.DataFrame(dict(left_row=left_idx, query_row=right_idx, reverse=rev.astype(int)))
                extra, _, _ = rescue.repair(left, query, anchors, base, col)
                uniform, _, _ = rescue.repair(left, query, anchors, base, col, weighted=False)
                maps = {"packed": base, "repair": extra, "uniform_score": uniform, "oracle": oracle}
                for method in METHODS:
                    mapping = maps[method]
                    (pred, issued, qc), mapped = assess(query, mapping)
                    paired[(geometry,method)] = (pred, issued)
                    correct, wrong, flipped = rescue.score_map(mapping, oracle, col)
                    counts = rescue.actions(pred, issued, qc, truth, known, outside)
                    actions.append(dict(source=site, draw=draw, geometry=geometry, method=method, known=int(known.sum()),
                                        outside=int(outside.sum()), masked_cells=masked, newly_missing=newly_missing,
                                        dosage_errors=errors, mapped=mapped, correct_oriented=correct,
                                        wrong_mapping=wrong+flipped, known_inside_block=int((known & affected).sum()),
                                        known_qc_inside_block=int((known & affected & qc).sum()),
                                        known_qc_outside_block=int((known & ~affected & qc).sum()), **counts))
            for method in METHODS:
                p0,i0 = paired[("scattered",method)]
                p1,i1 = paired[("block",method)]
                c0, c1 = i0 & (p0 == truth), i1 & (p1 == truth)
                pairs_out.append(dict(source=site, draw=draw, method=method,
                                      block_only_correct=int((known & c1 & ~c0).sum()),
                                      scattered_only_correct=int((known & c0 & ~c1).sum()),
                                      block_only_outside_accept=int((outside & i1 & ~i0).sum()),
                                      scattered_only_outside_accept=int((outside & i0 & ~i1).sum()),
                                      differing_action=int((eligible & ((i0 != i1) | (i1 & i0 & (p0 != p1)))).sum())))
        print(f"{site}: completed {N_DRAWS} paired technical draws", flush=True)
    frame = pd.DataFrame(actions)
    args.out.mkdir(exist_ok=True, parents=True)
    frame.to_csv(args.out / "damage_geometry_actions.csv", index=False)
    pd.DataFrame(pairs_out).to_csv(args.out / "damage_geometry_paired.csv", index=False)
    summary_table(frame).to_csv(args.out / "damage_geometry_summary.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("work", "data", "cache"):
        cli.add_argument("--" + option, type=Path, required=True)
    cli.add_argument("--release", type=Path, default=rescue.ROOT.parent / "CEA_Submission_Package")
    cli.add_argument("--out", type=Path, default=HERE)
    with threadpool_limits(1):
        run(cli.parse_args())

