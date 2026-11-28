"""Paired retrospective test of how recovered marker maps affect breed decisions."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


BUDGET = 192
SITES = ("Mousavi", "Sadeghi")
SEEDS = (0, 1, 2)


def signed_panel(query, mapping, panel_columns):
    """Project changed order and allele dosage onto a preselected panel; unlinked is missing."""
    tab = mapping.set_index("left_row")
    if not tab.index.is_unique or not tab.query_row.is_unique or not tab.reverse.isin([0, 1]).all():
        raise ValueError("The map requires unique links and binary reversal indicators")
    available = np.isin(panel_columns, tab.index)
    aligned = np.full((len(query), len(panel_columns)), -1, dtype=np.int8)
    matched = tab.loc[panel_columns[available]]
    calls = query[:, matched.query_row.to_numpy(int)]
    aligned[:, available] = np.where((calls >= 0) & matched.reverse.to_numpy(bool), 2-calls, calls)
    return aligned, available


def oracle_map(gold):
    _, left, query = np.intersect1d(gold["left_keys"], gold["query_keys"], return_indices=True)
    return pd.DataFrame(dict(left_row=left, query_row=query, reverse=gold["reverse"][query]))


def row_order(pair):
    """Replay only the animal permutation from prepare_challenges.build_pair."""
    rng = np.random.default_rng(314159)
    rng.permutation(pair["bridges"])
    rng.permutation(pair["left_rows"] - pair["omitted"])
    return rng.permutation(pair["right_rows"])


def validate_row_order(site, pair, work, g, keys, records, read_panel):
    """Independent of model fitting. Verify anonymous row linkage against every shared undamaged call."""
    original_order = row_order(pair)
    source_meta = records[records.source.eq(site)].set_index("original_row", verify_integrity=True)
    metadata = source_meta.loc[original_order]
    rows = metadata.row.to_numpy()
    name = f"ABC_{site}_10000_observed_0"
    observed, _ = read_panel(work/"blinded"/name/"query")
    with np.load(work/"gold"/(name+".npz")) as truth:
        _, query_cols, source_cols = np.intersect1d(truth["query_keys"], keys, return_indices=True)
        if len(query_cols) < 1000:
            raise ValueError("Insufficient loci to verify anonymous row linkage")
        called = observed[:, query_cols]
        corrected = np.where((called >= 0) & truth["reverse"][query_cols], 2-called, called)
    if not np.array_equal(corrected, g[np.ix_(rows, source_cols)]):
        raise ValueError("Anonymous row permutation or original coordinate/dosage coding disagrees")
    return metadata, len(query_cols)


def decisions(model, standardized, raw, decision):
    probability = model.predict_proba(standardized)
    score = 1 - probability.max(axis=1)
    sufficient = (raw >= 0).mean(axis=1) >= .85
    issued = (score <= decision.reference_limit) & (score < decision.outside_limit) & sufficient
    return probability.argmax(axis=1), issued, sufficient


def run(args):
    # Use the same code and source-specific fit/calibration partitions as the horse study.
    sys.path.insert(0, str(args.release/"sources/windows_study/Code"))
    import benchmark_panels as study
    from calibration import calibrate
    from compact_panels import estimators, genotype_scale
    from sources import digest, read_bim
    sys.path.insert(0, str(args.release/"code"))
    from panel_io import read_panel

    align = args.cache/"private_alignment"
    records = pd.read_csv(align/"records.csv").assign(comp=lambda table: table.component)
    g = np.load(align/"raw_matrix.npy", mmap_mode="r")
    keys = np.load(align/"raw_keys.npy")
    reversed_keys = pd.read_csv(args.cache/"Audit/replicated_relative_reversals.csv").key
    if len(reversed_keys):
        keep = ~np.isin(keys, reversed_keys)
        keys, g = keys[keep], g[:, keep]
    y = pd.Categorical(records.target, categories=study.TARGETS).codes
    locked = pd.read_csv(args.release/"results/benchmark_runs.csv")
    pairs = {row["pair"]: row for row in json.loads((args.work/"design.json").read_text())["pairs"]}
    abc_path = args.data/"ABC/ABC_dataset"
    expected_bim = pairs["ABC_Mousavi"]["source_hashes"]["ABC/ABC_dataset.bim"]
    if digest(abc_path.with_suffix(".bim")) != expected_bim:
        raise ValueError("ABC reference manifest differs from locked release")
    abc, _ = read_bim(abc_path, "ABC")
    abc_keys = abc.set_index("coordinate", verify_integrity=True).key
    outcomes = {"fixed": [], "adapted": []}
    paired = {"fixed": [], "adapted": []}
    fallback_changes = []
    for site in SITES:
        pair = pairs[f"ABC_{site}"]
        metadata, row_checks = validate_row_order(site, pair, args.work, g, keys, records, read_panel)
        fit, _, _, cal, holdout, _, _ = study.datasets(records, study.Design("file_"+site, "file", site))
        train, calibration = fit.row.to_numpy(), cal.row.to_numpy()
        ranks, _, _ = study.rank_fit(g, keys, train, y)
        held_ok = metadata.row.isin(holdout.row).to_numpy()
        for seed in SEEDS:
            case = f"ABC_{site}_10000_primary_{seed}"
            folder = args.work/"blinded"/case
            expected = locked[locked.case.eq(case) & locked.method.eq("packed") & locked.repetition.eq(0)].iloc[0]
            input_digest = hashlib.sha256("".join(digest(f) for f in sorted(folder.iterdir())).encode()).hexdigest()
            if input_digest != expected.input_sha256:
                raise ValueError("Blinded panel bytes differ from the locked case")
            _, positions = read_panel(folder/"left")
            query, _ = read_panel(folder/"query")
            left_keys = abc_keys.loc[positions].to_numpy()
            left_index = pd.Series(np.arange(len(left_keys)), index=left_keys)
            ranked = ranks["In"]
            predicted_path = args.work/"predictions"/case/"packed/map.tsv"
            if digest(predicted_path) != expected.map_sha256:
                raise ValueError("Packed map differs from the locked prediction")
            packed_map = pd.read_csv(predicted_path, sep="\t")
            universes = {"fixed": left_keys, "adapted": left_keys[packed_map.left_row.to_numpy()]}
            policies = {}
            # Commit both panels, train both models and make all packed-map decisions
            # before loading the case's oracle keys or scoring a query outcome.
            for policy, allowed in universes.items():
                panel = ranked[np.isin(keys[ranked], allowed)][:BUDGET]
                if len(panel) != BUDGET:
                    raise ValueError(f"Insufficient ranked sites in {policy} universe")
                left_cols = left_index.loc[keys[panel]].to_numpy()
                raw_train = g[np.ix_(train, panel)]
                raw_cal = g[np.ix_(calibration, panel)]
                raw_packed, available = signed_panel(query, packed_map, left_cols)
                train_x, cal_x, packed_x = genotype_scale(raw_train, [raw_cal, raw_packed])
                model = estimators("RF", study.SEED, len(train)).fit(train_x, y[train])
                confidence = 1 - model.predict_proba(cal_x).max(axis=1)
                cutoff = calibrate(np.column_stack([np.zeros_like(confidence), confidence]), "confidence",
                                   y[calibration], np.arange(len(calibration)))
                output = decisions(model, packed_x, raw_packed, cutoff)
                policies[policy] = dict(left_cols=left_cols, raw_train=raw_train, model=model, cutoff=cutoff,
                                        packed=(raw_packed, available, output), candidate_ranked=np.isin(keys[ranked], allowed).sum())

            # Only the scorer uses gold to calculate the comparator and map agreement.
            with np.load(args.work/"gold"/(case+".npz")) as gold:
                if not np.array_equal(left_keys, gold["left_keys"]):
                    raise ValueError("Trusted reference keys disagree with custodian map")
                gold_map = oracle_map(gold)
                is_anchor_gold = gold["group"] == "anchor"
            is_anchor = np.isin(np.arange(len(query)), pd.read_csv(folder/"anchors.tsv", sep="\t").query_row)
            if not np.array_equal(is_anchor, is_anchor_gold):
                raise ValueError("Reference anchor checks failed")
            eligible = held_ok & ~is_anchor
            truth = y[metadata.row.to_numpy()]
            known, outside = eligible & (truth >= 0), eligible & (truth < 0)
            base = dict(source=site, seed=seed, fit_n=len(train), calibration_known=int((y[calibration]>=0).sum()),
                        calibration_outside=int((y[calibration]<0).sum()), source_rows=len(query),
                        anchors=int(is_anchor.sum()), eligible_anchors=int((held_ok & is_anchor).sum()),
                        ineligible_nonanchors=int((~held_ok & ~is_anchor).sum()), eligible=int(eligible.sum()),
                        known=int(known.sum()), outside=int(outside.sum()), fixed_markers=BUDGET,
                        anonymous_order_checked_loci=row_checks)
            for policy, params in policies.items():
                left_cols = params["left_cols"]
                raw_gold, available = signed_panel(query, gold_map, left_cols)
                _, gold_x = genotype_scale(params["raw_train"], [raw_gold])
                params["oracle"] = (raw_gold, available, decisions(params["model"], gold_x, raw_gold, params["cutoff"]))
                physical = packed_map[packed_map.left_row.isin(left_cols)].merge(
                    gold_map, on="left_row", how="left", suffixes=("_p", "_g"), validate="one_to_one")
                map_correct = (physical.query_row_p == physical.query_row_g) & (physical.reverse_p == physical.reverse_g)
                for name in ("packed", "oracle"):
                    decoded, available, (pred, issue, qc) = params[name]
                    outcomes[policy].append(dict(**base, method=name, panel_loci_mapped=int(available.sum()),
                        min_call_rate=float((decoded[eligible] >= 0).mean(axis=1).min()),
                        median_call_rate=float(np.median((decoded[eligible] >= 0).mean(axis=1))),
                        known_pass_qc=int((known & qc).sum()), outside_pass_qc=int((outside & qc).sum()),
                        forced_correct=int((known & (pred == truth)).sum()),
                        correct_issued=int((known & issue & (pred == truth)).sum()),
                        wrong_breed_issued=int((known & issue & (pred != truth)).sum()),
                        known_referred=int((known & ~issue).sum()), outside_accepted=int((outside & issue).sum()),
                        outside_rejected=int((outside & ~issue).sum()),
                        candidate_ranked=int(params["candidate_ranked"]),
                        oriented_loci_correct=int(map_correct.sum() if name=="packed" else available.sum()),
                        shares_with_fixed_panel=int(np.isin(left_cols, policies["fixed"]["left_cols"]).sum())))
                p, ip, _ = params["packed"][2]
                a, ia, _ = params["oracle"][2]
                paired[policy].append(dict(**base,
                    gold_only_correct_issued=int((known & ia & (a == truth) & ~(ip & (p == truth))).sum()),
                    packed_only_correct_issued=int((known & ip & (p == truth) & ~(ia & (a == truth))).sum()),
                    gold_only_outside_accepted=int((outside & ia & ~ip).sum()),
                    packed_only_outside_accepted=int((outside & ip & ~ia).sum()),
                    differing_label_or_referral=int((eligible & ((ip != ia) | (ip & ia & (p != a)))).sum())))
            for name in ("packed","oracle"):
                f, fi, _ = policies["fixed"][name][2]
                a, ai, _ = policies["adapted"][name][2]
                f_correct, a_correct = fi & (f == truth), ai & (a == truth)
                fallback_changes.append(dict(source=site, seed=seed, method=name,
                    known=base["known"], outside=base["outside"],
                    adapted_only_correct_issued=int((known & a_correct & ~f_correct).sum()),
                    fixed_only_correct_issued=int((known & f_correct & ~a_correct).sum()),
                    adapted_only_wrong_issued=int((known & ai & (a != truth) & ~(fi & (f != truth))).sum()),
                    fixed_only_wrong_issued=int((known & fi & (f != truth) & ~(ai & (a != truth))).sum()),
                    adapted_only_outside_accepted=int((outside & ai & ~fi).sum()),
                    fixed_only_outside_accepted=int((outside & fi & ~ai).sum())))
    args.out.mkdir(exist_ok=True, parents=True)
    for policy, prefix in (("fixed", ""), ("adapted", "adapted_")):
        table = pd.DataFrame(outcomes[policy])
        table.to_csv(args.out/(prefix+"paired_map_breed_decisions.csv"), index=False, float_format="%.7g")
        pd.DataFrame(paired[policy]).to_csv(args.out/(prefix+"paired_map_decision_changes.csv"), index=False)
        print(policy, table[["source","seed","method","panel_loci_mapped","eligible","known",
                             "known_pass_qc","forced_correct","correct_issued","wrong_breed_issued",
                             "outside","outside_accepted","oriented_loci_correct"]].to_string(index=False))
    pd.DataFrame(fallback_changes).to_csv(args.out/"reselection_paired_changes.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--release", type=Path, default=Path(__file__).resolve().parents[2]/"CEA_Submission_Package")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    with threadpool_limits(1):
        run(parser.parse_args())

