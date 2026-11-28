"""Retrospective anchor-based repair of a specified 192-SNP panel on anonymous files."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "bridge"))
import compare_maps as bridge


# Single development specification, used without change across the six historical cases.
P_MATCH = .98
P_DISAGREE = (1 - P_MATCH) / 2
MIN_FIT_CALLS = 16
MIN_VERIFY_CALLS = 8
SHORTLIST = 8
MIN_WINNER_RATIO = 100


def scores(left, right, background):
    """Evidence in shared called anchors for both orientations of each right marker."""
    called = (left[:, None] >= 0) & (right >= 0)
    overlap = called.sum(axis=0)
    log_background = np.log(background[np.maximum(left, 0)])
    null_loglik = called.T @ log_background
    oriented = []
    differences = []
    for query in (right, 2 - right):
        unequal = ((left[:, None] != query) & called).sum(axis=0)
        loglik = (overlap - unequal) * np.log(P_MATCH) + unequal * np.log(P_DISAGREE)
        oriented.append(loglik - null_loglik)
        differences.append(unequal)
    return np.stack(oriented), np.stack(differences), overlap


def rescue_one(left_fit, right_fit, left_verify, right_verify, candidates, weighted):
    # H0 is the marginal distribution of the trusted dosage in fitting anchors.
    counts = np.bincount(left_fit[left_fit >= 0], minlength=3) + 1
    background = counts / counts.sum() if weighted else np.full(3, 1 / 3)
    fit, differences, overlap = scores(left_fit, right_fit, background)
    good = (overlap[None, :] >= MIN_FIT_CALLS) & (differences <= 0.1 * overlap)
    fit[~good] = -np.inf
    # Both orientations compete. Ties at shortlist truncation go to referral.
    ranked = np.argsort(-fit.ravel(), kind="stable")
    ranked = ranked[np.isfinite(fit.ravel()[ranked])]
    if len(ranked) == 0:
        return None, "no fitting candidate"
    if len(ranked) > SHORTLIST and fit.ravel()[ranked[SHORTLIST]] == fit.ravel()[ranked[SHORTLIST - 1]]:
        return None, "tied shortlist boundary"
    subset = ranked[:SHORTLIST]
    rev, j = np.unravel_index(subset, fit.shape)
    check, vdiff, joint = scores(left_verify, right_verify[:, j], background)
    idx = np.arange(len(subset))
    val_score = check[rev, idx]
    total = fit.ravel()[subset] + val_score
    rank = np.argsort(-total, kind="stable")
    k = rank[0]
    if joint[k] < MIN_VERIFY_CALLS or vdiff[rev[k], k] > 1:
        return None, "verification failed"
    # A deliberately conservative null-evidence screen scales with the entire array.
    # The ranking scores are working model scores and have no guaranteed error rate.
    if total[k] < np.log(200 * right_fit.shape[1]):
        return None, "weak joint evidence"
    if len(rank) > 1 and total[k] - total[rank[1]] < np.log(MIN_WINNER_RATIO):
        return None, "ambiguous best candidate"
    return (int(candidates[j[k]]), int(rev[k])), "accepted"


def repair(left, query, anchors, packed, panel, weighted=True, permute_verify=False):
    if anchors.shape != (45, 2) or any(len(np.unique(v)) != 45 for v in anchors.T):
        raise ValueError("Expected 30 fitting and 15 separate verification pairs")
    fit, check = anchors[:30], anchors[30:]
    candidates = np.setdiff1d(np.arange(query.shape[1]), packed.query_row)
    qfit = query[np.ix_(fit[:, 1], candidates)]
    check_rows = np.roll(check[:, 1], 1) if permute_verify else check[:, 1]
    qcheck = query[np.ix_(check_rows, candidates)]
    missing = np.setdiff1d(panel, packed.left_row)
    proposed = []
    reasons = {}
    for col in missing:
        result, reason = rescue_one(left[fit[:, 0], col], qfit, left[check[:, 0], col], qcheck, candidates, weighted)
        reasons[reason] = reasons.get(reason, 0) + 1
        if result is not None:
            proposed.append((col, *result))
    extra = pd.DataFrame(proposed, columns=["left_row", "query_row", "reverse"]).astype(int)
    collisions = extra.query_row.duplicated(keep=False)
    reasons["right column collision"] = int(collisions.sum())
    extra = extra[~collisions]
    reasons["accepted"] = len(extra)
    if sum(reasons.values()) != len(missing):
        raise AssertionError("Every missing panel locus must receive exactly one disposition")
    full = pd.concat([packed, extra], ignore_index=True)
    return full, extra, reasons


def score_map(panel_map, gold, panel):
    physical = panel_map[panel_map.left_row.isin(panel)].merge(
        gold, on="left_row", how="left", suffixes=("_pred", "_gold"), validate="one_to_one")
    right = physical.query_row_pred == physical.query_row_gold
    direction = physical.reverse_pred == physical.reverse_gold
    return int((right & direction).sum()), int((~right).sum()), int((right & ~direction).sum())


def actions(pred, issued, qc, truth, known, outside):
    return dict(known_qc=int((qc & known).sum()), outside_qc=int((qc & outside).sum()),
                known_correct=int((issued & known & (pred == truth)).sum()),
                known_wrong=int((issued & known & (pred != truth)).sum()),
                known_referrals=int((~issued & known).sum()),
                outside_accepted=int((issued & outside).sum()), outside_referrals=int((~issued & outside).sum()))


def run(args):
    sys.path.insert(0, str(args.release / "sources/windows_study/Code"))
    import benchmark_panels as study
    from calibration import calibrate
    from compact_panels import estimators, genotype_scale
    from sources import digest, read_bim
    sys.path.insert(0, str(args.release / "code"))
    from panel_io import read_panel

    align = args.cache / "private_alignment"
    records = pd.read_csv(align / "records.csv").assign(comp=lambda df: df.component)
    calls = np.load(align / "raw_matrix.npy", mmap_mode="r")
    keys = np.load(align / "raw_keys.npy")
    reversed_keys = pd.read_csv(args.cache / "Audit/replicated_relative_reversals.csv").key
    if len(reversed_keys):
        keep = ~np.isin(keys, reversed_keys)
        keys, calls = keys[keep], calls[:, keep]
    target = pd.Categorical(records.target, categories=study.TARGETS).codes
    pairs = {p["pair"]: p for p in json.loads((args.work / "design.json").read_text())["pairs"]}
    locked = pd.read_csv(args.release / "results/benchmark_runs.csv")
    previous = pd.read_csv(ROOT / "bridge/paired_map_breed_decisions.csv").set_index(["source","seed","method"])
    abc_path = args.data / "ABC/ABC_dataset"
    if digest(abc_path.with_suffix(".bim")) != pairs["ABC_Mousavi"]["source_hashes"]["ABC/ABC_dataset.bim"]:
        raise ValueError("Trusted manifest checksum mismatch")
    abc, _ = read_bim(abc_path, "ABC")
    manifest = abc.set_index("coordinate", verify_integrity=True).key
    data, changes, funnel = [], [], []
    test_conditions = [("primary", seed) for seed in bridge.SEEDS]
    # Native-call and batch-damage transfer checks at seed zero with unchanged rules.
    test_conditions.extend([("observed", 0), ("batch", 0)])
    for site in bridge.SITES:
        pair = pairs["ABC_" + site]
        metadata, nchecked = bridge.validate_row_order(site, pair, args.work, calls, keys, records, read_panel)
        fit, _, _, cal, hold, _, _ = study.datasets(records, study.Design("file_" + site, "file", site))
        train, calibration = fit.row.to_numpy(), cal.row.to_numpy()
        ranks, _, _ = study.rank_fit(calls, keys, train, target)
        ranked = ranks["In"]
        for condition, seed in test_conditions:
            case = f"ABC_{site}_10000_{condition}_{seed}"
            folder = args.work / "blinded" / case
            pred_file = args.work / "predictions" / case / "packed/map.tsv"
            expected = locked[locked.case.eq(case) & locked.method.eq("packed") & locked.repetition.eq(0)].iloc[0]
            input_hash = hashlib.sha256("".join(digest(f) for f in sorted(folder.iterdir())).encode()).hexdigest()
            if input_hash != expected.input_sha256 or digest(pred_file) != expected.map_sha256:
                raise ValueError("Blinded challenge or locked baseline checksum mismatch")
            packed = pd.read_csv(pred_file, sep="\t")
            anchors = pd.read_csv(folder / "anchors.tsv", sep="\t").to_numpy(int)
            left, coordinate = read_panel(folder / "left")
            query, _ = read_panel(folder / "query")
            lk = manifest.loc[coordinate].to_numpy()
            panel = ranked[np.isin(keys[ranked], lk)][:bridge.BUDGET]
            col = pd.Series(np.arange(len(lk)), index=lk).loc[keys[panel]].to_numpy()
            if len(col) != 192:
                raise ValueError("The immutable panel requires 192 loci")

            # Commit repair from anchor evidence, unaffected by final breed or oracle scores.
            repaired, extra, reasons = repair(left, query, anchors, packed, col)
            unweighted, _, _ = repair(left, query, anchors, packed, col, weighted=False)
            mismatch, _, _ = repair(left, query, anchors, packed, col, permute_verify=True)
            raw_train, raw_cal = calls[np.ix_(train, panel)], calls[np.ix_(calibration, panel)]
            train_x, cal_x = genotype_scale(raw_train, [raw_cal])
            model = estimators("RF", study.SEED, len(train)).fit(train_x, target[train])
            unc = 1 - model.predict_proba(cal_x).max(axis=1)
            cutoff = calibrate(np.column_stack([np.zeros_like(unc), unc]), "confidence",
                               target[calibration], np.arange(len(calibration)))

            def predict(mapping):
                dosage, available = bridge.signed_panel(query, mapping, col)
                _, x = genotype_scale(raw_train, [dosage])
                return bridge.decisions(model, x, dosage, cutoff), int(available.sum())

            methods = {"packed": packed, "repair": repaired, "uniform_score": unweighted,
                       "mismatched_verification": mismatch}
            predictions = {label: predict(m) for label, m in methods.items()}
            with np.load(args.work / "gold" / (case + ".npz")) as gold:
                oracle = bridge.oracle_map(gold)
                if not np.array_equal(lk, gold["left_keys"]):
                    raise ValueError("Left manifest inconsistent with scorer")
            predictions["oracle"] = predict(oracle)
            methods["oracle"] = oracle
            truth = target[metadata.row.to_numpy()]
            eligible = metadata.row.isin(hold.row).to_numpy() & ~np.isin(np.arange(len(query)), anchors[:,1])
            known, outside = eligible & (truth >= 0), eligible & (truth < 0)
            common = dict(source=site, condition=condition, seed=seed, known=int(known.sum()), outside=int(outside.sum()))
            for label, mapping in methods.items():
                (p, issue, qc), n = predictions[label]
                correct, bad_match, bad_orientation = score_map(mapping, oracle, col)
                measures = actions(p, issue, qc, truth, known, outside)
                for old_key, new_key in (("correct_issued","known_correct"), ("wrong_breed_issued","known_wrong"),
                                         ("outside_accepted","outside_accepted"), ("known_pass_qc","known_qc"),
                                         ("outside_pass_qc","outside_qc")):
                    if condition == "primary" and label in ("packed","oracle") and int(previous.loc[(site,seed,label), old_key]) != measures[new_key]:
                        raise ValueError(f"Failed to reproduce original {case}/{label}/{old_key}")
                if condition == "primary" and label in ("packed","oracle") and n != int(previous.loc[(site,seed,label),"panel_loci_mapped"]):
                    raise ValueError("Failed to reproduce original panel coverage")
                data.append(dict(**common, method=label, panel_mapped=n, true_oriented=correct,
                                 wrong_locus=bad_match, wrong_direction=bad_orientation, **measures))
            (pr, ir, _), _ = predictions["repair"]
            for comparator in ("packed","oracle","uniform_score"):
                (p, i, _), _ = predictions[comparator]
                changes.append(dict(**common, comparator=comparator,
                    repair_only_correct=int((known & ir & (pr==truth) & ~(i & (p==truth))).sum()),
                    comparator_only_correct=int((known & i & (p==truth) & ~(ir & (pr==truth))).sum()),
                    repair_only_outside_accept=int((outside & ir & ~i).sum()),
                    comparator_only_outside_accept=int((outside & i & ~ir).sum()),
                    differing_action=int((eligible & ((i != ir) | (i & ir & (p != pr)))).sum())))
            for reason, count in reasons.items():
                funnel.append(dict(**common, outcome=reason, markers=count))
            print(f"{case} new loci {len(extra)}, observed control checked {nchecked} loci", flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(data).to_csv(args.out / "fixed_panel_actions.csv", index=False)
    pd.DataFrame(changes).to_csv(args.out / "paired_changes.csv", index=False)
    pd.DataFrame(funnel).to_csv(args.out / "marker_disposition.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("work", "data", "cache"):
        cli.add_argument("--" + option, type=Path, required=True)
    cli.add_argument("--release", type=Path, default=ROOT.parent / "CEA_Submission_Package")
    cli.add_argument("--out", type=Path, default=HERE)
    with threadpool_limits(1):
        run(cli.parse_args())

