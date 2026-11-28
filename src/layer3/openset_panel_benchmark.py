"""Compare low-density breed panels with separate model, cutoff and test roles."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from hashlib import sha256
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

DEFAULT_CODE = Path(__file__).resolve().parent.parent / "CEA_Submission_Package/sources/windows_study/Code"
ORIGINAL_CODE = Path(os.environ.get("HORSE_CEA_CODE", DEFAULT_CODE))
sys.path.insert(0, str(ORIGINAL_CODE / "core"))
from benchmark import Design, datasets, pilot_rows
from calibration import calibrate, measure, observed
from compact_panels import eligible, evaluate_model, genotype_scale, ld_filter, pairwise_stats, rank
from models import two_evidences
from sources import SOURCES, TARGETS

PANEL_SIZES = (48, 96, 192, 500, 1000, 2000)
RESOURCE_SIZES = (48, 96, 192, 500, 1000, 1500, 2000)
RANKING_DENSITIES = (500, 1000, 1500, 2000)
RANKS = ("Delta", "FST", "In")
MODELS = ("Frequency", "Ridge", "RF", "XGB")
EVIDENCE = ("distance", "confidence", "conjunction")
CLASS_LABELS = (*TARGETS, "outside")
SEED = 1907
GROUP_COLUMNS = {"primary": "component", "kinship_0177": "component_strict",
                 "duplicates_only": "individual_id"}


def role_audit(site, variant, partitions):
    """Fingerprint each role as a whole and check separation before model fitting."""
    audit = []
    seen_groups, seen_horses = set(), set()
    for role, data in partitions:
        groups = set(data.comp)
        horses = set(data.individual_id)
        if seen_groups & groups or seen_horses & horses or len(horses) != len(data):
            raise ValueError(f"Non-disjoint individuals or groups in {site}, {variant}, {role}")
        seen_groups.update(groups)
        seen_horses.update(horses)
        audit.append(dict(held_release=site, variant=variant, group_column=GROUP_COLUMNS[variant],
                          role=role, horses=len(horses), groups=len(groups),
                          Arabian=int(sum(data.target == "Arabian")),
                          Thoroughbred=int(sum(data.target == "Thoroughbred")),
                          Turkmen=int(sum(data.target == "Turkmen")),
                          outside=int(sum(data.target == "outside")),
                          records_sha256=sha256("\n".join(sorted(data.record)).encode()).hexdigest()))
    return audit


def predictor(g, fit, rows, labels, markers, alpha, head):
    """Keep imputation, scaling and genotype frequencies inside the fit."""
    a = g[np.ix_(rows, markers)]
    ll, distance, calls = two_evidences(a, alpha[:, markers].astype(np.float32))
    if head == "Frequency":
        probability = softmax(32 * ll, axis=1)
    else:
        train, query = genotype_scale(g[np.ix_(fit, markers)], [a])
        if head == "Ridge":
            ridge = LogisticRegression(C=2, class_weight="balanced", max_iter=500,
                                       random_state=SEED).fit(train, labels[fit])
            probability = ridge.predict_proba(query)
        else:
            probability, converged = evaluate_model(head, train, labels[fit], query, SEED)
            if not converged:
                raise RuntimeError(f"{head} failed to converge in a fixed classifier fit")
    predicted = probability.argmax(1)
    evidence = np.column_stack((distance[np.arange(len(a)), predicted], 1 - probability.max(1)))
    return predicted, evidence, calls / len(markers), probability


def rank_fit(g, keys, fit, labels):
    keep, frequency, alpha = eligible(g[fit], labels[fit])
    pruned = ld_filter(g[fit], keys, keep)
    return rank(frequency, pruned), pruned, alpha


def consensus_rank(rankings):
    """Rank by the longest prefix needed for a SNP to enter all three sets."""
    first = rankings["In"]
    stats = []
    for name in RANKS:
        order = rankings[name]
        sorted_order = np.argsort(order)
        stats.append(sorted_order[np.searchsorted(order[sorted_order], first)])
    return first[np.argsort(np.max(stats, axis=0), kind="stable")]


def measure_selection(prediction, scores, call, labels, p, halves, evidence):
    values = []
    for first, second in (halves, halves[::-1]):
        policy = calibrate(scores, evidence, labels, first)
        if policy is None or not (labels[second] >= 0).any() or not (labels[second] == -1).any():
            return np.nan, np.nan
        vals = observed(labels[second], prediction[second], policy.apply(second, call), p[second])
        values.append((vals["KCI"], vals["FAR"]))
    return tuple(np.mean(values, axis=0))


def curves(release, probability, score, y, method):
    rows = []
    known = y >= 0
    tests = [(label, y[known] == j, probability[known, j]) for j, label in enumerate(TARGETS)]
    tests.append(("Known vs outside", known, -score))
    for endpoint, truth, s in tests:
        if truth.all() or not truth.any():
            continue
        fpr, tpr, _ = roc_curve(truth, s, drop_intermediate=False)
        auc = roc_auc_score(truth, s)
        for f, t in zip(fpr, tpr):
            rows.append(dict(held_release=release, method=method, endpoint=endpoint, AUC=auc,
                             positive=int(truth.sum()), negative=int((~truth).sum()), FPR=f, TPR=t))
    return rows


def query_intervals(labels, prediction, issued, components, method, site):
    rows = []
    for name, population, events in (
        ("correct issued calls", labels>=0, issued&(prediction==labels)),
        ("outside false acceptance", labels==-1, issued),
    ):
        if not population.any():
            continue
        _,groups = np.unique(components[population], return_inverse=True)
        n = int(groups.max()) + 1
        denominator = np.bincount(groups)
        numerator = np.bincount(groups, weights=events[population], minlength=n)
        # Query-only intervals describe observed archive variability with the model held fixed.
        lo = hi = np.nan
        if n >= 5 and 0 < numerator.sum() < denominator.sum():
            boot = np.random.default_rng(SEED+51).multinomial(n, np.full(n,1/n), size=2000)
            lo,hi = np.quantile((boot@numerator)/(boot@denominator), [.025,.975])
        rows.append(dict(held_release=site, method=method, endpoint=name,
                         query_horses=int(denominator.sum()), query_components=n,
                         events=int(numerator.sum()), rate=numerator.sum()/denominator.sum(),
                         bootstrap_lower=lo, bootstrap_upper=hi,
                         interval_status="estimated" if np.isfinite(lo) else "sparse or boundary count"))
    return rows


def balance_references(g, keys, meta, fit, q, c, y, site):
    rows = np.r_[c, q]
    calib_mask = np.arange(len(c))
    test_mask = np.arange(len(c), len(rows))
    yy = y[rows]
    out, venn = [], []
    for size in (10, 20, 30, 50):
        for draw in range(5):
            possible, choose = pilot_rows(fit, site+" balanced reference", size, SEED+draw)
            if not possible:
                out.extend(dict(held_release=site, reference_size=size, draw=draw, SNPs=n,
                                status="insufficient independent fitting groups") for n in RESOURCE_SIZES)
                continue
            if meta.comp.iloc[choose].nunique() != 3 * size:
                raise ValueError("Balanced sample reuses a group under the active exclusion rule")
            ranks, _, alpha = rank_fit(g, keys, choose, y)
            informed = ranks["In"]
            for n in RESOURCE_SIZES:
                base = dict(held_release=site, reference_size=size, draw=draw, SNPs=n)
                if len(informed) < n:
                    out.append(dict(base, status="insufficient eligible loci"))
                    continue
                pred, s, call, _ = predictor(g, choose, rows, y, informed[:n], alpha, "Frequency")
                policy = calibrate(s, "distance", yy, calib_mask)
                test = observed(yy[test_mask], pred[test_mask], policy.apply(test_mask, call),
                                meta.population.iloc[q].to_numpy())
                out.append(dict(base, status="complete", **test))
            if size == 30:
                for n in RANKING_DENSITIES:
                    if len(informed) < n:
                        continue
                    masks, _ = pairwise_stats(ranks, n)
                    for j in range(len(RANKS)):
                        if sum(value for code, value in masks.items() if int(code) & (1<<j)) != n:
                            raise RuntimeError("Overlap counts do not sum to the selector budget")
                    venn.extend(dict(held_release=site, references_per_breed=size, draw=draw,
                                     nominal_SNPs=n, membership=int(code), SNPs=count)
                                for code, count in masks.items())
    return out, venn


def evaluate(root, site, variant="primary"):
    genotypes = root / "private_alignment"
    meta = pd.read_csv(genotypes / "records.csv")
    meta["comp"] = meta[GROUP_COLUMNS[variant]]
    # The marker map is common by position and allele pair. Call-rate and MAF filtering,
    # including the LD screen, are carried out using the fit only.
    raw = np.load(genotypes / "raw_matrix.npy", mmap_mode="r")
    keys = np.load(genotypes / "raw_keys.npy")
    reversals = pd.read_csv(root / "Audit" / "replicated_relative_reversals.csv")
    keep = ~np.isin(keys, reversals.key)
    g, keys = (raw, keys) if keep.all() else (raw[:, keep], keys[keep])
    fit, tune, groups, cal, query, target, _ = datasets(meta, Design(f"file_{site}", "file", site, variant=variant))
    audit = role_audit(site, variant, (("fit", fit), ("selection_A", meta.iloc[groups[0]]),
                                      ("selection_B", meta.iloc[groups[1]]), ("calibration", cal),
                                      ("query", query)))
    support = {t: int(fit.target.eq(t).sum()) for t in target}
    base = dict(held_release=site)
    conditions = [support[t] >= 8 and fit.loc[fit.target.eq(t), "comp"].nunique() >= 5 for t in target]
    if not all(conditions):
        return {"selected_rule": [dict(base, status="three-breed model unsupported", **support)],
                "role_audit": audit}
    if set(query.target).difference(CLASS_LABELS):
        raise ValueError("The query set includes an unresolved label")
    y = pd.Categorical(meta.target, categories=TARGETS).codes
    f = fit.row.to_numpy()
    t,c,q = (data.row.to_numpy() for data in (tune, cal, query))
    rows = np.r_[t, c, q]
    pop = meta.population.to_numpy()[rows]
    yrow = y[rows]
    groups = tuple(np.flatnonzero(np.isin(t, part)) for part in groups)
    calib = np.arange(len(t), len(t)+len(c))
    test = np.arange(len(t)+len(c), len(rows))
    test_components = meta.comp.to_numpy()[q]
    if not (yrow[calib] >= 0).any() or not (yrow[calib] == -1).any():
        return {"selected_rule": [dict(base, status="missing cutoff controls", **support)],
                "role_audit": audit}

    fixed, tuning, roc, intervals = [], [], [], []
    best, choice, held_snapshot = None, None, None
    with threadpool_limits(1):
        rankings, eligible_markers, alpha = rank_fit(g, keys, f, y)
        rankings["Consensus"] = consensus_rank(rankings)
        shuffled = np.random.default_rng(SEED).permutation(eligible_markers)
        rankings["Random"] = shuffled
        for name, ordered in rankings.items():
            for budget in PANEL_SIZES:
                if len(ordered) < budget:
                    continue
                for head in MODELS:
                    pred, scores, call, probability = predictor(g, f, rows, y, ordered[:budget], alpha, head)
                    for evidence in EVIDENCE:
                        ids = dict(base, selector=name, SNPs=budget, model=head, evidence=evidence)
                        dev_k, dev_f = measure_selection(pred, scores, call, yrow, pop, groups, evidence)
                        tuning.append(dict(ids, development_KCI=dev_k, development_FAR=dev_f))
                        cut = calibrate(scores, evidence, yrow, calib)
                        issued = cut.apply(test, call)
                        vals = measure(yrow[test], pred[test], issued, pop[test],
                                       cut.score[test], call[test]>=.85)
                        fixed.append(dict(ids, **vals))
                        if not (np.isfinite(dev_k) and np.isfinite(dev_f)):
                            continue
                        # Only development scores enter the selection objective.
                        criterion = (dev_f <= .05, -max(0, dev_f-.05), dev_k, -dev_f, -budget)
                        if best is None or criterion > best:
                            best = criterion
                            choice = dict(ids, status="complete", development_KCI=dev_k,
                                          development_FAR=dev_f, **vals)
                            held_snapshot = (probability[test].copy(), cut.score[test].copy(),
                                             pred[test].copy(), issued.copy())
                        if name == "In" and budget == 192 and head == "RF" and evidence == "confidence":
                            roc.extend(curves(site, probability[test], cut.score[test], yrow[test], "Fixed RF, 192 SNPs"))
                            intervals.extend(query_intervals(yrow[test], pred[test], issued,
                                                            test_components, "Fixed RF, 192 SNPs",site))
        resources, overlaps = balance_references(g, keys, meta, fit, q, c, y, site)
        if choice is None:
            choice = dict(base, status="insufficient selection support")
        else:
            probabilities, score, predicted, issued = held_snapshot
            roc.extend(curves(site, probabilities, score, yrow[test], "Development-selected rule"))
            intervals.extend(query_intervals(yrow[test], predicted, issued, test_components,
                                            "Development-selected rule",site))
    return {"selected_rule": [choice], "fixed_panels": fixed, "development": tuning,
            "roc": roc, "reference_size_grid": resources, "marker_intersections": overlaps,
            "query_component_intervals": intervals, "role_audit": audit}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--variant", choices=GROUP_COLUMNS, default="primary")
    cli = parser.parse_args()
    with ProcessPoolExecutor(max_workers=max(1, min(cli.workers, 5))) as pool:
        pending = {pool.submit(evaluate, cli.run, site, cli.variant): site for site in SOURCES}
        results={}
        for done in as_completed(pending):
            site=pending[done]
            results[site]=done.result()
            print("Breed panels", site, results[site]["selected_rule"][0]["status"], flush=True)
    cli.out.mkdir(parents=True, exist_ok=True)
    names = sorted({key for r in results.values() for key in r})
    for name in names:
        table = pd.DataFrame([row for site in SOURCES for row in results[site].get(name, [])])
        table.to_csv(cli.out / f"{name}.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()




