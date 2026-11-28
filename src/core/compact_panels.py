"""Fit fold-local statistical and tree-ranked SNP panels on fixed held-release roles."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.special import softmax, xlogy
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from benchmark import pilot_rows
from calibration import calibrate, observed
from models import Candidate, Fitted, frequency_stats
from sources import TARGETS

SEED = 1907
RANKS = ("Delta", "FST", "In")
TEMPLATE_BUDGETS = (200, 500, 1000, 1500, 2000)
COMPACT_BUDGETS = (48, 96, 192)
CLOSED_SET_HEADS = ("NB", "KNN", "SVM", "RF", "ANN")
REF_BUDGETS = (48, 96, 192, 200, 500, 1000, 1500, 2000)
GRIDS = (10, 20, 30)
REF_DRAWS = 5

def field(d, name):
    return d.loc[d.role.eq(name), "row"].to_numpy(int)

def genotype_scale(train, tests):
    called = train >= 0
    mean = np.maximum(train, 0).sum(0) / np.maximum(1, called.sum(0))
    x = np.where(called, train, mean).astype(np.float32)
    scale = np.maximum(x.std(0), .10)
    return [(a - mean).astype(np.float32) / scale for a in
            [x] + [np.where(a >= 0, a, mean) for a in tests]]

def eligible(g, y, minimum_maf=.05):
    n, alt, _ = frequency_stats(g, y, len(TARGETS))
    p = alt / np.maximum(1, 2 * n)
    pooled = alt.sum(0) / np.maximum(1, 2 * n.sum(0))
    support = np.bincount(y, minlength=len(TARGETS))[:, None]
    ok = ((n >= 3) & (n >= .90 * support)).all(0)
    ok &= (pooled >= minimum_maf) & (pooled <= 1 - minimum_maf)
    return np.flatnonzero(ok), p, (alt + .5) / (2 * n + 1)

def ld_filter(g, keys, keep):
    """Greedy physical-order screen using the preceding 50 eligible same-chromosome sites."""
    z, = genotype_scale(g[:, keep], [])
    z = np.ascontiguousarray(z.T)
    z /= np.maximum(np.linalg.norm(z, axis=1), 1e-12)[:, None]
    chrom = keys[keep] // (2 * 10**9)
    selected = []
    for i in range(len(keep)):
        neighborhood = np.asarray(selected[-50:], dtype=int)
        neighborhood = neighborhood[(neighborhood >= i - 50) & (chrom[neighborhood] == chrom[i])]
        r = z[neighborhood] @ z[i]
        if not (r * r > .20).any():
            selected.append(i)
    return keep[selected]

def rank(p, keep):
    f = p[:, keep]
    contrast, fst = [], []
    for i, j in combinations(range(len(f)), 2):
        a, b = f[[i, j]]
        avg = (a + b) / 2
        ht = 2 * avg * (1 - avg)
        within = a * (1 - a) + b * (1 - b)
        contrast.append(np.abs(a - b))
        fst.append(np.divide(ht - within, ht, out=np.zeros_like(ht), where=ht > 0))
    def entropy(q):
        return -(xlogy(q, q) + xlogy(1 - q, 1 - q)) / np.log(2)
    scores = (np.mean(contrast, axis=0), np.mean(fst, axis=0),
              entropy(f.mean(0)) - entropy(f).mean(0))
    return {k: keep[np.argsort(-v, kind="stable")] for k, v in zip(RANKS, scores)}

def estimators(head, seed, train_size):
    if head == "NB":
        return GaussianNB(var_smoothing=1e-8)
    if head == "KNN":
        return KNeighborsClassifier(n_neighbors=min(5, train_size), weights="uniform", n_jobs=1)
    if head == "SVM":
        return SVC(C=2, gamma="scale", decision_function_shape="ovr", break_ties=True)
    if head == "RF":
        return RandomForestClassifier(n_estimators=128, min_samples_leaf=2,
                                      max_features="sqrt", random_state=seed, n_jobs=1)
    if head == "ANN":
        return MLPClassifier(hidden_layer_sizes=(24,), alpha=.01, max_iter=180,
                             random_state=seed, solver="adam", tol=1e-4, n_iter_no_change=12)
    if head == "XGB":
        return XGBClassifier(n_estimators=100, max_depth=3, learning_rate=.08,
                             subsample=.8, colsample_bytree=.7, tree_method="hist",
                             random_state=seed, n_jobs=1, objective="multi:softprob",
                             eval_metric="mlogloss")
    raise ValueError(head)

def evaluate_model(head, X, y, Q, seed):
    model = estimators(head, seed, len(X))
    with warnings.catch_warnings(record=True) as logs:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    if head == "SVM":
        score = softmax(model.decision_function(Q), axis=1)
    else:
        score = model.predict_proba(Q)
    return score, not any(issubclass(w.category, ConvergenceWarning) for w in logs)

def trait_metrics(score, y, metadata, predicted=None):
    actual = y >= 0
    predicted = score.argmax(1) if predicted is None else predicted
    counts = [int((y == i).sum()) for i in range(len(TARGETS))]
    recall = [float((predicted[y == i] == i).mean()) for i, n in enumerate(counts) if n]
    aucs = [roc_auc_score(y[actual] == i, score[actual, i])
            for i, n in enumerate(counts) if n and n < actual.sum()]
    return dict(metadata, target_cases=int(actual.sum()),
                correct=int((y[actual] == predicted[actual]).sum()),
                forced_accuracy=float((y[actual] == predicted[actual]).mean()),
                balanced_accuracy=float(np.mean(recall)),
                macro_ovr_auc=float(np.mean(aucs)) if aucs else np.nan)

def roc_details(q, score, y, base):
    known = y >= 0
    cov = []
    for i, name in enumerate(TARGETS):
        label = y[known] == i
        if label.all() or not label.any():
            continue
        fpr, tpr, _ = roc_curve(label, score[known, i], drop_intermediate=False)
        au = roc_auc_score(label, score[known, i])
        cov.extend(dict(base, breed=name, target_cases=int(label.sum()),
                        other_cases=int((~label).sum()), AUC=float(au), FPR=float(x), TPR=float(t))
                   for x,t in zip(fpr,tpr))
    conf = pd.crosstab(q.target.iloc[np.flatnonzero(known)],
                       pd.Series(np.array(TARGETS)[score[known].argmax(1)],
                                 index=q.index[known]), dropna=False)
    cells = [dict(base, actual=a, candidate=b, count=int(conf.loc[a,b]))
             for a in conf.index for b in conf.columns]
    return cov, cells

def pairwise_stats(rankings, budget):
    sets = {k: set(v[:budget]) for k,v in rankings.items()}
    mask = {str(i):0 for i in range(1,8)}
    for snp in set.union(*sets.values()):
        code = sum((snp in sets[k]) << i for i,k in enumerate(RANKS))
        mask[str(code)] += 1
    shared = set.intersection(*sets.values())
    dfi = np.asarray([x for x in rankings["In"][:budget] if x in shared], dtype=int)
    return mask, dfi

def make_panels(g, keys, fit, query, y, q, groups, source):
    inc = y[fit]
    test = y[query]
    keep, p, _ = eligible(g[fit], inc)
    pruned = ld_filter(g[fit], keys, keep)
    rankings = rank(p, pruned)
    bench, overlap, roc, confusion = [], [], [], []
    for budget in TEMPLATE_BUDGETS:
        if len(pruned) < budget:
            overlap.append(dict(source=source, original_budget=budget, ld_eligible=len(pruned), status="unsupported"))
            continue
        masks, dfi = pairwise_stats(rankings, budget)
        overlap.extend(dict(source=source,original_budget=budget,ld_eligible=len(pruned),
                            status="complete",mask=k,count=v) for k,v in masks.items())
        selectors = {k: v[:budget] for k,v in rankings.items()}
        if len(dfi):
            selectors["DFI"] = dfi
        for selection, markers in selectors.items():
            X, Q = genotype_scale(g[np.ix_(fit, markers)], [g[np.ix_(query, markers)]])
            predictions = {}
            for head in CLOSED_SET_HEADS:
                score, converged = evaluate_model(head,X,inc,Q,SEED)
                predictions[head] = score
                info = dict(source=source,design="MultiStat",selection=selection,head=head,
                            nominal=budget,markers=len(markers),converged=converged)
                bench.append(trait_metrics(score,test,info))
            if selection == "DFI":
                votes = np.stack([predictions[h].argmax(1) for h in ("KNN","SVM","RF")])
                scores = np.stack([(votes == i).sum(0) for i in range(len(TARGETS))],axis=1)
                scores = scores + .20 * predictions["KNN"]
                info = dict(source=source,design="MultiStat",selection=selection,head="KSR",
                            nominal=budget,markers=len(markers),converged=True)
                bench.append(trait_metrics(scores,test,info))
    # Marker importance is learned inside the model-fitting partition.
    X, = genotype_scale(g[np.ix_(fit, pruned)], [])
    pca = PCA(n_components=3, svd_solver="randomized", random_state=SEED).fit(X)
    loading = (pca.explained_variance_ratio_ @ (pca.components_ ** 2))
    compact = {"FST": rankings["FST"], "PCA": pruned[np.argsort(-loading, kind="stable")],
               "In": rankings["In"]}
    for name in ("RF", "XGB"):
        selector = estimators(name, SEED, len(X)).fit(X, inc)
        order = np.argsort(-selector.feature_importances_, kind="stable")
        compact[name+"_gain"] = pruned[order]
        if name == "RF":
            shortlist = order[:384]
    split = GroupShuffleSplit(n_splits=24, test_size=.25, random_state=SEED)
    for learn, score_rows in split.split(X, inc, groups):
        if len(np.unique(inc[learn])) != len(TARGETS) or len(np.unique(inc[score_rows])) != len(TARGETS):
            continue
        tool = estimators("RF", SEED, len(learn))
        cols = pruned[shortlist]
        xx, ss = genotype_scale(g[np.ix_(fit[learn],cols)], [g[np.ix_(fit[score_rows],cols)]])
        tool.fit(xx, inc[learn])
        # RF gain shortlist and the subsequent permutation evaluation both remain
        # entirely inside the outer fit. Score each feature on held components.
        base = balanced_accuracy_score(inc[score_rows], tool.predict(ss))
        values = np.empty(len(cols))
        rng = np.random.default_rng(SEED)
        for j in range(len(cols)):
            perm = ss.copy()
            perm[:, j] = ss[rng.permutation(len(ss)), j]
            values[j] = base - balanced_accuracy_score(inc[score_rows], tool.predict(perm))
        compact["RF_MDA"] = cols[np.argsort(-values, kind="stable")]
        break
    for select, order in compact.items():
        for budget in COMPACT_BUDGETS:
            if len(order) < budget:
                continue
            markers = order[:budget]
            X, Q = genotype_scale(g[np.ix_(fit, markers)], [g[np.ix_(query, markers)]])
            for head in ("RF","XGB"):
                score, converged = evaluate_model(head,X,inc,Q,SEED)
                info = dict(source=source,design="CattleAssigner",selection=select,head=head,
                            nominal=budget,markers=budget,converged=converged)
                bench.append(trait_metrics(score,test,info))
                if select == "In" and budget == 192 and head == "RF":
                    roc, confusion = roc_details(q,score,test,info)
    ranked_rows = []
    for panel, positions in {**{k: v[:2000] for k,v in rankings.items()},
                             **{f"Compact_{k}": v[:192] for k,v in compact.items()}}.items():
        coord = keys[positions] // 2
        ranked_rows.extend(dict(source=source,ranking=panel,rank=i,chromosome=int(key//10**9),
                                position=int(key%10**9)) for i,key in enumerate(coord,1))
    return bench, overlap, roc, confusion, ranked_rows

def get_rates(y, fitted, g, controls, test, populations):
    rows = np.concatenate([controls,test])
    pred, scores, rate = fitted.predict(g,rows)
    c = np.arange(len(controls))
    q = np.arange(len(controls), len(rows))
    limit = calibrate(scores,"distance",y[rows],c,negatives=True)
    issued = limit.apply(q,rate)
    return pred[q], issued, observed(y[test],pred[q],issued,populations[test]), limit.cutoff

def resource_panel(g, keys, y, meta, fit, calib, query, source):
    records = []
    pop = meta.population.to_numpy()
    training = meta.iloc[fit].copy()
    training["comp"] = training.component
    for size in GRIDS:
        for draw in range(REF_DRAWS):
            feasible, sample = pilot_rows(training,source,size,SEED+draw)
            if not feasible:
                records.append(dict(source=source,references_per_breed=size,draw=draw,status="unsupported groups"))
                continue
            keep,p,alpha = eligible(g[sample],y[sample])
            ranked = rank(p,keep)["In"]
            for budget in REF_BUDGETS:
                if len(ranked) < budget:
                    records.append(dict(source=source,references_per_breed=size,draw=draw,markers=budget,
                                        status="unsupported loci"))
                    continue
                model = Fitted(Candidate("Frequency","In",budget),g,sample,y[sample],ranked[:budget],alpha,SEED)
                prediction,_,metric,_ = get_rates(y,model,g,calib,query,pop)
                known = y[query]>=0
                records.append(dict(source=source,references_per_breed=size,draw=draw,markers=budget,
                    status="complete",forced_accuracy=float((prediction[known]==y[query][known]).mean()), **metric))
    return records

def related_fit(g, keys, meta, y, fit, calib, query, kin, source):
    # Exposure is a direct relationship estimate on held animals. Preserve the
    # same acquisition panel and recorded target on both sides of every swap.
    locked_ids = set(meta.iloc[np.r_[fit,calib,query]].individual_id)
    targets = query[y[query] >= 0]
    pool = meta[(~meta.source.eq(source)) & meta.analysis_status.eq("included")]
    pool = pool[~pool.individual_id.isin(locked_ids) & pool.target.isin(TARGETS)]
    links = set(pool.row)
    members = set(targets)
    edges = pd.concat([kin.rename(columns={"row_a":"candidate","row_b":"test"}),
                       kin.rename(columns={"row_b":"candidate","row_a":"test"})],ignore_index=True)
    edges = edges[edges.candidate.isin(links) & edges.test.isin(members)]
    edges = edges[edges.candidate.map(meta.target)==edges.test.map(meta.target)]
    edges = edges.sort_values(["phi","candidate","test"],ascending=[False,True,True])
    kept = list(fit)
    info = meta.iloc[fit]
    seen = set()
    swaps = []
    for e in edges.itertuples():
        a = meta.iloc[e.candidate]
        if a.component in seen:
            continue
        choices = info[(info.panel==a.panel)&(info.target==a.target)]
        choices = choices[choices.row.isin(kept)]
        used_in_breed = sum(meta.iloc[p].target == a.target for p, _ in swaps)
        if choices.empty or used_in_breed >= max(1, min(10,int((info.target==a.target).sum()*.2))):
            continue
        far = (choices.call_rate-a.call_rate).abs()
        old = int(choices.loc[far.idxmin(),"row"])
        kept[kept.index(old)] = e.candidate
        swaps.append((e.candidate,old))
        seen.add(a.component)
    if not swaps:
        return [dict(source=source,status="no exact-panel swaps")]
    base = np.array(fit)
    alt = np.asarray(kept)
    assert np.array_equal(y[base],y[alt])
    assert np.array_equal(meta.panel.iloc[base].to_numpy(),meta.panel.iloc[alt].to_numpy())
    assert not set(meta.iloc[alt].individual_id) & set(meta.iloc[query].individual_id)
    assert not set(meta.iloc[alt].component) & set(meta.iloc[calib].component)
    k,p,_ = eligible(g[base],y[base])
    snps = rank(p,k)["In"][:192]
    if len(snps)!=192:
        return [dict(source=source,status="too few anchor loci")]
    results = []
    per_query = []
    pop = meta.population.to_numpy()
    exposed_tests = set(edges[edges.candidate.isin([q for q,_ in swaps])].test)
    for arm, train in (("relatedness_excluded",base),("relatedness_exposed",alt)):
        _,_,alpha = eligible(g[train],y[train])
        model = Fitted(Candidate("Ridge","In",192,2),g,train,y[train],snps,alpha,SEED)
        pred,issued,metric,th = get_rates(y,model,g,calib,query,pop)
        per_query.append((pred,issued))
        which = np.isin(query,list(exposed_tests))
        results.append(dict(source=source,status="complete",arm=arm,swaps=len(swaps),
                related_queries=int(which.sum()),related_correct=int((pred[which]==y[query][which]).sum()),
                related_correct_issued=int(((pred[which]==y[query][which])&issued[which]).sum()),
                training=len(train), cutoff=th,**metric))
    from results import paired_bounds
    a,b = per_query
    yt = y[query]
    bounds = paired_bounds(meta.component.iloc[query].to_numpy(),yt>=0,
                           ((b[0]==yt)&b[1]).astype(int)-((a[0]==yt)&a[1]).astype(int),
                           b[1].astype(int)-a[1].astype(int))
    for item,key in zip(bounds,["paired_KCI_low","paired_KCI_high","paired_FAR_low","paired_FAR_high"]):
        results[1][key] = item
    return results

def execute(run, directory):
    matrix = np.load(run/"private_alignment/model_matrix.npy",mmap_mode="r")
    keys = np.load(run/"private_alignment/model_keys.npy")
    meta = pd.read_csv(run/"private_alignment/records.csv")
    kin = pd.read_csv(run/"Audit/kinship_edges.csv",usecols=["row_a","row_b","phi"])
    allocations = pd.read_csv(directory/"allocations.csv")
    allocations = allocations.merge(meta[["record", "row"]], on="record", how="left", validate="one_to_one")
    if allocations.row.isna().any():
        raise ValueError(f"An allocation in {directory} is missing its genotype row")
    site = directory.name.removeprefix("file_")
    fit, calib, query = (field(allocations,r) for r in ("fit","calibrate","query"))
    y = np.full(len(meta),-1,int)
    for i,label in enumerate(TARGETS):
        y[meta.target.eq(label)] = i
    if set(y[fit]) != set(range(len(TARGETS))):
        return [[],[],[],[],[],[],[dict(source=site,status="three-breed fit unsupported")]]
    q = meta.iloc[query][["target"]].reset_index(drop=True)
    with threadpool_limits(1):
        partial = list(make_panels(matrix,keys,fit,query,y,q,meta.component.iloc[fit].to_numpy(),site))
        partial.append(resource_panel(matrix,keys,y,meta,fit,calib,query,site))
        partial.append(related_fit(matrix,keys,meta,y,fit,calib,query,kin,site))
    return partial

OUTPUTS = ("template_performance","three_rank_overlap","breed_roc","breed_confusion",
           "ranked_loci","balanced_reference_grid","matched_relatedness")

def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--run",required=True,type=Path)
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--workers",type=int,default=4)
    a = cli.parse_args()
    folds = sorted((a.run/"Folds").glob("file_*"))
    if len(folds)!=7 or not all((f/"DONE.json").is_file() for f in folds):
        raise ValueError("Expected all seven verified source fold checkpoints")
    a.output.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(execute,a.run,f) for f in folds]
        rows = [j.result() for j in jobs]
    for name, parts in zip(OUTPUTS,zip(*rows)):
        table = pd.DataFrame([row for part in parts for row in part])
        table.to_csv(a.output/(name+".csv"),index=False,float_format="%.10g")
        print(name,len(table),flush=True)
    (a.output/"template_settings.json").write_text(json.dumps(dict(seed=SEED,template=TEMPLATE_BUDGETS,
            compact=COMPACT_BUDGETS,refs=GRIDS,repeat_draws=REF_DRAWS),indent=2)+"\n")

if __name__ == "__main__":
    main()
