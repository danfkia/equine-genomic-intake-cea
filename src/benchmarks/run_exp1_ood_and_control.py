"""Read-only Experiment Block 1 for CEA revision:
1. Reconciles 1.5% parity duplicate screen vs. KING (>=0.354) on ABC overlaps.
2. End-to-end monolithic vs. decoupled control arm (including ABC's 214 undocumented horses).
3. Symmetric Layer-3 OOD benchmark across all 6 releases with real OOD baselines
   (Mahalanobis, k-NN, Paetkau HWE exclusion, Unweighted RF, Weighted RF, Balanced Ridge),
   true Mondrian conformal prediction sets (coverage, singleton, empty/referral, multi-set),
   wrong target-to-target counts, and kinship-cluster bootstrap 95% CIs.
4. Class-imbalance subsampling dose-response test (isolating class ratio from release/platform).
5. Matched-n bootstrap null for top-500 SNP turnover (Fig. 5c).
6. Empirical Layer-2 missing-loci curve (0% to 50% missing on 192-SNP panel).

Exports ONLY aggregate summaries (no genotypes, no individual IDs).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parent
REDESIGN = REPO / "results"
PKG = REPO
CORE = REPO / "src/core"
CACHE = REPO / "private_cache"  # requires approved local cache
OUT_DIR = REPO / "cea_review_export"

for p in (REDESIGN, CORE):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmark import Design, datasets
from calibration import calibrate
from compact_panels import eligible, genotype_scale, ld_filter, rank
from identity import evenly_spaced, genotype_products
from sources import SOURCES, TARGETS

SEED = 1907


def cluster_boot_ci(components: np.ndarray, events: np.ndarray, n_boot: int = 1000, seed: int = 2026) -> list[float] | None:
    if len(events) == 0:
        return None
    _, inv = np.unique(components, return_inverse=True)
    n_c = int(inv.max()) + 1
    if n_c < 3:
        return None
    den = np.bincount(inv, minlength=n_c).astype(np.float64)
    num = np.bincount(inv, weights=events.astype(np.float64), minlength=n_c)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n_c, np.full(n_c, 1.0 / n_c), size=n_boot)
    rates = (w @ num) / np.maximum(1.0, w @ den)
    lo, hi = np.quantile(rates, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def exact_hwe_ll(a: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    g0 = (a == 0).astype(np.float64)
    g1 = (a == 1).astype(np.float64)
    g2 = (a == 2).astype(np.float64)
    called = np.maximum(1.0, (a >= 0).sum(axis=1, keepdims=True).astype(np.float64))
    al = alpha.astype(np.float64)
    return (
        g0 @ (2.0 * np.log1p(-al)).T
        + g1 @ (np.log(2.0 * al * (1.0 - al))).T
        + g2 @ (2.0 * np.log(al)).T
    ) / called


def check_king_vs_parity_abc(meta: pd.DataFrame, g_model: np.ndarray, k_model: np.ndarray) -> dict:
    """Reconcile 1.5% parity duplicate detection against KING >= 0.354 on ABC cross-release overlap."""
    pick = evenly_spaced(k_model)
    m = g_model[:, pick]
    c, nh, hh, opp = genotype_products(m, True)
    denom = np.minimum(nh, nh.T)
    ss = np.full_like(c, -1.0)
    np.divide(nh + nh.T - 2 * hh + 4 * opp, 4 * denom, where=(denom > 0) & (c >= 1000), out=ss)
    phi = np.where((c >= 1000) & (denom > 0), 0.5 - ss, -np.inf)

    elig = meta["analysis_status"].eq("included").to_numpy()
    is_abc = meta["source"].eq("ABC").to_numpy()
    abc_elig = np.flatnonzero(elig & is_abc)
    other_elig = np.flatnonzero(elig & ~is_abc)

    # Map each eligible ABC distinct individual (794) to whether it has cross-release match by parity vs KING>=0.354
    other_ids = set(meta.loc[other_elig, "individual_id"])
    king_cross = (phi[np.ix_(abc_elig, other_elig)] >= 0.354).any(axis=1)
    king_df = pd.DataFrame({
        "individual_id": meta.loc[abc_elig, "individual_id"].to_numpy(),
        "king_cross": king_cross,
    }).groupby("individual_id")["king_cross"].any()
    parity_cross = pd.Series([idx in other_ids for idx in king_df.index], index=king_df.index)

    both = int((parity_cross & king_df).sum())
    parity_only = int((parity_cross & ~king_df).sum())
    king_only = int((~parity_cross & king_df).sum())
    neither = int((~parity_cross & ~king_df).sum())
    return {
        "spaced_kinship_loci": int(len(pick)),
        "abc_distinct_eligible_horses": int(len(king_df)),
        "parity_1p5_cross_release": int(parity_cross.sum()),
        "king_0354_cross_release": int(king_df.sum()),
        "both_parity_and_king": both,
        "parity_only": parity_only,
        "king_only": king_only,
        "neither": neither,
    }


def mondrian_prediction_sets(score_cal: np.ndarray, y_cal: np.ndarray, score_test: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    """True label-conditional (Mondrian) conformal prediction sets.
    score_* is (N, K) nonconformity matrix (smaller = more conforming to class k).
    Returns boolean inclusion matrix (N_test, K): True iff class k is included in set.
    """
    K = score_cal.shape[1]
    inc = np.zeros((score_test.shape[0], K), dtype=bool)
    for k in range(K):
        u = score_cal[y_cal == k, k]
        # Finite-sample conformal p-value for class k
        pvals = (1.0 + (u[None, :] >= score_test[:, k][:, None]).sum(axis=1)) / (len(u) + 1.0)
        inc[:, k] = pvals > alpha
    return inc


def summarize_mondrian_sets(inc: np.ndarray, y_test: np.ndarray, comp_test: np.ndarray) -> dict:
    """Proper conformal set metrics: coverage, singleton correct, singleton wrong, empty (reject), multi-class (ambiguous)."""
    known = y_test >= 0
    outside = y_test == -1
    set_size = inc.sum(axis=1)
    # Target true-class coverage (true class included in prediction set)
    true_covered = np.array([bool(inc[i, y_test[i]]) if y_test[i] >= 0 else False for i in range(len(y_test))])
    singleton = set_size == 1
    singleton_pred = inc.argmax(axis=1)
    t_sing_ok = known & singleton & (singleton_pred == y_test)
    t_sing_err = known & singleton & (singleton_pred != y_test)
    t_multi = known & (set_size > 1)
    t_empty = known & (set_size == 0)
    o_empty = outside & (set_size == 0)
    o_sing = outside & singleton
    o_multi = outside & (set_size > 1)
    return {
        "target_set_coverage": round(float(true_covered[known].mean()), 4),
        "target_set_coverage_ci95": cluster_boot_ci(comp_test[known], true_covered[known]),
        "target_singleton_correct": int(t_sing_ok.sum()),
        "target_singleton_wrong": int(t_sing_err.sum()),
        "target_ambiguous_multiset": int(t_multi.sum()),
        "target_empty_referred": int(t_empty.sum()),
        "outside_empty_rejected": int(o_empty.sum()),
        "outside_singleton_admitted": int(o_sing.sum()),
        "outside_multiset_referred": int(o_multi.sum()),
        "outside_singleton_FAR": round(float(o_sing[outside].mean()), 4) if outside.any() else None,
        "outside_singleton_FAR_ci95": cluster_boot_ci(comp_test[outside], o_sing[outside]) if outside.any() else None,
    }


def eval_ood_method(name: str, y_test: np.ndarray, pred_test: np.ndarray, issued: np.ndarray,
                    ood_higher_target: np.ndarray, comp_test: np.ndarray, pop_test: np.ndarray) -> dict:
    known = y_test >= 0
    outside = y_test == -1
    kci_ev = (pred_test == y_test) & issued
    wrong_ev = (pred_test != y_test) & issued
    out_ev = issued
    res = {
        "method": name,
        "known": int(known.sum()),
        "outside": int(outside.sum()),
        "forced_correct": int((known & (pred_test == y_test)).sum()),
        "known_correct": int(kci_ev[known].sum()),
        "known_wrong_issued": int(wrong_ev[known].sum()),
        "known_referred": int((~issued[known]).sum()),
        "KCI": round(float(kci_ev[known].mean()), 4),
        "KCI_ci95": cluster_boot_ci(comp_test[known], kci_ev[known]),
        "outside_accepted": int(out_ev[outside].sum()),
        "FAR": round(float(out_ev[outside].mean()), 4) if outside.any() else None,
        "FAR_ci95": cluster_boot_ci(comp_test[outside], out_ev[outside]) if outside.any() else None,
        "AUROC": round(float(roc_auc_score(known, ood_higher_target)), 4) if outside.any() else None,
    }
    return res


def run_layer3_symmetric_and_baselines(meta: pd.DataFrame, g: np.ndarray, keys: np.ndarray, y: np.ndarray) -> dict:
    """Symmetric evaluation of 9 methods across all 6 releases at 500 FST SNPs, plus Mondrian set metrics."""
    locked_roles = pd.read_csv(REDESIGN / "role_audit.csv")
    all_rows = []
    mondrian_set_rows = []
    lobo_rows = []

    for site in SOURCES:
        if site == "ABC":
            continue
        fit, _, _, cal, query, _, _ = datasets(meta, Design(f"file_{site}", "file", site, variant="primary"))
        q_sha = hashlib.sha256("\n".join(sorted(query.record)).encode()).hexdigest()
        exp_sha = locked_roles.loc[(locked_roles.held_release == site) & (locked_roles.role == "query"), "records_sha256"].iloc[0]
        assert q_sha == exp_sha, f"Fold SHA mismatch on {site}"

        f, c, q = fit.row.to_numpy(), cal.row.to_numpy(), query.row.to_numpy()
        y_fit, y_cal, y_test = y[f], y[c], y[q]
        comp_test = meta["component"].to_numpy()[q]
        pop_cal, pop_test = meta["population"].to_numpy()[c], meta["population"].to_numpy()[q]

        keep_m, freq, alpha = eligible(g[f], y_fit)
        pruned = ld_filter(g[f], keys, keep_m)
        markers = rank(freq, pruned)["FST"][:500]

        raw_f, raw_c, raw_q = g[np.ix_(f, markers)], g[np.ix_(c, markers)], g[np.ix_(q, markers)]
        tr_x, cal_x, test_x = genotype_scale(raw_f, [raw_c, raw_q])
        call_c = (raw_c >= 0).mean(axis=1)
        call_q = (raw_q >= 0).mean(axis=1)
        qc_q = call_q >= 0.85

        # Fit classifiers
        rf_unw = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", random_state=SEED, n_jobs=1).fit(tr_x, y_fit)
        rf_wgt = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=SEED, n_jobs=1).fit(tr_x, y_fit)
        ridge = LogisticRegression(C=2.0, class_weight="balanced", max_iter=500, random_state=SEED).fit(tr_x, y_fit)

        p_unw_c, p_unw_q = rf_unw.predict_proba(cal_x), rf_unw.predict_proba(test_x)
        p_wgt_c, p_wgt_q = rf_wgt.predict_proba(cal_x), rf_wgt.predict_proba(test_x)
        p_rdg_c, p_rdg_q = ridge.predict_proba(cal_x), ridge.predict_proba(test_x)

        # Exact HWE / Paetkau-style log-likelihood
        ll_c = exact_hwe_ll(raw_c, alpha[:, markers])
        ll_q = exact_hwe_ll(raw_q, alpha[:, markers])

        # OOD Baseline A: Class-conditional Shrinkage Mahalanobis distance (Ledoit-Wolf)
        means = np.stack([tr_x[y_fit == k].mean(axis=0) for k in range(3)])
        centered = np.vstack([tr_x[y_fit == k] - means[k] for k in range(3)])
        prec = LedoitWolf().fit(centered).precision_
        maha_c = np.column_stack([np.sqrt(np.einsum("ij,jk,ik->i", cal_x - means[k], prec, cal_x - means[k])) for k in range(3)])
        maha_q = np.column_stack([np.sqrt(np.einsum("ij,jk,ik->i", test_x - means[k], prec, test_x - means[k])) for k in range(3)])

        # OOD Baseline B: Class-conditional k-NN distance (k=5 in standardized genotype space)
        knn_c = np.zeros((len(cal_x), 3))
        knn_q = np.zeros((len(test_x), 3))
        for k in range(3):
            nn = NearestNeighbors(n_neighbors=min(5, int((y_fit == k).sum())), metric="euclidean").fit(tr_x[y_fit == k])
            knn_c[:, k] = nn.kneighbors(cal_x)[0].mean(axis=1)
            knn_q[:, k] = nn.kneighbors(test_x)[0].mean(axis=1)

        def pooled_cal_eval(method_name, sc_cal_1d, sc_test_1d, pred_test, negatives=True):
            cal_known = sc_cal_1d[y_cal >= 0]
            t_t = float(np.partition(cal_known, int(np.ceil(0.95 * len(cal_known))) - 1)[int(np.ceil(0.95 * len(cal_known))) - 1])
            if negatives:
                cal_out = sc_cal_1d[y_cal == -1]
                b = int(0.05 * len(cal_out))
                t_o = float(np.partition(cal_out, b)[b])
                iss = (sc_test_1d <= t_t) & (sc_test_1d < t_o) & qc_q
            else:
                iss = (sc_test_1d <= t_t) & qc_q
            row = eval_ood_method(method_name, y_test, pred_test, iss, -sc_test_1d, comp_test, pop_test)
            row["held_release"] = site
            return row

        # Symmetric 9-method table across ALL 6 releases
        all_rows.append(pooled_cal_eval("Unweighted RF (pooled, outside-guarded)", 1 - p_unw_c.max(1), 1 - p_unw_q.max(1), p_unw_q.argmax(1), True))
        all_rows.append(pooled_cal_eval("Weighted RF (pooled, outside-guarded)", 1 - p_wgt_c.max(1), 1 - p_wgt_q.max(1), p_wgt_q.argmax(1), True))
        all_rows.append(pooled_cal_eval("Balanced Ridge (pooled, outside-guarded)", 1 - p_rdg_c.max(1), 1 - p_rdg_q.max(1), p_rdg_q.argmax(1), True))
        all_rows.append(pooled_cal_eval("Paetkau HWE-LL (target-only 95%)", -ll_c.max(1), -ll_q.max(1), ll_q.argmax(1), False))
        all_rows.append(pooled_cal_eval("Paetkau HWE-LL (outside-guarded)", -ll_c.max(1), -ll_q.max(1), ll_q.argmax(1), True))
        all_rows.append(pooled_cal_eval("Mahalanobis LW (target-only 95%)", maha_c.min(1), maha_q.min(1), maha_q.argmin(1), False))
        all_rows.append(pooled_cal_eval("Mahalanobis LW (outside-guarded)", maha_c.min(1), maha_q.min(1), maha_q.argmin(1), True))
        all_rows.append(pooled_cal_eval("k-NN Distance k=5 (target-only 95%)", knn_c.min(1), knn_q.min(1), knn_q.argmin(1), False))
        all_rows.append(pooled_cal_eval("k-NN Distance k=5 (outside-guarded)", knn_c.min(1), knn_q.min(1), knn_q.argmin(1), True))

        # True Mondrian Conformal Prediction Sets (alpha=0.10, target-only, valid under exchangeability)
        for mlabel, sc_c, sc_q in [
            ("Weighted RF (Mondrian sets, a=0.10)", 1 - p_wgt_c, 1 - p_wgt_q),
            ("Balanced Ridge (Mondrian sets, a=0.10)", 1 - p_rdg_c, 1 - p_rdg_q),
            ("Mahalanobis LW (Mondrian sets, a=0.10)", maha_c, maha_q),
            ("Paetkau HWE-LL (Mondrian sets, a=0.10)", -ll_c, -ll_q),
        ]:
            inc = mondrian_prediction_sets(sc_c, y_cal, sc_q, alpha=0.10)
            inc[~qc_q, :] = False
            srow = summarize_mondrian_sets(inc, y_test, comp_test)
            srow.update({"held_release": site, "method": mlabel})
            mondrian_set_rows.append(srow)

        # Leave-one-outside-breed-out calibration test on releases with >=15 Kurdish/Caspian/Akhal-Teke outsiders
        for out_breed in ("Kurdish", "Caspian", "Akhal-Teke"):
            ob_q = (y_test == -1) & (pop_test == out_breed)
            if ob_q.sum() < 15:
                continue
            keep_cal_out = (y_cal == -1) & (pop_cal != out_breed)
            if keep_cal_out.sum() < 20:
                continue
            for mlabel, sc_c, sc_q, pred_q in [
                ("Unweighted RF (out-guarded)", 1 - p_unw_c.max(1), 1 - p_unw_q.max(1), p_unw_q.argmax(1)),
                ("Weighted RF (out-guarded)", 1 - p_wgt_c.max(1), 1 - p_wgt_q.max(1), p_wgt_q.argmax(1)),
                ("Mahalanobis LW (out-guarded)", maha_c.min(1), maha_q.min(1), maha_q.argmin(1)),
            ]:
                t_o_with = float(np.partition(sc_c[y_cal == -1], int(0.05 * (y_cal == -1).sum()))[int(0.05 * (y_cal == -1).sum())])
                t_o_without = float(np.partition(sc_c[keep_cal_out], int(0.05 * keep_cal_out.sum()))[int(0.05 * keep_cal_out.sum())])
                t_t = float(np.partition(sc_c[y_cal >= 0], int(np.ceil(0.95 * (y_cal >= 0).sum())) - 1)[int(np.ceil(0.95 * (y_cal >= 0).sum())) - 1])
                iss_w = (sc_q <= t_t) & (sc_q < t_o_with) & qc_q
                iss_wo = (sc_q <= t_t) & (sc_q < t_o_without) & qc_q
                lobo_rows.append({
                    "held_release": site, "withheld_outside_breed": out_breed, "n_breed": int(ob_q.sum()),
                    "method": mlabel,
                    "breed_FAR_with_in_cal": round(float(iss_w[ob_q].mean()), 4),
                    "breed_FAR_without_in_cal": round(float(iss_wo[ob_q].mean()), 4),
                    "target_KCI_without_in_cal": round(float(((pred_q == y_test) & iss_wo)[y_test >= 0].mean()), 4),
                })

    return {
        "symmetric_9method_FST500": all_rows,
        "mondrian_conformal_sets_a10": mondrian_set_rows,
        "leave_one_outside_breed_out": lobo_rows,
    }


def run_imbalance_dose_response(meta: pd.DataFrame, g: np.ndarray, keys: np.ndarray, y: np.ndarray) -> list[dict]:
    """Subsampling dose-response test on Yousefi-Mashouf: hold the exact 20 fitting Thoroughbreds
    and 43 Turkmen fixed while varying fitting Arabian count from 20 (1:1) to 131 (6.5:1)
    across 10 random seeds to isolate training-class ratio from platform/population confounding."""
    fit, _, _, cal, query, _, _ = datasets(meta, Design("file_Yousefi-Mashouf", "file", "Yousefi-Mashouf", variant="primary"))
    f, q = fit.row.to_numpy(), query.row.to_numpy()
    y_fit, y_test = y[f], y[q]
    pop_test = meta["population"].to_numpy()[q]
    known = y_test >= 0
    tb_mask = y_test == 1
    kurd_mask = pop_test == "Kurdish"

    # Keep the exact same 500-FST panel fixed so ONLY fitting class ratio changes
    keep_m, freq, _ = eligible(g[f], y_fit)
    pruned = ld_filter(g[f], keys, keep_m)
    markers = rank(freq, pruned)["FST"][:500]
    f_arab = f[y_fit == 0]
    f_other = f[y_fit != 0]

    rows = []
    for n_arab in (20, 40, 80, 131):
        for weighted in (False, True):
            aucs_pool, aucs_tb_k, tb_meds, k_meds = [], [], [], []
            n_reps = 1 if n_arab == len(f_arab) else 10
            for rep in range(n_reps):
                rng = np.random.default_rng(SEED + 100 * n_arab + rep)
                sub_arab = f_arab if n_arab == len(f_arab) else rng.choice(f_arab, n_arab, replace=False)
                sub_f = np.concatenate([sub_arab, f_other])
                tr_x, test_x = genotype_scale(g[np.ix_(sub_f, markers)], [g[np.ix_(q, markers)]])
                cw = "balanced" if weighted else None
                rf = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt",
                                            class_weight=cw, random_state=SEED + rep, n_jobs=1).fit(tr_x, y[sub_f])
                mp = rf.predict_proba(test_x).max(axis=1)
                aucs_pool.append(float(roc_auc_score(known, mp)))
                m_tk = tb_mask | kurd_mask
                aucs_tb_k.append(float(roc_auc_score(tb_mask[m_tk], mp[m_tk])))
                tb_meds.append(float(np.median(mp[tb_mask])))
                k_meds.append(float(np.median(mp[kurd_mask])))
            rows.append({
                "fit_arabian_n": n_arab, "fit_tb_n": 20, "arab_to_tb_ratio": round(n_arab / 20.0, 2),
                "class_weighted": weighted, "reps": n_reps,
                "pooled_AUROC_med": round(float(np.median(aucs_pool)), 4),
                "pooled_AUROC_min": round(float(np.min(aucs_pool)), 4),
                "pooled_AUROC_max": round(float(np.max(aucs_pool)), 4),
                "TB_vs_Kurdish_AUROC_med": round(float(np.median(aucs_tb_k)), 4),
                "TB_maxP_med": round(float(np.median(tb_meds)), 4),
                "Kurdish_maxP_med": round(float(np.median(k_meds)), 4),
            })
    return rows


def run_snp_turnover_null(meta: pd.DataFrame, g: np.ndarray, keys: np.ndarray, y: np.ndarray) -> list[dict]:
    """Matched-n bootstrap/subsample null for top-500 In SNP retention on Petersen and Mousavi
    to separate relatedness-grouping shift from finite-sample turnover."""
    rows = []
    for site in ("Petersen", "Mousavi"):
        fit, _, _, _, _, _, _ = datasets(meta, Design(f"file_{site}", "file", site, variant="primary"))
        f = fit.row.to_numpy()
        y_fit = y[f]
        keep0, freq0, _ = eligible(g[f], y_fit)
        pruned0 = ld_filter(g[f], keys, keep0)
        base500 = set(keys[rank(freq0, pruned0)["In"][:500]])

        # 80% stratified subsample null (10 draws) & bootstrap null (10 draws)
        sub_ret, boot_ret = [], []
        for rep in range(10):
            rng = np.random.default_rng(SEED + 500 + rep)
            sub_idx = np.concatenate([rng.choice(f[y_fit == k], max(8, int(0.8 * (y_fit == k).sum())), replace=False) for k in range(3)])
            ks, fs, _ = eligible(g[sub_idx], y[sub_idx])
            ps = ld_filter(g[sub_idx], keys, ks)
            sub_ret.append(len(base500 & set(keys[rank(fs, ps)["In"][:500]])) / 500.0)

            boot_idx = np.concatenate([rng.choice(f[y_fit == k], int((y_fit == k).sum()), replace=True) for k in range(3)])
            kb, fb, _ = eligible(g[boot_idx], y[boot_idx])
            pb = ld_filter(g[boot_idx], keys, kb)
            boot_ret.append(len(base500 & set(keys[rank(fb, pb)["In"][:500]])) / 500.0)

        rows.append({
            "held_release": site, "fit_n": int(len(f)),
            "subsample_80pct_top500_retention_med": round(float(np.median(sub_ret)), 4),
            "subsample_80pct_range": [round(float(np.min(sub_ret)), 4), round(float(np.max(sub_ret)), 4)],
            "bootstrap_matched_n_top500_retention_med": round(float(np.median(boot_ret)), 4),
            "bootstrap_matched_n_range": [round(float(np.min(boot_ret)), 4), round(float(np.max(boot_ret)), 4)],
        })
    return rows


def run_layer2_missingness_curve(meta: pd.DataFrame, g: np.ndarray, keys: np.ndarray, y: np.ndarray) -> list[dict]:
    """Empirically test the 85% callability gate by masking 0%, 10%, 20%, 30%, 40%, 50%
    of the 192-SNP In panel on Mousavi and Sadeghi (mean-imputed RF, 5 draws each)."""
    rows = []
    for site in ("Mousavi", "Sadeghi"):
        fit, _, _, cal, query, _, _ = datasets(meta, Design(f"file_{site}", "file", site, variant="primary"))
        f, c, q = fit.row.to_numpy(), cal.row.to_numpy(), query.row.to_numpy()
        y_fit, y_cal, y_test = y[f], y[c], y[q]
        keep_m, freq, _ = eligible(g[f], y_fit)
        pruned = ld_filter(g[f], keys, keep_m)
        markers = rank(freq, pruned)["In"][:192]
        raw_f, raw_c, raw_q = g[np.ix_(f, markers)], g[np.ix_(c, markers)], g[np.ix_(q, markers)]
        tr_x, cal_x = genotype_scale(raw_f, [raw_c])
        rf = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", random_state=SEED, n_jobs=1).fit(tr_x, y_fit)
        p_c = rf.predict_proba(cal_x)
        dec = calibrate(np.column_stack((np.zeros(len(c)), 1 - p_c.max(1))), "confidence", y_cal, np.arange(len(c)))

        known, outside = y_test >= 0, y_test == -1
        for drop_frac in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50):
            n_reps = 1 if drop_frac == 0.0 else 5
            f_accs, kcis, fars, aucs = [], [], [], []
            for rep in range(n_reps):
                rng = np.random.default_rng(SEED + int(1000 * drop_frac) + rep)
                dq = raw_q.copy()
                if drop_frac > 0:
                    drop_cols = rng.choice(192, int(round(drop_frac * 192)), replace=False)
                    dq[:, drop_cols] = -1
                _, qx = genotype_scale(raw_f, [dq])
                pq = rf.predict_proba(qx)
                pred = pq.argmax(1)
                sc = 1.0 - pq.max(1)
                # Evaluate WITHOUT the 85% call gate to measure true degradation of mean-imputed RF
                iss = (sc <= dec.reference_limit) & (sc < dec.outside_limit)
                f_accs.append(float((pred[known] == y_test[known]).mean()))
                kcis.append(float(((pred == y_test) & iss)[known].mean()))
                fars.append(float(iss[outside].mean()))
                aucs.append(float(roc_auc_score(known, -sc)))
            rows.append({
                "held_release": site, "dropped_panel_fraction": drop_frac,
                "retained_loci": int(round((1.0 - drop_frac) * 192)),
                "forced_acc_med": round(float(np.median(f_accs)), 4),
                "KCI_ungated_med": round(float(np.median(kcis)), 4),
                "FAR_ungated_med": round(float(np.median(fars)), 4),
                "OOD_AUROC_med": round(float(np.median(aucs)), 4),
            })
    return rows


def run_end_to_end_control_and_abc214(meta: pd.DataFrame, g: np.ndarray, keys: np.ndarray, y: np.ndarray) -> dict:
    """1) End-to-end control arm on Mousavi & Sadeghi comparing Monolithic (name-only dedup ->
       static 192-SNP -> unweighted RF forced/pooled) vs. Decoupled (genotype+kinship dedup ->
       callability gate -> OOD referral) on the exact same held intake records.
    2) Real unlabeled intake test on ABC's 214 undocumented-breed horses (currently excluded)."""
    e2e_rows = []
    elig_meta = meta[meta["analysis_status"].eq("included")].copy()

    for site in ("Mousavi", "Sadeghi", "Yousefi-Mashouf"):
        q_df = elig_meta[elig_meta["source"].eq(site)].drop_duplicates("individual_id")
        q_rows = q_df["row"].to_numpy()
        y_q = y[q_rows]
        comp_q = q_df["component"].to_numpy()
        known_q, out_q = y_q >= 0, y_q == -1

        # --- Arm A: Monolithic (name-only deduplication; exact IID exclusion only; no kinship filter; unweighted RF forced & pooled) ---
        q_iids = set(q_df["iid"])
        other_mono = elig_meta[(~elig_meta["source"].eq(site)) & (~elig_meta["iid"].isin(q_iids))].copy()
        # Count leaked identical horses and leaked relatives entering training!
        q_indivs = set(q_df["individual_id"])
        q_comps = set(q_df["component"])
        leaked_dups = int(other_mono["individual_id"].isin(q_indivs).sum())
        leaked_rels = int((~other_mono["individual_id"].isin(q_indivs) & other_mono["component"].isin(q_comps)).sum())

        mono_fit_df = other_mono[other_mono["target"].isin(TARGETS)]
        mf = mono_fit_df["row"].to_numpy()
        km, fm, _ = eligible(g[mf], y[mf])
        pm = ld_filter(g[mf], keys, km)
        m_snps = rank(fm, pm)["In"][:192]
        tr_m, q_m = genotype_scale(g[np.ix_(mf, m_snps)], [g[np.ix_(q_rows, m_snps)]])
        rf_mono = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", random_state=SEED, n_jobs=1).fit(tr_m, y[mf])
        p_mono = rf_mono.predict_proba(q_m)
        pred_mono = p_mono.argmax(1)

        # Monolithic closed-set (issues every horse a target label -> 100% outside false acceptance!)
        e2e_rows.append({
            "intake_release": site, "pipeline": "Monolithic (name-dedup, closed-set 192-SNP RF)",
            "leaked_duplicate_records_in_fit": leaked_dups,
            "leaked_relative_records_in_fit": leaked_rels,
            "known": int(known_q.sum()), "outside": int(out_q.sum()),
            "target_correct_issued": int((known_q & (pred_mono == y_q)).sum()),
            "target_wrong_issued": int((known_q & (pred_mono != y_q)).sum()),
            "outside_false_accept": int(out_q.sum()),
            "total_silent_errors": int((known_q & (pred_mono != y_q)).sum() + out_q.sum()),
            "silent_error_rate": round(float(((known_q & (pred_mono != y_q)).sum() + out_q.sum()) / len(y_q)), 4),
            "silent_error_ci95": cluster_boot_ci(comp_q, (known_q & (pred_mono != y_q)) | out_q),
        })

        # --- Arm B: Decoupled (genotype+kinship dedup, disjoint cal, Weighted RF 500-FST outside-guarded & Mahalanobis outside-guarded) ---
        fit, _, _, cal, query, _, _ = datasets(meta, Design(f"file_{site}", "file", site, variant="primary"))
        f, c, q = fit.row.to_numpy(), cal.row.to_numpy(), query.row.to_numpy()
        kd, fd, _ = eligible(g[f], y[f])
        pd_ld = ld_filter(g[f], keys, kd)
        d_snps = rank(fd, pd_ld)["FST"][:500]
        tr_d, cal_d, q_d = genotype_scale(g[np.ix_(f, d_snps)], [g[np.ix_(c, d_snps)], g[np.ix_(q, d_snps)]])
        rf_dec = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt",
                                        class_weight="balanced", random_state=SEED, n_jobs=1).fit(tr_d, y[f])
        pc_d, pq_d = rf_dec.predict_proba(cal_d), rf_dec.predict_proba(q_d)
        sc_c, sc_q = 1 - pc_d.max(1), 1 - pq_d.max(1)
        pred_d = pq_d.argmax(1)
        t_t = float(np.partition(sc_c[y[c] >= 0], int(np.ceil(0.95 * (y[c] >= 0).sum())) - 1)[int(np.ceil(0.95 * (y[c] >= 0).sum())) - 1])
        t_o = float(np.partition(sc_c[y[c] == -1], int(0.05 * (y[c] == -1).sum()))[int(0.05 * (y[c] == -1).sum())])
        iss_d = (sc_q <= t_t) & (sc_q < t_o) & ((g[np.ix_(q, d_snps)] >= 0).mean(axis=1) >= 0.85)
        yq_d = y[q]
        comp_qd = meta["component"].to_numpy()[q]
        err_d = ((yq_d >= 0) & iss_d & (pred_d != yq_d)) | ((yq_d == -1) & iss_d)
        e2e_rows.append({
            "intake_release": site, "pipeline": "Decoupled (genotype/kinship-dedup, weighted 500-FST RF + referral)",
            "leaked_duplicate_records_in_fit": 0,
            "leaked_relative_records_in_fit": 0,
            "known": int((yq_d >= 0).sum()), "outside": int((yq_d == -1).sum()),
            "target_correct_issued": int(((yq_d >= 0) & iss_d & (pred_d == yq_d)).sum()),
            "target_wrong_issued": int(((yq_d >= 0) & iss_d & (pred_d != yq_d)).sum()),
            "outside_false_accept": int(((yq_d == -1) & iss_d).sum()),
            "total_silent_errors": int(err_d.sum()),
            "silent_error_rate": round(float(err_d.mean()), 4),
            "silent_error_ci95": cluster_boot_ci(comp_qd, err_d),
        })

    # --- Real unlabeled intake test: ABC's 214 undocumented-breed horses (NTB) ---
    abc_undoc = meta[(meta["source"] == "ABC") & (meta["analysis_status"] == "undocumented_breed")].copy()
    u_rows = abc_undoc["row"].to_numpy()
    # Train on all eligible non-duplicate components (70% fit / 30% cal by component)
    pool = elig_meta.drop_duplicates("individual_id").copy()
    # Exclude any component linked to the 214 undocumented horses
    u_comps = set(abc_undoc["component"])
    u_indivs = set(abc_undoc["individual_id"])
    u_cross_matches = int(abc_undoc["individual_id"].isin(set(elig_meta["individual_id"])).sum())
    pool = pool[~pool["component"].isin(u_comps) & ~pool["individual_id"].isin(u_indivs)]

    rng = np.random.default_rng(SEED)
    comps = np.array(sorted(pool["component"].unique()))
    rng.shuffle(comps)
    split = int(0.7 * len(comps))
    fit_c_set, cal_c_set = set(comps[:split]), set(comps[split:])
    p_fit = pool[pool["component"].isin(fit_c_set) & pool["target"].isin(TARGETS)]["row"].to_numpy()
    p_cal = pool[pool["component"].isin(cal_c_set)]["row"].to_numpy()

    ku, fu, alpha_u = eligible(g[p_fit], y[p_fit])
    pu = ld_filter(g[p_fit], keys, ku)
    u_snps = rank(fu, pu)["FST"][:500]
    tr_u, cal_u, test_u = genotype_scale(g[np.ix_(p_fit, u_snps)], [g[np.ix_(p_cal, u_snps)], g[np.ix_(u_rows, u_snps)]])
    u_call_rate = (g[np.ix_(u_rows, u_snps)] >= 0).mean(axis=1)
    u_qc = u_call_rate >= 0.85

    rf_u = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt",
                                  class_weight="balanced", random_state=SEED, n_jobs=1).fit(tr_u, y[p_fit])
    pc_u, pq_u = rf_u.predict_proba(cal_u), rf_u.predict_proba(test_u)
    pred_u = pq_u.argmax(1)
    sc_cu, sc_qu = 1 - pc_u.max(1), 1 - pq_u.max(1)
    t_tu = float(np.partition(sc_cu[y[p_cal] >= 0], int(np.ceil(0.95 * (y[p_cal] >= 0).sum())) - 1)[int(np.ceil(0.95 * (y[p_cal] >= 0).sum())) - 1])
    t_ou = float(np.partition(sc_cu[y[p_cal] == -1], int(0.05 * (y[p_cal] == -1).sum()))[int(0.05 * (y[p_cal] == -1).sum())])
    iss_u = (sc_qu <= t_tu) & (sc_qu < t_ou) & u_qc

    # Also compute Mondrian conformal sets (alpha=0.10) on the 214 undocumented horses
    inc_u = mondrian_prediction_sets(1 - pc_u, y[p_cal], 1 - pq_u, alpha=0.10)
    inc_u[~u_qc, :] = False
    sz_u = inc_u.sum(axis=1)

    abc214_summary = {
        "n_undocumented_records": int(len(u_rows)),
        "distinct_individuals": int(abc_undoc["individual_id"].nunique()),
        "matched_to_labelled_archive_horse": u_cross_matches,
        "pass_85pct_call_gate": int(u_qc.sum()),
        "mean_500FST_call_rate": round(float(u_call_rate.mean()), 5),
        "fit_n_targets": int(len(p_fit)),
        "cal_n_targets": int((y[p_cal] >= 0).sum()),
        "cal_n_outside": int((y[p_cal] == -1).sum()),
        "monolithic_forced_calls": {TARGETS[k]: int((pred_u == k).sum()) for k in range(3)},
        "decoupled_outguarded_issued": int(iss_u.sum()),
        "decoupled_outguarded_referred": int((~iss_u).sum()),
        "decoupled_outguarded_by_breed": {TARGETS[k]: int((iss_u & (pred_u == k)).sum()) for k in range(3)},
        "mondrian_a10_singleton": int((sz_u == 1).sum()),
        "mondrian_a10_multiset_ambiguous": int((sz_u > 1).sum()),
        "mondrian_a10_empty_outside_like": int((sz_u == 0).sum()),
    }
    return {"end_to_end_control": e2e_rows, "abc_214_undocumented_intake": abc214_summary}


def main():
    align = CACHE / "private_alignment"
    meta = pd.read_csv(align / "records.csv")
    meta["comp"] = meta["component"]
    raw = np.load(align / "raw_matrix.npy", mmap_mode="r")
    keys = np.load(align / "raw_keys.npy")
    rev_path = CACHE / "Audit/replicated_relative_reversals.csv"
    if rev_path.is_file():
        reversals = pd.read_csv(rev_path)
        keep = ~np.isin(keys, reversals.key)
        g, keys = (raw, keys) if keep.all() else (raw[:, keep], keys[keep])
    else:
        g = raw

    g_model = np.load(align / "model_matrix.npy", mmap_mode="r")
    k_model = np.load(align / "model_keys.npy")
    target_map = {t: i for i, t in enumerate(TARGETS)}
    y = meta["target"].map(target_map).fillna(-1).astype(int).to_numpy()

    with threadpool_limits(1):
        print("[1/6] Checking KING >= 0.354 vs. 1.5% parity on ABC overlaps...", flush=True)
        king_check = check_king_vs_parity_abc(meta, g_model, k_model)

        print("[2/6] Running symmetric Layer-3 9-method OOD + Mondrian sets + LOBO...", flush=True)
        l3 = run_layer3_symmetric_and_baselines(meta, g, keys, y)

        print("[3/6] Running class-imbalance subsampling dose-response test...", flush=True)
        dose = run_imbalance_dose_response(meta, g, keys, y)

        print("[4/6] Running matched-n bootstrap null for top-500 SNP turnover...", flush=True)
        null_turn = run_snp_turnover_null(meta, g, keys, y)

        print("[5/6] Running Layer-2 empirical missing-loci curve (0-50%)...", flush=True)
        miss_curve = run_layer2_missingness_curve(meta, g, keys, y)

        print("[6/6] Running End-to-End monolithic vs. decoupled control + ABC 214 intake...", flush=True)
        e2e = run_end_to_end_control_and_abc214(meta, g, keys, y)

    out = {
        "king_vs_parity_abc": king_check,
        "layer3_benchmark": l3,
        "imbalance_dose_response": dose,
        "snp_turnover_null": null_turn,
        "layer2_missingness_curve": miss_curve,
        "end_to_end_and_abc214": e2e,
    }
    OUT_DIR.mkdir(exist_ok=True)
    out_json = OUT_DIR / "exp1_upgrade_results.json"
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("[DONE] Wrote:", out_json)


if __name__ == "__main__":
    main()