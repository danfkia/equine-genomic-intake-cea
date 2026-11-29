"""Read-only v2.1 final experiment script resolving all Round-2 blocking & high-impact items:
1. B1 & B2: Full 6-release staged ablation (Monolithic closed, Dedup-only closed,
   Guarded unweighted 192-In, Guarded unweighted 500-FST, Guarded weighted 500-FST,
   Mahalanobis LW Mondrian sets, Refer-all) on verified identical held query horses,
   with per-horse & per-record leakage counted STRICTLY on actual fitting rows,
   error-among-issued (selective risk), cluster CIs + exact Clopper-Pearson 95% CIs.
2. B3: ABC 214 undocumented-breed (NTB) intake with direct KING kinship audit against
   all eligible labelled records (phi >= 0.354, 0.177, 0.0884) and 10 repeated 70/30
   splits comparing TRUE monolithic 192-In unweighted RF vs. decoupled weighted
   500-FST RF and Mahalanobis LW rules.
3. B4: Per-breed Mondrian calibration counts, per-breed empirical coverage, set-size
   distributions, automation rates, and QC-forced vs. statistical empty sets.
4. R4: Full 0-50% Stage-2 panel-masking curve comparing mean-imputed RF against a
   missingness-aware gradient-boosted tree baseline (native NaN handling).
5. R7: Arabian-only cross-release platform/cohort shift negative control (7 releases).
6. R8: Fixed-total-N (N_fit = 60) class-ratio dose-response on Yousefi-Mashouf.

Exports ONLY aggregate summaries (zero genotypes, zero individual IDs).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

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


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> list[float] | None:
    if n <= 0:
        return None
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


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


def mondrian_sets(score_cal: np.ndarray, y_cal: np.ndarray, score_test: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    inc = np.zeros((score_test.shape[0], score_cal.shape[1]), dtype=bool)
    for k in range(score_cal.shape[1]):
        u = score_cal[y_cal == k, k]
        pvals = (1.0 + (u[None, :] >= score_test[:, k][:, None]).sum(axis=1)) / (len(u) + 1.0)
        inc[:, k] = pvals > alpha
    return inc


def fit_mahalanobis(tr_x: np.ndarray, y_fit: np.ndarray, cal_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    means = np.stack([tr_x[y_fit == k].mean(axis=0) for k in range(3)])
    centered = np.vstack([tr_x[y_fit == k] - means[k] for k in range(3)])
    prec = LedoitWolf().fit(centered).precision_
    m_cal = np.column_stack([np.sqrt(np.einsum("ij,jk,ik->i", cal_x - means[k], prec, cal_x - means[k])) for k in range(3)])
    m_tst = np.column_stack([np.sqrt(np.einsum("ij,jk,ik->i", test_x - means[k], prec, test_x - means[k])) for k in range(3)])
    return m_cal, m_tst


def summarize_arm(site: str, arm: str, y_q: np.ndarray, pred: np.ndarray, issued: np.ndarray,
                  comp_q: np.ndarray, fit_n: int, leak_info: dict) -> dict:
    known = y_q >= 0
    outside = y_q == -1
    n_tot = int(len(y_q))
    n_k = int(known.sum())
    n_o = int(outside.sum())
    t_ok = int((known & issued & (pred == y_q)).sum())
    t_err = int((known & issued & (pred != y_q)).sum())
    o_acc = int((outside & issued).sum())
    n_iss = int(issued.sum())
    n_ref = n_tot - n_iss
    n_err = t_err + o_acc
    err_mask = (known & issued & (pred != y_q)) | (outside & issued)
    return {
        "held_release": site,
        "arm": arm,
        "fit_records": int(fit_n),
        **leak_info,
        "arrivals": n_tot,
        "known": n_k,
        "outside": n_o,
        "held_components": int(len(np.unique(comp_q))),
        "issued": n_iss,
        "referred": n_ref,
        "referral_rate": round(n_ref / n_tot, 4),
        "target_correct_issued": t_ok,
        "KCI": round(t_ok / n_k, 4),
        "target_wrong_issued": t_err,
        "outside_admitted": o_acc,
        "FAR": round(o_acc / n_o, 4) if n_o > 0 else None,
        "silent_errors": n_err,
        "error_per_arrival": round(n_err / n_tot, 4),
        "error_per_arrival_cluster_ci95": cluster_boot_ci(comp_q, err_mask),
        "error_per_arrival_exact_ci95": clopper_pearson_ci(n_err, n_tot),
        "error_among_issued": round(n_err / n_iss, 4) if n_iss > 0 else None,
        "error_among_issued_exact_ci95": clopper_pearson_ci(n_err, n_iss) if n_iss > 0 else None,
        "delta_U_C5": int(n_iss - 5 * n_err),
    }


def measure_fit_leakage(fit_df: pd.DataFrame, q_df: pd.DataFrame) -> dict:
    """Measure duplicate and relative leakage STRICTLY on actual fitting rows."""
    q_indivs = set(q_df["individual_id"])
    q_comps = set(q_df["component"])
    q_t_indivs = set(q_df.loc[q_df["target"].isin(TARGETS), "individual_id"])
    q_t_comps = set(q_df.loc[q_df["target"].isin(TARGETS), "component"])

    dup_mask = fit_df["individual_id"].isin(q_indivs)
    rel_mask = (~dup_mask) & fit_df["component"].isin(q_comps)

    dup_indivs = set(fit_df.loc[dup_mask, "individual_id"])
    rel_comps = set(fit_df.loc[rel_mask, "component"])

    # Distinct held horses exposed in actual fitting rows
    held_dup_horses = int(q_df["individual_id"].isin(dup_indivs).sum())
    held_rel_only_horses = int((~q_df["individual_id"].isin(dup_indivs) & q_df["component"].isin(rel_comps)).sum())
    held_t_dup_horses = int(q_df.loc[q_df["target"].isin(TARGETS), "individual_id"].isin(dup_indivs).sum())
    held_t_rel_only_horses = int(
        (~q_df.loc[q_df["target"].isin(TARGETS), "individual_id"].isin(dup_indivs)
         & q_df.loc[q_df["target"].isin(TARGETS), "component"].isin(rel_comps)).sum()
    )
    return {
        "fit_dup_records": int(dup_mask.sum()),
        "fit_rel_records": int(rel_mask.sum()),
        "exposed_held_horses_dup": held_dup_horses,
        "exposed_held_horses_rel_only": held_rel_only_horses,
        "exposed_held_targets_dup": held_t_dup_horses,
        "exposed_held_targets_rel_only": held_t_rel_only_horses,
    }


def run_six_release_staged_ablation(meta: pd.DataFrame, g: np.ndarray, keys: np.ndarray, y: np.ndarray) -> dict:
    """B1 & B2: Staged ablation across ALL 6 supported releases on verified identical held query horses."""
    locked_roles = pd.read_csv(REDESIGN / "role_audit.csv")
    elig_meta = meta[meta["analysis_status"].eq("included")].copy()
    ablation_rows = []
    conformal_breed_rows = []

    for site in SOURCES:
        if site == "ABC":
            continue
        fit, _, _, cal, query, _, _ = datasets(meta, Design(f"file_{site}", "file", site, variant="primary"))
        q_sha = hashlib.sha256("\n".join(sorted(query.record)).encode()).hexdigest()
        exp_sha = locked_roles.loc[(locked_roles.held_release == site) & (locked_roles.role == "query"), "records_sha256"].iloc[0]
        assert q_sha == exp_sha, f"Query fold SHA mismatch on {site}"

        # Use the EXACT same held query horses across ALL arms
        q_df = query.copy()
        q = q_df["row"].to_numpy()
        f, c = fit["row"].to_numpy(), cal["row"].to_numpy()
        y_q, y_f, y_c = y[q], y[f], y[c]
        comp_q = q_df["component"].to_numpy()

        # Verify empirically that decoupled fit & cal have zero overlap with query
        dec_leak = measure_fit_leakage(fit, q_df)
        cal_leak = measure_fit_leakage(cal, q_df)
        assert dec_leak["fit_dup_records"] == 0 and dec_leak["fit_rel_records"] == 0, f"Leak in decoupled fit on {site}!"
        assert cal_leak["fit_dup_records"] == 0 and cal_leak["fit_rel_records"] == 0, f"Leak in decoupled cal on {site}!"

        # --- Arm 1: Monolithic closed-set (name-only dedup -> actual target fit rows -> 192-In -> unweighted RF -> forced) ---
        q_iids = set(q_df["iid"])
        mono_fit_df = elig_meta[
            (~elig_meta["source"].eq(site))
            & (~elig_meta["iid"].isin(q_iids))
            & (elig_meta["target"].isin(TARGETS))
        ].copy()
        mono_leak = measure_fit_leakage(mono_fit_df, q_df)
        mf = mono_fit_df["row"].to_numpy()
        km, fm, _ = eligible(g[mf], y[mf])
        pm = ld_filter(g[mf], keys, km)
        snps_m192 = rank(fm, pm)["In"][:192]
        tr_m, q_m = genotype_scale(g[np.ix_(mf, snps_m192)], [g[np.ix_(q, snps_m192)]])
        rf_m = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", random_state=SEED, n_jobs=1).fit(tr_m, y[mf])
        pred_m = rf_m.predict_proba(q_m).argmax(1)
        ablation_rows.append(summarize_arm(site, "1_Monolithic_closed_192In", y_q, pred_m, np.ones(len(q), bool), comp_q, len(mf), mono_leak))

        # --- Arm 2: Genotype/kinship-dedup ONLY closed-set (192-In, unweighted RF, forced) ---
        kd, fd, alpha_d = eligible(g[f], y_f)
        pd_ld = ld_filter(g[f], keys, kd)
        snps_d192 = rank(fd, pd_ld)["In"][:192]
        snps_d500 = rank(fd, pd_ld)["FST"][:500]
        tr_d192, cal_d192, q_d192 = genotype_scale(g[np.ix_(f, snps_d192)], [g[np.ix_(c, snps_d192)], g[np.ix_(q, snps_d192)]])
        qc_192 = (g[np.ix_(q, snps_d192)] >= 0).mean(axis=1) >= 0.85
        rf_d192 = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", random_state=SEED, n_jobs=1).fit(tr_d192, y_f)
        p_d192_c, p_d192_q = rf_d192.predict_proba(cal_d192), rf_d192.predict_proba(q_d192)
        ablation_rows.append(summarize_arm(site, "2_Dedup_closed_192In", y_q, p_d192_q.argmax(1), np.ones(len(q), bool), comp_q, len(f), dec_leak))

        # --- Arm 3a: Dedup + Guarded unweighted 192-In RF (isolates abstention on exact same 192-SNP panel!) ---
        sc192_c, sc192_q = 1 - p_d192_c.max(1), 1 - p_d192_q.max(1)
        t_t192 = float(np.partition(sc192_c[y_c >= 0], int(np.ceil(0.95 * (y_c >= 0).sum())) - 1)[int(np.ceil(0.95 * (y_c >= 0).sum())) - 1])
        t_o192 = float(np.partition(sc192_c[y_c == -1], int(0.05 * (y_c == -1).sum()))[int(0.05 * (y_c == -1).sum())])
        iss_192 = (sc192_q <= t_t192) & (sc192_q < t_o192) & qc_192
        ablation_rows.append(summarize_arm(site, "3a_Guarded_unweighted_192In", y_q, p_d192_q.argmax(1), iss_192, comp_q, len(f), dec_leak))

        # --- 500-FST shared setup ---
        raw_f500, raw_c500, raw_q500 = g[np.ix_(f, snps_d500)], g[np.ix_(c, snps_d500)], g[np.ix_(q, snps_d500)]
        tr_500, cal_500, q_500 = genotype_scale(raw_f500, [raw_c500, raw_q500])
        qc_500 = (raw_q500 >= 0).mean(axis=1) >= 0.85

        rf_u500 = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", random_state=SEED, n_jobs=1).fit(tr_500, y_f)
        rf_w500 = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=SEED, n_jobs=1).fit(tr_500, y_f)
        ridge_500 = LogisticRegression(C=2.0, class_weight="balanced", max_iter=500, random_state=SEED).fit(tr_500, y_f)

        pu_c, pu_q = rf_u500.predict_proba(cal_500), rf_u500.predict_proba(q_500)
        pw_c, pw_q = rf_w500.predict_proba(cal_500), rf_w500.predict_proba(q_500)
        pr_c, pr_q = ridge_500.predict_proba(cal_500), ridge_500.predict_proba(q_500)
        maha_c, maha_q = fit_mahalanobis(tr_500, y_f, cal_500, q_500)
        ll_c, ll_q = exact_hwe_ll(raw_c500, alpha_d[:, snps_d500]), exact_hwe_ll(raw_q500, alpha_d[:, snps_d500])

        # --- Arm 3b: Dedup + Guarded unweighted 500-FST RF ---
        scu_c, scu_q = 1 - pu_c.max(1), 1 - pu_q.max(1)
        t_tu = float(np.partition(scu_c[y_c >= 0], int(np.ceil(0.95 * (y_c >= 0).sum())) - 1)[int(np.ceil(0.95 * (y_c >= 0).sum())) - 1])
        t_ou = float(np.partition(scu_c[y_c == -1], int(0.05 * (y_c == -1).sum()))[int(0.05 * (y_c == -1).sum())])
        iss_u500 = (scu_q <= t_tu) & (scu_q < t_ou) & qc_500
        ablation_rows.append(summarize_arm(site, "3b_Guarded_unweighted_500FST", y_q, pu_q.argmax(1), iss_u500, comp_q, len(f), dec_leak))

        # --- Arm 4: Dedup + Guarded weighted 500-FST RF ---
        scw_c, scw_q = 1 - pw_c.max(1), 1 - pw_q.max(1)
        t_tw = float(np.partition(scw_c[y_c >= 0], int(np.ceil(0.95 * (y_c >= 0).sum())) - 1)[int(np.ceil(0.95 * (y_c >= 0).sum())) - 1])
        t_ow = float(np.partition(scw_c[y_c == -1], int(0.05 * (y_c == -1).sum()))[int(0.05 * (y_c == -1).sum())])
        iss_w500 = (scw_q <= t_tw) & (scw_q < t_ow) & qc_500
        ablation_rows.append(summarize_arm(site, "4_Guarded_weighted_500FST", y_q, pw_q.argmax(1), iss_w500, comp_q, len(f), dec_leak))

        # --- Arm 5: Mahalanobis LW Mondrian conformal sets (alpha=0.10, singleton issuance) ---
        inc_maha = mondrian_sets(maha_c, y_c, maha_q, alpha=0.10)
        inc_maha_qc = inc_maha.copy()
        inc_maha_qc[~qc_500, :] = False
        sing_maha = inc_maha_qc.sum(axis=1) == 1
        ablation_rows.append(summarize_arm(site, "5_Mahalanobis_Mondrian_a10", y_q, inc_maha_qc.argmax(1), sing_maha, comp_q, len(f), dec_leak))

        # --- Arm 6: Refer-all baseline ---
        ablation_rows.append(summarize_arm(site, "6_Refer_all_baseline", y_q, np.zeros(len(q), int), np.zeros(len(q), bool), comp_q, len(f), dec_leak))

        # --- B4: Detailed per-breed conformal calibration counts, coverage, set sizes, QC vs stat empty ---
        for mname, sc_cal, sc_tst in [
            ("Weighted RF", 1 - pw_c, 1 - pw_q),
            ("Balanced Ridge", 1 - pr_c, 1 - pr_q),
            ("Mahalanobis LW", maha_c, maha_q),
            ("Paetkau HWE-LL", -ll_c, -ll_q),
        ]:
            inc_raw = mondrian_sets(sc_cal, y_c, sc_tst, alpha=0.10)
            inc_qc = inc_raw.copy()
            inc_qc[~qc_500, :] = False
            sz_raw, sz_qc = inc_raw.sum(axis=1), inc_qc.sum(axis=1)
            known_m, out_m = y_q >= 0, y_q == -1
            per_breed = {}
            for k, bname in enumerate(TARGETS):
                n_cal_k = int((y_c == k).sum())
                n_fit_k = int((y_f == k).sum())
                bm = y_q == k
                n_held_k = int(bm.sum())
                cov_k = int(inc_qc[bm, k].sum()) if n_held_k > 0 else None
                per_breed[bname] = {
                    "fit_n": n_fit_k,
                    "cal_n": n_cal_k,
                    "cal_n_le_8_flag": n_cal_k <= 8,
                    "held_n": n_held_k,
                    "covered_n": cov_k,
                    "coverage": round(cov_k / n_held_k, 4) if n_held_k > 0 else None,
                }
            conformal_breed_rows.append({
                "held_release": site,
                "method": mname,
                "target_mean_set_size": round(float(sz_qc[known_m].mean()), 3),
                "outside_mean_set_size": round(float(sz_qc[out_m].mean()), 3) if out_m.any() else None,
                "overall_singleton_automation_rate": round(float((sz_qc == 1).mean()), 4),
                "target_qc_fail_empty": int((known_m & (~qc_500)).sum()),
                "target_stat_empty": int((known_m & qc_500 & (sz_raw == 0)).sum()),
                "outside_qc_fail_empty": int((out_m & (~qc_500)).sum()),
                "outside_stat_empty": int((out_m & qc_500 & (sz_raw == 0)).sum()),
                "per_breed": per_breed,
            })

    return {"six_release_ablation": ablation_rows, "conformal_per_breed_details": conformal_breed_rows}


def run_abc_214_audit_and_comparator(meta: pd.DataFrame, g: np.ndarray, keys: np.ndarray, y: np.ndarray,
                                     g_model: np.ndarray, k_model: np.ndarray) -> dict:
    """B3: Direct KING kinship audit of ABC's 214 NTB horses + 10-split comparison of
    TRUE monolithic (name-only dedup, 192-In, unweighted RF) vs. decoupled weighted 500-FST RF
    and Mahalanobis LW models."""
    elig_meta = meta[meta["analysis_status"].eq("included")].copy()
    abc_undoc = meta[(meta["source"] == "ABC") & (meta["analysis_status"] == "undocumented_breed")].copy()
    u_rows = abc_undoc["row"].to_numpy()
    e_rows = elig_meta["row"].to_numpy()

    # 1. Direct KING-robust kinship matrix between 214 NTB horses and all 2,536 eligible labelled records + within NTB
    pick = evenly_spaced(k_model)
    all_idx = np.concatenate([u_rows, e_rows])
    m = g_model[np.ix_(all_idx, pick)]
    c, nh, hh, opp = genotype_products(m, True)
    denom = np.minimum(nh, nh.T)
    ss = np.full_like(c, -1.0)
    np.divide(nh + nh.T - 2 * hh + 4 * opp, 4 * denom, where=(denom > 0) & (c >= 1000), out=ss)
    phi = np.where((c >= 1000) & (denom > 0), 0.5 - ss, -np.inf)

    n_u = len(u_rows)
    phi_u_e = phi[:n_u, n_u:]
    phi_u_u = phi[:n_u, :n_u].copy()
    np.fill_diagonal(phi_u_u, -np.inf)

    max_phi_to_elig = phi_u_e.max(axis=1)
    # Eligible rows related (phi >= 0.0884) to ANY NTB horse
    rel_elig_mask = (phi_u_e >= 0.0884).any(axis=0)
    rel_elig_comps = set(elig_meta.iloc[np.flatnonzero(rel_elig_mask)]["component"])

    king_audit = {
        "n_ntb_records": n_u,
        "distinct_ntb_individuals_by_id": int(abc_undoc["individual_id"].nunique()),
        "spaced_loci_checked": int(len(pick)),
        "ntb_with_dup_in_elig_phi_ge_0354": int((max_phi_to_elig >= 0.354).sum()),
        "ntb_with_1stdeg_in_elig_phi_ge_0177": int((max_phi_to_elig >= 0.177).sum()),
        "ntb_with_2nddeg_in_elig_phi_ge_00884": int((max_phi_to_elig >= 0.0884).sum()),
        "ntb_max_phi_to_elig_median_max": [round(float(np.median(max_phi_to_elig)), 4), round(float(max_phi_to_elig.max()), 4)],
        "within_ntb_dup_pairs_phi_ge_0354": int(((phi_u_u >= 0.354).sum()) // 2),
        "within_ntb_rel_pairs_phi_ge_00884": int(((phi_u_u >= 0.0884).sum()) // 2),
        "elig_components_linked_to_ntb_phi_ge_00884": len(rel_elig_comps),
    }

    # 2. True Monolithic comparator (name-only dedup against NTB IIDs, ALL eligible target records, 192-In, unweighted RF)
    u_iids = set(abc_undoc["iid"])
    mono_fit = elig_meta[(~elig_meta["iid"].isin(u_iids)) & (elig_meta["target"].isin(TARGETS))]
    mf = mono_fit["row"].to_numpy()
    km, fm, _ = eligible(g[mf], y[mf])
    pm = ld_filter(g[mf], keys, km)
    snps_m192 = rank(fm, pm)["In"][:192]
    tr_m, u_m = genotype_scale(g[np.ix_(mf, snps_m192)], [g[np.ix_(u_rows, snps_m192)]])
    rf_mono = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", random_state=SEED, n_jobs=1).fit(tr_m, y[mf])
    pred_mono = rf_mono.predict_proba(u_m).argmax(1)
    mono_summary = {
        "fit_target_records": int(len(mf)),
        "forced_calls": {TARGETS[k]: int((pred_mono == k).sum()) for k in range(3)},
    }

    # 3. Decoupled models across 10 repeated 70/30 kinship-component splits (explicitly excluding NTB-linked components!)
    pool = elig_meta.drop_duplicates("individual_id").copy()
    pool = pool[~pool["component"].isin(rel_elig_comps)].copy()
    comps_all = np.array(sorted(pool["component"].unique()))

    rep_rows = []
    for rep in range(10):
        rng = np.random.default_rng(SEED + 31 * rep)
        perm = rng.permutation(comps_all)
        split = int(0.7 * len(perm))
        fit_c, cal_c = set(perm[:split]), set(perm[split:])
        p_fit = pool[pool["component"].isin(fit_c) & pool["target"].isin(TARGETS)]["row"].to_numpy()
        p_cal = pool[pool["component"].isin(cal_c)]["row"].to_numpy()

        ku, fu, _ = eligible(g[p_fit], y[p_fit])
        pu = ld_filter(g[p_fit], keys, ku)
        u_snps = rank(fu, pu)["FST"][:500]
        raw_uf, raw_uc, raw_ut = g[np.ix_(p_fit, u_snps)], g[np.ix_(p_cal, u_snps)], g[np.ix_(u_rows, u_snps)]
        tr_u, cal_u, tst_u = genotype_scale(raw_uf, [raw_uc, raw_ut])
        u_qc = (raw_ut >= 0).mean(axis=1) >= 0.85

        # Weighted RF 500-FST
        rf_w = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt",
                                      class_weight="balanced", random_state=SEED + rep, n_jobs=1).fit(tr_u, y[p_fit])
        pc_w, pt_w = rf_w.predict_proba(cal_u), rf_w.predict_proba(tst_u)
        pred_w = pt_w.argmax(1)
        sc_cw, sc_tw = 1 - pc_w.max(1), 1 - pt_w.max(1)
        t_tw = float(np.partition(sc_cw[y[p_cal] >= 0], int(np.ceil(0.95 * (y[p_cal] >= 0).sum())) - 1)[int(np.ceil(0.95 * (y[p_cal] >= 0).sum())) - 1])
        t_ow = float(np.partition(sc_cw[y[p_cal] == -1], int(0.05 * (y[p_cal] == -1).sum()))[int(0.05 * (y[p_cal] == -1).sum())])
        iss_w = (sc_tw <= t_tw) & (sc_tw < t_ow) & u_qc
        inc_w = mondrian_sets(1 - pc_w, y[p_cal], 1 - pt_w, alpha=0.10)
        inc_w[~u_qc, :] = False
        sz_w = inc_w.sum(axis=1)

        # Mahalanobis LW 500-FST
        mc, mt = fit_mahalanobis(tr_u, y[p_fit], cal_u, tst_u)
        sc_cm, sc_tm = mc.min(1), mt.min(1)
        t_tm = float(np.partition(sc_cm[y[p_cal] >= 0], int(np.ceil(0.95 * (y[p_cal] >= 0).sum())) - 1)[int(np.ceil(0.95 * (y[p_cal] >= 0).sum())) - 1])
        t_om = float(np.partition(sc_cm[y[p_cal] == -1], int(0.05 * (y[p_cal] == -1).sum()))[int(0.05 * (y[p_cal] == -1).sum())])
        iss_m = (sc_tm <= t_tm) & (sc_tm < t_om) & u_qc
        inc_m = mondrian_sets(mc, y[p_cal], mt, alpha=0.10)
        inc_m[~u_qc, :] = False
        sz_m = inc_m.sum(axis=1)

        rep_rows.append({
            "rep": rep,
            "fit_n": int(len(p_fit)), "cal_target_n": int((y[p_cal] >= 0).sum()), "cal_out_n": int((y[p_cal] == -1).sum()),
            "wrf_argmax_arab": int((pred_w == 0).sum()), "wrf_argmax_tb": int((pred_w == 1).sum()), "wrf_argmax_turk": int((pred_w == 2).sum()),
            "wrf_guarded_issued": int(iss_w.sum()), "wrf_guarded_referred": int((~iss_w).sum()),
            "wrf_mondrian_singleton": int((sz_w == 1).sum()), "wrf_mondrian_multi": int((sz_w > 1).sum()), "wrf_mondrian_empty": int((sz_w == 0).sum()),
            "maha_guarded_issued": int(iss_m.sum()), "maha_guarded_referred": int((~iss_m).sum()),
            "maha_mondrian_singleton": int((sz_m == 1).sum()), "maha_mondrian_multi": int((sz_m > 1).sum()), "maha_mondrian_empty": int((sz_m == 0).sum()),
        })

    df_rep = pd.DataFrame(rep_rows)
    agg = {}
    for col in df_rep.columns:
        if col == "rep":
            continue
        agg[col] = {
            "median": round(float(df_rep[col].median()), 1),
            "min": int(df_rep[col].min()),
            "max": int(df_rep[col].max()),
        }
    return {
        "king_kinship_audit": king_audit,
        "true_monolithic_192In_unweighted_rf": mono_summary,
        "decoupled_10split_summary_kin_cleaned": agg,
        "decoupled_10split_reps": rep_rows,
    }


def run_stage2_missingness_aware_comparison(meta: pd.DataFrame, g: np.ndarray, keys: np.ndarray, y: np.ndarray) -> list[dict]:
    """R4: Full 0-50% masking curve comparing mean-imputed RF vs. missingness-aware
    boosted trees (XGBoost / HistGBDT with native NaN handling, zero imputation)."""
    rows = []
    for site in ("Mousavi", "Sadeghi"):
        fit, _, _, cal, query, _, _ = datasets(meta, Design(f"file_{site}", "file", site, variant="primary"))
        f, c, q = fit.row.to_numpy(), cal.row.to_numpy(), query.row.to_numpy()
        y_fit, y_cal, y_test = y[f], y[c], y[q]
        keep_m, freq, _ = eligible(g[f], y_fit)
        pruned = ld_filter(g[f], keys, keep_m)
        markers = rank(freq, pruned)["In"][:192]
        raw_f, raw_c, raw_q = g[np.ix_(f, markers)], g[np.ix_(c, markers)], g[np.ix_(q, markers)]

        # Model A: Mean-imputed RF
        tr_x, cal_x = genotype_scale(raw_f, [raw_c])
        rf = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", random_state=SEED, n_jobs=1).fit(tr_x, y_fit)
        p_rf_c = rf.predict_proba(cal_x)
        dec_rf = calibrate(np.column_stack((np.zeros(len(c)), 1 - p_rf_c.max(1))), "confidence", y_cal, np.arange(len(c)))

        # Model B: Missingness-aware GBDT (native NaN handling, NO mean imputation)
        xf_nan = np.where(raw_f >= 0, raw_f.astype(np.float32), np.nan)
        xc_nan = np.where(raw_c >= 0, raw_c.astype(np.float32), np.nan)
        if HAS_XGB:
            gbdt = XGBClassifier(n_estimators=128, max_depth=4, learning_rate=0.1, subsample=0.8,
                                 colsample_bytree=0.8, eval_metric="mlogloss", random_state=SEED, n_jobs=1).fit(xf_nan, y_fit)
            gbdt_name = "XGBoost_native_NaN"
        else:
            gbdt = HistGradientBoostingClassifier(max_iter=128, max_depth=4, random_state=SEED).fit(xf_nan, y_fit)
            gbdt_name = "HistGBDT_native_NaN"
        p_gb_c = gbdt.predict_proba(xc_nan)
        dec_gb = calibrate(np.column_stack((np.zeros(len(c)), 1 - p_gb_c.max(1))), "confidence", y_cal, np.arange(len(c)))

        known, outside = y_test >= 0, y_test == -1
        for drop_frac in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50):
            n_reps = 1 if drop_frac == 0.0 else 5
            for mlabel, is_rf in [("RF_mean_imputed", True), (gbdt_name, False)]:
                f_accs, kcis, fars, aucs = [], [], [], []
                for rep in range(n_reps):
                    rng = np.random.default_rng(SEED + int(1000 * drop_frac) + rep)
                    dq = raw_q.copy()
                    if drop_frac > 0:
                        drop_cols = rng.choice(192, int(round(drop_frac * 192)), replace=False)
                        dq[:, drop_cols] = -1
                    if is_rf:
                        _, qx = genotype_scale(raw_f, [dq])
                        pq = rf.predict_proba(qx)
                        dec = dec_rf
                    else:
                        qx = np.where(dq >= 0, dq.astype(np.float32), np.nan)
                        pq = gbdt.predict_proba(qx)
                        dec = dec_gb
                    pred = pq.argmax(1)
                    sc = 1.0 - pq.max(1)
                    iss = (sc <= dec.reference_limit) & (sc < dec.outside_limit)
                    f_accs.append(float((pred[known] == y_test[known]).mean()))
                    kcis.append(float(((pred == y_test) & iss)[known].mean()))
                    fars.append(float(iss[outside].mean()))
                    aucs.append(float(roc_auc_score(known, -sc)))
                rows.append({
                    "held_release": site, "model": mlabel, "dropped_fraction": drop_frac,
                    "retained_loci": int(round((1.0 - drop_frac) * 192)), "reps": n_reps,
                    "known": int(known.sum()), "outside": int(outside.sum()),
                    "forced_acc_med": round(float(np.median(f_accs)), 4),
                    "KCI_ungated_med": round(float(np.median(kcis)), 4),
                    "FAR_ungated_med": round(float(np.median(fars)), 4),
                    "OOD_AUROC_med": round(float(np.median(aucs)), 4),
                })
    return rows


def run_arabian_platform_control(meta: pd.DataFrame, g: np.ndarray, keys: np.ndarray, y: np.ndarray) -> dict:
    """R7: Arabian-only cross-release platform/cohort shift negative control across all 7 releases."""
    elig = meta[meta["analysis_status"].eq("included")].copy()
    arab = elig[elig["target"] == "Arabian"].drop_duplicates(subset=["source", "individual_id"]).copy()
    # Keep distinct horses (if same horse appears in multiple releases, keep unique per release? Better: drop cross-release duplicates so classifier predicts release from assay/subpopulation shift, NOT individual identity!)
    dup_ids = arab["individual_id"][arab["individual_id"].duplicated(keep=False)].unique()
    arab_uniq = arab[~arab["individual_id"].isin(dup_ids)].copy()

    rows_idx = arab_uniq["row"].to_numpy()
    src_labels, src_names = pd.factorize(arab_uniq["source"], sort=True)
    groups = arab_uniq["component"].to_numpy()

    # Subsample 2,000 evenly spaced markers across the 15,900 universe for clean fast CV
    step = max(1, g.shape[1] // 2000)
    m_cols = np.arange(0, g.shape[1], step)[:2000]
    raw_a = g[np.ix_(rows_idx, m_cols)]
    # Simple column mean imputation
    col_means = np.where((raw_a >= 0).sum(0) > 0, np.maximum(raw_a, 0).sum(0) / np.maximum(1, (raw_a >= 0).sum(0)), 0.0)
    x_a = np.where(raw_a >= 0, raw_a.astype(np.float32), col_means.astype(np.float32))

    sgkf = StratifiedGroupKFold(n_splits=5)
    preds_rf = np.zeros(len(src_labels), dtype=int)
    preds_lr = np.zeros(len(src_labels), dtype=int)
    for tr, te in sgkf.split(x_a, src_labels, groups):
        rf = RandomForestClassifier(n_estimators=128, class_weight="balanced", random_state=SEED, n_jobs=1).fit(x_a[tr], src_labels[tr])
        lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=SEED).fit(x_a[tr], src_labels[tr])
        preds_rf[te] = rf.predict(x_a[te])
        preds_lr[te] = lr.predict(x_a[te])

    # Also evaluate Arabian-only forced accuracy & median max-P across the 6 primary holdouts (500 FST RF)
    transfer_rows = []
    for site in SOURCES:
        if site == "ABC":
            continue
        fit, _, _, cal, query, _, _ = datasets(meta, Design(f"file_{site}", "file", site, variant="primary"))
        f, q = fit["row"].to_numpy(), query["row"].to_numpy()
        y_f, y_q = y[f], y[q]
        km, fm, _ = eligible(g[f], y_f)
        pm = ld_filter(g[f], keys, km)
        m500 = rank(fm, pm)["FST"][:500]
        tr_x, q_x = genotype_scale(g[np.ix_(f, m500)], [g[np.ix_(q, m500)]])
        rf_u = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", random_state=SEED, n_jobs=1).fit(tr_x, y_f)
        rf_w = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=SEED, n_jobs=1).fit(tr_x, y_f)
        pu, pw = rf_u.predict_proba(q_x), rf_w.predict_proba(q_x)
        am = y_q == 0
        transfer_rows.append({
            "held_release": site,
            "n_held_arabian": int(am.sum()),
            "unweighted_arabian_forced_acc": round(float((pu[am].argmax(1) == 0).mean()), 4),
            "unweighted_arabian_maxP_med": round(float(np.median(pu[am].max(1))), 4),
            "weighted_arabian_forced_acc": round(float((pw[am].argmax(1) == 0).mean()), 4),
            "weighted_arabian_maxP_med": round(float(np.median(pw[am].max(1))), 4),
        })

    return {
        "unique_single_release_arabians": int(len(arab_uniq)),
        "counts_by_release": {str(s): int((arab_uniq["source"] == s).sum()) for s in src_names},
        "source_prediction_5fold_groupCV": {
            "chance_majority_acc": round(float(np.bincount(src_labels).max() / len(src_labels)), 4),
            "rf_accuracy": round(float(accuracy_score(src_labels, preds_rf)), 4),
            "rf_macro_f1": round(float(f1_score(src_labels, preds_rf, average="macro")), 4),
            "ridge_accuracy": round(float(accuracy_score(src_labels, preds_lr)), 4),
            "ridge_macro_f1": round(float(f1_score(src_labels, preds_lr, average="macro")), 4),
        },
        "arabian_transfer_per_holdout": transfer_rows,
    }


def run_fixed_n_imbalance_control(meta: pd.DataFrame, g: np.ndarray, keys: np.ndarray, y: np.ndarray) -> list[dict]:
    """R8: Fixed total fitting size N_fit = 60 on Yousefi-Mashouf varying Arabian:TB:Turkmen
    ratio cleanly without changing total sample size (10 draws per setting)."""
    fit, _, _, _, query, _, _ = datasets(meta, Design("file_Yousefi-Mashouf", "file", "Yousefi-Mashouf", variant="primary"))
    f, q = fit["row"].to_numpy(), query["row"].to_numpy()
    y_fit, y_test = y[f], y[q]
    pop_test = meta["population"].to_numpy()[q]
    known = y_test >= 0
    tb_mask, kurd_mask = (y_test == 1), (pop_test == "Kurdish")

    km, fm, _ = eligible(g[f], y_fit)
    pm = ld_filter(g[f], keys, km)
    markers = rank(fm, pm)["FST"][:500]
    f0, f1, f2 = f[y_fit == 0], f[y_fit == 1], f[y_fit == 2]

    rows = []
    # Fixed total N_fit = 60 across four class ratios (Arabian, TB, Turkmen)
    for n0, n1, n2 in [(20, 20, 20), (30, 15, 15), (40, 10, 10), (44, 8, 8)]:
        for weighted in (False, True):
            aucs_p, aucs_tk, tb_meds, k_meds = [], [], [], []
            for rep in range(10):
                rng = np.random.default_rng(SEED + 900 + 17 * n0 + rep)
                sub_f = np.concatenate([
                    rng.choice(f0, n0, replace=False),
                    rng.choice(f1, n1, replace=False),
                    rng.choice(f2, n2, replace=False),
                ])
                tr_x, tst_x = genotype_scale(g[np.ix_(sub_f, markers)], [g[np.ix_(q, markers)]])
                rf = RandomForestClassifier(
                    n_estimators=128, min_samples_leaf=2, max_features="sqrt",
                    class_weight="balanced" if weighted else None, random_state=SEED + rep, n_jobs=1,
                ).fit(tr_x, y[sub_f])
                mp = rf.predict_proba(tst_x).max(1)
                aucs_p.append(float(roc_auc_score(known, mp)))
                m_tk = tb_mask | kurd_mask
                aucs_tk.append(float(roc_auc_score(tb_mask[m_tk], mp[m_tk])))
                tb_meds.append(float(np.median(mp[tb_mask])))
                k_meds.append(float(np.median(mp[kurd_mask])))
            rows.append({
                "total_fit_n": n0 + n1 + n2,
                "counts_arab_tb_turk": f"{n0}:{n1}:{n2}",
                "arab_to_tb_ratio": round(n0 / n1, 2),
                "class_weighted": weighted,
                "reps": 10,
                "pooled_AUROC_med": round(float(np.median(aucs_p)), 4),
                "pooled_AUROC_range": [round(float(np.min(aucs_p)), 4), round(float(np.max(aucs_p)), 4)],
                "TB_vs_Kurdish_AUROC_med": round(float(np.median(aucs_tk)), 4),
                "TB_maxP_med": round(float(np.median(tb_meds)), 4),
                "Kurdish_maxP_med": round(float(np.median(k_meds)), 4),
            })
    return rows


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
        print("[1/5] Running 6-release staged ablation (B1/B2) + per-breed conformal audit (B4)...", flush=True)
        ablation = run_six_release_staged_ablation(meta, g, keys, y)

        print("[2/5] Running ABC 214 NTB KING audit + 10-split true monolithic comparator (B3)...", flush=True)
        abc214 = run_abc_214_audit_and_comparator(meta, g, keys, y, g_model, k_model)

        print("[3/5] Running Stage-2 0-50% masking curve: mean-imputed RF vs native-NaN GBDT (R4)...", flush=True)
        mask_cmp = run_stage2_missingness_aware_comparison(meta, g, keys, y)

        print("[4/5] Running Arabian-only cross-release platform-shift control (R7)...", flush=True)
        arab_ctrl = run_arabian_platform_control(meta, g, keys, y)

        print("[5/5] Running fixed-N=60 class-ratio dose-response on Yousefi-Mashouf (R8)...", flush=True)
        fixed_n = run_fixed_n_imbalance_control(meta, g, keys, y)

    out = {
        "matrix_dimensions": {
            "raw_matrix_loci": int(len(keys)),
            "model_matrix_loci": int(len(k_model)),
        },
        "ablation_and_conformal": ablation,
        "abc_214_ntb_audit": abc214,
        "stage2_masking_missingness_aware": mask_cmp,
        "arabian_platform_control": arab_ctrl,
        "fixed_n60_dose_response": fixed_n,
    }
    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / "v21_final_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("[DONE] Wrote:", out_path)


if __name__ == "__main__":
    main()