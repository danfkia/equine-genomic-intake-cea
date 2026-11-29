r"""Quick (~10 s) read-only verification script for v2.1.1 final polish:
1. Reads rejection/locked_actions.csv to verify all 12 Table 5 worst-outside-population FAR values.
2. Computes kinship-cluster bootstrap 95% CIs for selective risk (error_among_issued) across all
   42 six-release staged ablation rows (closing Reviewer 1's CI audit).
3. Runs Arm 3b (outside-guarded unweighted 500-FST RF) on the exact same 10 kinship-cleaned
   70/30 splits for ABC's 214 NTB horses (closing Reviewer 2's NTB comparator audit).

Exports ONLY non-sensitive aggregate JSON to cea_review_export/v211_extra_checks.json.

Run from D:\PhD\Horse\main_Horse:
    python cea_v211_quick_checks.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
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
from compact_panels import eligible, genotype_scale, ld_filter, rank
from identity import evenly_spaced, genotype_products
from sources import SOURCES, TARGETS
from sklearn.covariance import LedoitWolf

SEED = 1907


def cluster_boot_selective_ci(components: np.ndarray, issued_mask: np.ndarray,
                              err_mask: np.ndarray, n_boot: int = 1000, seed: int = 2026) -> list[float] | None:
    """Kinship-cluster bootstrap 95% CI for selective risk = sum(err) / sum(issued)."""
    if int(issued_mask.sum()) == 0:
        return None
    _, inv = np.unique(components, return_inverse=True)
    n_c = int(inv.max()) + 1
    if n_c < 3:
        return None
    iss_c = np.bincount(inv, weights=issued_mask.astype(np.float64), minlength=n_c)
    err_c = np.bincount(inv, weights=err_mask.astype(np.float64), minlength=n_c)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n_c, np.full(n_c, 1.0 / n_c), size=n_boot)
    den = w @ iss_c
    num = w @ err_c
    valid = den > 0
    if not np.any(valid):
        return None
    rates = num[valid] / den[valid]
    lo, hi = np.quantile(rates, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def fit_mahalanobis(tr_x: np.ndarray, y_fit: np.ndarray, cal_x: np.ndarray, test_x: np.ndarray):
    means = np.stack([tr_x[y_fit == k].mean(axis=0) for k in range(3)])
    centered = np.vstack([tr_x[y_fit == k] - means[k] for k in range(3)])
    prec = LedoitWolf().fit(centered).precision_
    m_cal = np.column_stack([np.sqrt(np.einsum("ij,jk,ik->i", cal_x - means[k], prec, cal_x - means[k])) for k in range(3)])
    m_tst = np.column_stack([np.sqrt(np.einsum("ij,jk,ik->i", test_x - means[k], prec, test_x - means[k])) for k in range(3)])
    return m_cal, m_tst


def mondrian_sets(score_cal: np.ndarray, y_cal: np.ndarray, score_test: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    inc = np.zeros((score_test.shape[0], score_cal.shape[1]), dtype=bool)
    for k in range(score_cal.shape[1]):
        u = score_cal[y_cal == k, k]
        pvals = (1.0 + (u[None, :] >= score_test[:, k][:, None]).sum(axis=1)) / (len(u) + 1.0)
        inc[:, k] = pvals > alpha
    return inc


def audit_table5_locked_actions() -> dict:
    p = REDESIGN / "rejection/locked_actions.csv"
    with p.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return {"columns": fieldnames, "rows": rows}


def run_selective_cluster_cis(meta: pd.DataFrame, g: np.ndarray, keys: np.ndarray, y: np.ndarray) -> list[dict]:
    elig_meta = meta[meta["analysis_status"].eq("included")].copy()
    out = []
    for site in SOURCES:
        if site == "ABC":
            continue
        fit, _, _, cal, query, _, _ = datasets(meta, Design(f"file_{site}", "file", site, variant="primary"))
        q_df = query.copy()
        q, f, c = q_df["row"].to_numpy(), fit["row"].to_numpy(), cal["row"].to_numpy()
        y_q, y_f, y_c = y[q], y[f], y[c]
        comp_q = q_df["component"].to_numpy()
        known, outside = y_q >= 0, y_q == -1

        def rec(arm: str, pred: np.ndarray, issued: np.ndarray):
            err_mask = (known & issued & (pred != y_q)) | (outside & issued)
            out.append({
                "held_release": site,
                "arm": arm,
                "issued": int(issued.sum()),
                "errors": int(err_mask.sum()),
                "error_among_issued_cluster_ci95": cluster_boot_selective_ci(comp_q, issued, err_mask),
            })

        # Arm 1: Monolithic closed
        q_iids = set(q_df["iid"])
        mf = elig_meta[(~elig_meta["source"].eq(site)) & (~elig_meta["iid"].isin(q_iids)) & (elig_meta["target"].isin(TARGETS))]["row"].to_numpy()
        km, fm, _ = eligible(g[mf], y[mf])
        snps_m192 = rank(fm, ld_filter(g[mf], keys, km))["In"][:192]
        tr_m, q_m = genotype_scale(g[np.ix_(mf, snps_m192)], [g[np.ix_(q, snps_m192)]])
        rf_m = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", random_state=SEED, n_jobs=1).fit(tr_m, y[mf])
        rec("1_Monolithic_closed_192In", rf_m.predict_proba(q_m).argmax(1), np.ones(len(q), bool))

        # Arms 2 & 3a: 192-In dedup
        kd, fd, _ = eligible(g[f], y_f)
        pd_ld = ld_filter(g[f], keys, kd)
        snps_d192 = rank(fd, pd_ld)["In"][:192]
        snps_d500 = rank(fd, pd_ld)["FST"][:500]
        tr_192, cal_192, q_192 = genotype_scale(g[np.ix_(f, snps_d192)], [g[np.ix_(c, snps_d192)], g[np.ix_(q, snps_d192)]])
        qc_192 = (g[np.ix_(q, snps_d192)] >= 0).mean(axis=1) >= 0.85
        rf_192 = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", random_state=SEED, n_jobs=1).fit(tr_192, y_f)
        p192_c, p192_q = rf_192.predict_proba(cal_192), rf_192.predict_proba(q_192)
        rec("2_Dedup_closed_192In", p192_q.argmax(1), np.ones(len(q), bool))
        sc_c, sc_q = 1 - p192_c.max(1), 1 - p192_q.max(1)
        tt = float(np.partition(sc_c[y_c >= 0], int(np.ceil(0.95 * (y_c >= 0).sum())) - 1)[int(np.ceil(0.95 * (y_c >= 0).sum())) - 1])
        to = float(np.partition(sc_c[y_c == -1], int(0.05 * (y_c == -1).sum()))[int(0.05 * (y_c == -1).sum())])
        rec("3a_Guarded_unweighted_192In", p192_q.argmax(1), (sc_q <= tt) & (sc_q < to) & qc_192)

        # Arms 3b, 4, 5: 500-FST
        raw_f, raw_c, raw_q = g[np.ix_(f, snps_d500)], g[np.ix_(c, snps_d500)], g[np.ix_(q, snps_d500)]
        tr_5, cal_5, q_5 = genotype_scale(raw_f, [raw_c, raw_q])
        qc_5 = (raw_q >= 0).mean(axis=1) >= 0.85
        rf_u = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", random_state=SEED, n_jobs=1).fit(tr_5, y_f)
        rf_w = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=SEED, n_jobs=1).fit(tr_5, y_f)
        for arm_name, rf_obj in [("3b_Guarded_unweighted_500FST", rf_u), ("4_Guarded_weighted_500FST", rf_w)]:
            pc, pq = rf_obj.predict_proba(cal_5), rf_obj.predict_proba(q_5)
            scc, scq = 1 - pc.max(1), 1 - pq.max(1)
            tt = float(np.partition(scc[y_c >= 0], int(np.ceil(0.95 * (y_c >= 0).sum())) - 1)[int(np.ceil(0.95 * (y_c >= 0).sum())) - 1])
            to = float(np.partition(scc[y_c == -1], int(0.05 * (y_c == -1).sum()))[int(0.05 * (y_c == -1).sum())])
            rec(arm_name, pq.argmax(1), (scq <= tt) & (scq < to) & qc_5)

        mc, mq = fit_mahalanobis(tr_5, y_f, cal_5, q_5)
        inc_m = mondrian_sets(mc, y_c, mq, alpha=0.10)
        inc_m[~qc_5, :] = False
        rec("5_Mahalanobis_Mondrian_a10", inc_m.argmax(1), inc_m.sum(axis=1) == 1)
        rec("6_Refer_all_baseline", np.zeros(len(q), int), np.zeros(len(q), bool))
    return out


def run_arm3b_on_ntb_splits(meta: pd.DataFrame, g: np.ndarray, keys: np.ndarray, y: np.ndarray,
                            g_model: np.ndarray, k_model: np.ndarray) -> dict:
    elig_meta = meta[meta["analysis_status"].eq("included")].copy()
    abc_undoc = meta[(meta["source"] == "ABC") & (meta["analysis_status"] == "undocumented_breed")].copy()
    u_rows = abc_undoc["row"].to_numpy()
    e_rows = elig_meta["row"].to_numpy()

    pick = evenly_spaced(k_model)
    all_idx = np.concatenate([u_rows, e_rows])
    m = g_model[np.ix_(all_idx, pick)]
    c, nh, hh, opp = genotype_products(m, True)
    denom = np.minimum(nh, nh.T)
    ss = np.full_like(c, -1.0)
    np.divide(nh + nh.T - 2 * hh + 4 * opp, 4 * denom, where=(denom > 0) & (c >= 1000), out=ss)
    phi = np.where((c >= 1000) & (denom > 0), 0.5 - ss, -np.inf)
    phi_u_e = phi[:len(u_rows), len(u_rows):]
    rel_elig_comps = set(elig_meta.iloc[np.flatnonzero((phi_u_e >= 0.0884).any(axis=0))]["component"])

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
        u_snps = rank(fu, ld_filter(g[p_fit], keys, ku))["FST"][:500]
        raw_uf, raw_uc, raw_ut = g[np.ix_(p_fit, u_snps)], g[np.ix_(p_cal, u_snps)], g[np.ix_(u_rows, u_snps)]
        tr_u, cal_u, tst_u = genotype_scale(raw_uf, [raw_uc, raw_ut])
        u_qc = (raw_ut >= 0).mean(axis=1) >= 0.85

        # Arm 3b: Outside-guarded UNWEIGHTED 500-FST RF
        rf_u = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt",
                                      random_state=SEED + rep, n_jobs=1).fit(tr_u, y[p_fit])
        pc, pt = rf_u.predict_proba(cal_u), rf_u.predict_proba(tst_u)
        pred = pt.argmax(1)
        scc, sct = 1 - pc.max(1), 1 - pt.max(1)
        tt = float(np.partition(scc[y[p_cal] >= 0], int(np.ceil(0.95 * (y[p_cal] >= 0).sum())) - 1)[int(np.ceil(0.95 * (y[p_cal] >= 0).sum())) - 1])
        to = float(np.partition(scc[y[p_cal] == -1], int(0.05 * (y[p_cal] == -1).sum()))[int(0.05 * (y[p_cal] == -1).sum())])
        iss = (sct <= tt) & (sct < to) & u_qc
        rep_rows.append({
            "rep": rep, "fit_n": int(len(p_fit)), "cal_target_n": int((y[p_cal] >= 0).sum()),
            "urf_argmax_arab": int((pred == 0).sum()), "urf_argmax_tb": int((pred == 1).sum()), "urf_argmax_turk": int((pred == 2).sum()),
            "urf_guarded_issued": int(iss.sum()), "urf_guarded_referred": int((~iss).sum()),
            "urf_guarded_issued_tb": int((iss & (pred == 1)).sum()), "urf_guarded_issued_turk": int((iss & (pred == 2)).sum()),
        })
    df = pd.DataFrame(rep_rows)
    summary = {col: {"median": round(float(df[col].median()), 1), "min": int(df[col].min()), "max": int(df[col].max())}
               for col in df.columns if col != "rep"}
    return {"summary": summary, "reps": rep_rows}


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
        print("[1/3] Auditing Table 5 locked_actions.csv...", flush=True)
        t5 = audit_table5_locked_actions()
        print("[2/3] Computing kinship-cluster bootstrap 95% CIs for selective risk (42 rows)...", flush=True)
        sel_cis = run_selective_cluster_cis(meta, g, keys, y)
        print("[3/3] Running Arm 3b (guarded unweighted 500-FST RF) on 10 ABC NTB splits...", flush=True)
        ntb_3b = run_arm3b_on_ntb_splits(meta, g, keys, y, g_model, k_model)

    out = {"table5_locked_actions": t5, "selective_risk_cluster_cis": sel_cis, "abc_ntb_arm3b_10splits": ntb_3b}
    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / "v211_extra_checks.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("[DONE] Wrote:", out_path)


if __name__ == "__main__":
    main()
