"""Read-only CEA Path C metadata extractor and open-set remediation benchmark.

Writes ONLY aggregate summaries (no raw genotypes, no individual ABC IDs) to:
  ./cea_review_export/path_c_diagnostic_report.md
  ./cea_review_export/path_c_diagnostic_report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parent
REDESIGN = REPO / "results"
PKG = REPO
CORE = REPO / "src/core"
for p in (REDESIGN, CORE):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))


def find_first(root: Path, rel_pattern: str) -> Path | None:
    for hit in root.rglob(rel_pattern):
        return hit
    return None


def get_host_specs() -> dict:
    specs = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "platform_processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "installed_ram_gib": round(psutil.virtual_memory().total / (1024**3), 2),
    }
    try:
        import llvmlite.binding as llvm
        specs["llvm_version"] = ".".join(map(str, llvm.llvm_version_info))
    except Exception as exc:
        specs["llvm_version"] = f"unavailable ({exc})"
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"],
                text=True, timeout=10,
            ).strip()
            specs["cpu_marketing_name"] = out
        except Exception:
            specs["cpu_marketing_name"] = "unavailable"
    env_path = PKG / "results/benchmark_environment.json"
    if env_path.exists():
        archived = json.loads(env_path.read_text(encoding="utf-8"))
        specs["matches_archived_cpu_id"] = (specs["platform_processor"] == archived.get("cpu"))
        specs["matches_archived_cpu_count"] = (specs["logical_cpus"] == archived.get("cpu_count"))
        specs["matches_archived_os"] = (specs["os"] == archived.get("platform"))
    return specs


def inspect_prepared_sizes(work_dir: Path | None) -> list[dict]:
    if not work_dir or not (work_dir / "blinded").is_dir():
        return []
    rows = []
    for pair in ("ABC_Mousavi", "ABC_Sadeghi", "BazvandExotic_Petersen"):
        folder = work_dir / "blinded" / f"{pair}_10000_primary_0"
        if not folder.is_dir():
            continue
        files = {f.name: f.stat().st_size for f in sorted(folder.iterdir()) if f.is_file()}
        total = sum(files.values())
        rows.append({
            "case": folder.name,
            "total_bytes": total,
            "total_mb_decimal": round(total / 1e6, 4),
            "files_bytes": files,
        })
    return rows


def inspect_marker_files(data_dir: Path | None, cache_dir: Path | None) -> list[dict]:
    targets = [
        ("ABC", "ABC/ABC_dataset.bim"),
        ("Bazvand_Iranian", "Bazvand/Bazvand-2024_Iranian.map"),
        ("Bazvand_Exotic", "Bazvand/Bazvand-2024_Exotic.map"),
        ("Cosgrove", "Cosgrove/AHSdataset.bim"),
        ("Mousavi", "Mousavi/Mousavi2023.bim"),
        ("Petersen", "Petersen/Peterson2013_02.bim"),
        ("Sadeghi", "Sadeghi/IR.paper.heredity.bim"),
    ]
    found = []
    if data_dir and data_dir.is_dir():
        for label, rel in targets:
            p = data_dir / rel
            if p.is_file():
                found.append((label, p))
        ym_maps = list((data_dir / "Yousefi-Mashouf").glob("*272724*.map")) if (data_dir / "Yousefi-Mashouf").is_dir() else []
        if ym_maps:
            found.append(("Yousefi-Mashouf", ym_maps[0]))
    if cache_dir and (cache_dir / "Turkmen_Deposit.ped").is_file():
        # Check only column count of first line, never export sample IDs or calls
        with (cache_dir / "Turkmen_Deposit.ped").open("rb") as fh:
            first = fh.readline().split()
        found.append(("Turkmen_Deposit_PED", ("cols_only", (len(first) - 6) // 2)))
    out = []
    for label, item in found:
        if isinstance(item, tuple):
            out.append({"release": label, "n_markers_from_ped": item[1]})
            continue
        df = pd.read_csv(item, sep=r"\s+", header=None, dtype=str, usecols=[0, 1, 3], names=["chr", "id", "pos"])
        c1 = pd.to_numeric(df.loc[df["chr"] == "1", "pos"], errors="coerce").dropna()
        prefixes = df["id"].str.extract(r"^([A-Za-z0-9]+[_.-])")[0].fillna("other").value_counts().head(5).to_dict()
        out.append({
            "release": label,
            "file": item.name,
            "rows": int(len(df)),
            "chr1_max_bp": int(c1.max()) if len(c1) else None,
            "build_hint_chr1": (
                "EquCab3-like (>185.84 Mb)" if len(c1) and c1.max() > 185_838_109
                else "EquCab2-like (<=185.84 Mb)" if len(c1) else "unknown"
            ),
            "sample_marker_ids": df["id"].head(5).tolist(),
            "top_id_prefixes": prefixes,
        })
    return out


def exact_hwe_ll(a: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact per-locus Hardy-Weinberg log-likelihood (including log(2) for hets) and RMS standardized distance."""
    called = (a >= 0).astype(np.float64)
    g0 = (a == 0).astype(np.float64)
    g1 = (a == 1).astype(np.float64)
    g2 = (a == 2).astype(np.float64)
    al = alpha.astype(np.float64)  # (3, L)
    count = np.maximum(1.0, called.sum(axis=1, keepdims=True))
    ll = (
        g0 @ (2.0 * np.log1p(-al)).T
        + g1 @ (np.log(2.0 * al * (1.0 - al))).T
        + g2 @ (2.0 * np.log(al)).T
    ) / count
    v = np.maximum(a, 0).astype(np.float64)
    mu = 2.0 * al
    var = np.maximum(2.0 * al * (1.0 - al), 0.1)
    sd = ((v * v) @ (1.0 / var).T - 2.0 * v @ (mu / var).T + called @ ((mu * mu) / var).T) / count
    dist = np.sqrt(np.maximum(0.0, sd))
    return ll, dist, called.sum(axis=1) / a.shape[1]


def class_norm_score(score_mat: np.ndarray, pred_cal: np.ndarray, y_cal: np.ndarray,
                     score_test: np.ndarray, pred_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Class-conditional (Mondrian) robust z-score (smaller=more target-like) and conformal p-value (larger=more target-like)."""
    n_test = len(pred_test)
    z_out = np.zeros(n_test, dtype=np.float64)
    p_out = np.zeros(n_test, dtype=np.float64)
    for c in range(score_mat.shape[1]):
        cal_u = score_mat[y_cal == c, c]
        med = float(np.median(cal_u))
        iqr = float(np.quantile(cal_u, 0.75) - np.quantile(cal_u, 0.25))
        scale = max(iqr, float(np.std(cal_u)) * 0.10, 1e-6)
        m = pred_test == c
        if m.any():
            vals = score_test[m, c]
            z_out[m] = (vals - med) / scale
            # Finite-sample conformal p-value: fraction of calibration class-c scores >= test score
            p_out[m] = (1.0 + (cal_u[None, :] >= vals[:, None]).sum(axis=1)) / (len(cal_u) + 1.0)
    return z_out, p_out


def eval_policy(y_test: np.ndarray, pred_test: np.ndarray, issued: np.ndarray,
                ood_higher_target: np.ndarray, pop_test: np.ndarray, targets: tuple[str, ...]) -> dict:
    known = y_test >= 0
    outside = y_test == -1
    row = {
        "known": int(known.sum()),
        "outside": int(outside.sum()),
        "forced_correct": int((known & (pred_test == y_test)).sum()),
        "known_correct": int((known & issued & (pred_test == y_test)).sum()),
        "known_wrong": int((known & issued & (pred_test != y_test)).sum()),
        "known_referred": int((known & ~issued).sum()),
        "outside_accepted": int((outside & issued).sum()),
        "KCI": round(float((known & issued & (pred_test == y_test)).sum() / known.sum()), 4),
        "FAR": round(float((outside & issued).sum() / outside.sum()), 4) if outside.any() else None,
        "AUROC_target_vs_outside": round(float(roc_auc_score(known, ood_higher_target)), 4) if outside.any() else None,
    }
    per_breed = {}
    for idx, name in enumerate(targets):
        m = y_test == idx
        if m.any():
            per_breed[name] = {
                "n": int(m.sum()),
                "forced_correct": int((m & (pred_test == idx)).sum()),
                "correct_issued": int((m & issued & (pred_test == idx)).sum()),
            }
    row["per_target_breed"] = per_breed
    # Subgroup AUROC if Kurdish is present
    kurd = (y_test == -1) & (pop_test == "Kurdish")
    if kurd.any():
        sub = {}
        for idx, name in enumerate(targets):
            m = y_test == idx
            if m.any():
                mask = m | kurd
                sub[f"{name}_vs_Kurdish_AUROC"] = round(float(roc_auc_score(m[mask], ood_higher_target[mask])), 4)
        row["kurdish_sub_auroc"] = sub
    return row


def run_openset_benchmark(cache_dir: Path) -> dict:
    from benchmark import Design, datasets
    from calibration import calibrate
    from compact_panels import eligible, genotype_scale, ld_filter, rank
    from sources import SOURCES, TARGETS

    SEED = 1907
    align = cache_dir / "private_alignment"
    meta = pd.read_csv(align / "records.csv")
    meta["comp"] = meta["component"]
    raw = np.load(align / "raw_matrix.npy", mmap_mode="r")
    keys = np.load(align / "raw_keys.npy")
    rev_path = cache_dir / "Audit/replicated_relative_reversals.csv"
    if rev_path.is_file():
        reversals = pd.read_csv(rev_path)
        keep = ~np.isin(keys, reversals.key)
        g, keys = (raw, keys) if keep.all() else (raw[:, keep], keys[keep])
    else:
        g = raw
    y = pd.Categorical(meta.target, categories=TARGETS).codes

    locked_roles = pd.read_csv(REDESIGN / "results/role_audit.csv")
    selected_tbl = pd.read_csv(REDESIGN / "results/selected_rule.csv").set_index("held_release")

    locked_cutoffs = []
    remediation_rows = []
    per_breed_diag = []
    kurdish_withheld_rows = []

    with threadpool_limits(1):
        for site in SOURCES:
            if site == "ABC":
                continue
            fit, tune, groups, cal, query, target, _ = datasets(meta, Design(f"file_{site}", "file", site, variant="primary"))
            # Verify exact fold identity against locked role_audit.csv
            q_sha = hashlib.sha256("\n".join(sorted(query.record)).encode()).hexdigest()
            exp_sha = locked_roles.loc[(locked_roles.held_release == site) & (locked_roles.role == "query"), "records_sha256"].iloc[0]
            if q_sha != exp_sha:
                raise RuntimeError(f"Fold SHA mismatch for {site}")

            f = fit.row.to_numpy()
            c = cal.row.to_numpy()
            q = query.row.to_numpy()
            rows = np.r_[c, q]
            cal_ix = np.arange(len(c))
            test_ix = np.arange(len(c), len(rows))
            y_fit, y_cal, y_test = y[f], y[c], y[q]
            pop_cal, pop_test = meta.population.to_numpy()[c], meta.population.to_numpy()[q]

            keep_m, freq, alpha = eligible(g[f], y_fit)
            pruned = ld_filter(g[f], keys, keep_m)
            rankings = rank(freq, pruned)

            # 1) Recover exact locked cutoffs for Fixed 192 RF and Selected policy
            sel = selected_tbl.loc[site]
            for label, selector, budget, model_name, ev in [
                ("fixed_192_RF", "In", 192, "RF", "confidence"),
                ("dev_selected", str(sel["selector"]), int(sel["SNPs"]), str(sel["model"]), str(sel["evidence"])),
            ]:
                if selector == "Random":
                    ordered = np.random.default_rng(SEED).permutation(pruned)
                elif selector == "Consensus":
                    first = rankings["In"]
                    stats = []
                    for rname in ("Delta", "FST", "In"):
                        order = rankings[rname]
                        so = np.argsort(order)
                        stats.append(so[np.searchsorted(order[so], first)])
                    ordered = first[np.argsort(np.max(stats, axis=0), kind="stable")]
                else:
                    ordered = rankings[selector]
                markers = ordered[:budget]
                ll_all, dist_all, call_all = exact_hwe_ll(g[np.ix_(rows, markers)], alpha[:, markers])
                # Note: models.two_evidences omitted log(2) in ll, but distance is identical
                if model_name == "Frequency":
                    from models import two_evidences
                    ll_orig, dist_orig, _ = two_evidences(g[np.ix_(rows, markers)], alpha[:, markers].astype(np.float32))
                    prob_all = softmax(32 * ll_orig, axis=1)
                else:
                    tr_x, ev_x = genotype_scale(g[np.ix_(f, markers)], [g[np.ix_(rows, markers)]])
                    rf = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", random_state=SEED, n_jobs=1).fit(tr_x, y_fit)
                    prob_all = rf.predict_proba(ev_x)
                    dist_orig = dist_all
                pred_all = prob_all.argmax(1)
                sc_mat = np.column_stack((dist_orig[np.arange(len(rows)), pred_all], 1.0 - prob_all.max(1)))
                dec = calibrate(sc_mat, ev, y[rows], cal_ix)
                locked_cutoffs.append({
                    "held_release": site, "policy": label, "selector": selector, "SNPs": budget,
                    "model": model_name, "evidence": ev,
                    "reference_limit": round(dec.reference_limit, 6),
                    "outside_limit": round(dec.outside_limit, 6),
                    "effective_cutoff": round(dec.cutoff, 6),
                })

            # 2) Remediation benchmark at 192 SNPs (In) and 500 SNPs (FST)
            for tag, selector, budget in [("In_192", "In", 192), ("FST_500", "FST", 500)]:
                markers = rankings[selector][:budget]
                raw_fit = g[np.ix_(f, markers)]
                raw_cal = g[np.ix_(c, markers)]
                raw_test = g[np.ix_(q, markers)]
                tr_x, cal_x, test_x = genotype_scale(raw_fit, [raw_cal, raw_test])
                ll_cal, dist_cal, call_cal = exact_hwe_ll(raw_cal, alpha[:, markers])
                ll_test, dist_test, call_test = exact_hwe_ll(raw_test, alpha[:, markers])
                qc_ok = call_test >= 0.85

                # Models
                rf_unw = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", random_state=SEED, n_jobs=1).fit(tr_x, y_fit)
                rf_bal = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=SEED, n_jobs=1).fit(tr_x, y_fit)
                ridge_bal = LogisticRegression(C=2.0, class_weight="balanced", max_iter=500, random_state=SEED).fit(tr_x, y_fit)

                p_unw_c, p_unw_t = rf_unw.predict_proba(cal_x), rf_unw.predict_proba(test_x)
                p_bal_c, p_bal_t = rf_bal.predict_proba(cal_x), rf_bal.predict_proba(test_x)
                p_rdg_c, p_rdg_t = ridge_bal.predict_proba(cal_x), ridge_bal.predict_proba(test_x)

                # Per-breed diagnostic table for FST_500 (including Yousefi-Mashouf!)
                if tag == "FST_500":
                    for pop_name in sorted(pd.unique(pop_test)):
                        pm = pop_test == pop_name
                        if pm.sum() < 5 and site == "Petersen":
                            continue
                        if site == "Petersen" and pop_name not in ("Arabian", "Thoroughbred", "Akhal-Teke", "Caspian", "Mongolian", "Tuva"):
                            continue
                        het_rate = float(np.mean(raw_test[pm] == 1) / np.maximum(1e-9, np.mean(raw_test[pm] >= 0)))
                        per_breed_diag.append({
                            "held_release": site, "population": pop_name, "n": int(pm.sum()),
                            "mean_call_rate": round(float(call_test[pm].mean()), 5),
                            "mean_het_rate": round(het_rate, 4),
                            "unw_RF_maxP_med": round(float(np.median(p_unw_t[pm].max(1))), 4),
                            "bal_RF_maxP_med": round(float(np.median(p_bal_t[pm].max(1))), 4),
                            "bal_Ridge_maxP_med": round(float(np.median(p_rdg_t[pm].max(1))), 4),
                            "min_dist_med": round(float(np.median(dist_test[pm].min(1))), 4),
                            "max_HWE_LL_med": round(float(np.median(ll_test[pm].max(1))), 4),
                        })

                # Method 1: Baseline Unweighted RF + Pooled Calibration (target + outside)
                pred_c1, pred_t1 = p_unw_c.argmax(1), p_unw_t.argmax(1)
                s_all1 = np.column_stack((np.zeros(len(rows)), 1.0 - np.r_[p_unw_c.max(1), p_unw_t.max(1)]))
                dec1 = calibrate(s_all1, "confidence", y[rows], cal_ix)
                iss1 = dec1.apply(test_ix, np.r_[call_cal, call_test])
                remediation_rows.append({"held_release": site, "panel": tag, "method": "1_UnweightedRF_Pooled",
                                         **eval_policy(y_test, pred_t1, iss1, p_unw_t.max(1), pop_test, TARGETS)})

                # Method 2: Balanced RF + Pooled Calibration (target + outside)
                pred_c2, pred_t2 = p_bal_c.argmax(1), p_bal_t.argmax(1)
                s_all2 = np.column_stack((np.zeros(len(rows)), 1.0 - np.r_[p_bal_c.max(1), p_bal_t.max(1)]))
                dec2 = calibrate(s_all2, "confidence", y[rows], cal_ix)
                iss2 = dec2.apply(test_ix, np.r_[call_cal, call_test])
                remediation_rows.append({"held_release": site, "panel": tag, "method": "2_BalancedRF_Pooled",
                                         **eval_policy(y_test, pred_t2, iss2, p_bal_t.max(1), pop_test, TARGETS)})

                # Method 3: Balanced RF + Mondrian Conformal (Target-Only, alpha=0.05 and alpha=0.10, plus outside-guarded)
                z_rf_c, _ = class_norm_score(1.0 - p_bal_c, pred_c2, y_cal, 1.0 - p_bal_c, pred_c2)
                z_rf_t, pv_rf_t = class_norm_score(1.0 - p_bal_c, pred_c2, y_cal, 1.0 - p_bal_t, pred_t2)
                remediation_rows.append({"held_release": site, "panel": tag, "method": "3a_BalancedRF_Mondrian_TargetOnly_a05",
                                         **eval_policy(y_test, pred_t2, (pv_rf_t > 0.05) & qc_ok, -z_rf_t, pop_test, TARGETS)})
                remediation_rows.append({"held_release": site, "panel": tag, "method": "3b_BalancedRF_Mondrian_TargetOnly_a10",
                                         **eval_policy(y_test, pred_t2, (pv_rf_t > 0.10) & qc_ok, -z_rf_t, pop_test, TARGETS)})
                # Outside-guarded Mondrian (5th pct of calibration outside z_rf_c)
                out_z_rf = z_rf_c[y_cal == -1]
                t_o_rf = float(np.partition(out_z_rf, int(0.05 * len(out_z_rf)))[int(0.05 * len(out_z_rf))])
                remediation_rows.append({"held_release": site, "panel": tag, "method": "3c_BalancedRF_Mondrian_OutGuard",
                                         **eval_policy(y_test, pred_t2, (pv_rf_t > 0.05) & (z_rf_t < t_o_rf) & qc_ok, -z_rf_t, pop_test, TARGETS)})

                # Method 4: Balanced Ridge + Mondrian Conformal (Target-Only a=0.10 & OutGuard)
                pred_c4, pred_t4 = p_rdg_c.argmax(1), p_rdg_t.argmax(1)
                z_rdg_c, _ = class_norm_score(1.0 - p_rdg_c, pred_c4, y_cal, 1.0 - p_rdg_c, pred_c4)
                z_rdg_t, pv_rdg_t = class_norm_score(1.0 - p_rdg_c, pred_c4, y_cal, 1.0 - p_rdg_t, pred_t4)
                out_z_rdg = z_rdg_c[y_cal == -1]
                t_o_rdg = float(np.partition(out_z_rdg, int(0.05 * len(out_z_rdg)))[int(0.05 * len(out_z_rdg))])
                remediation_rows.append({"held_release": site, "panel": tag, "method": "4a_BalancedRidge_Mondrian_TargetOnly_a10",
                                         **eval_policy(y_test, pred_t4, (pv_rdg_t > 0.10) & qc_ok, -z_rdg_t, pop_test, TARGETS)})
                remediation_rows.append({"held_release": site, "panel": tag, "method": "4b_BalancedRidge_Mondrian_OutGuard",
                                         **eval_policy(y_test, pred_t4, (pv_rdg_t > 0.05) & (z_rdg_t < t_o_rdg) & qc_ok, -z_rdg_t, pop_test, TARGETS)})

                # Method 5: Exact HWE Log-Likelihood (Paetkau-style) + Target-Only Mondrian Conformal
                pred_c5, pred_t5 = ll_cal.argmax(1), ll_test.argmax(1)
                z_ll_c, _ = class_norm_score(-ll_cal, pred_c5, y_cal, -ll_cal, pred_c5)
                z_ll_t, pv_ll_t = class_norm_score(-ll_cal, pred_c5, y_cal, -ll_test, pred_t5)
                out_z_ll = z_ll_c[y_cal == -1]
                t_o_ll = float(np.partition(out_z_ll, int(0.05 * len(out_z_ll)))[int(0.05 * len(out_z_ll))])
                remediation_rows.append({"held_release": site, "panel": tag, "method": "5a_ExactHWE_LL_Mondrian_TargetOnly_a10",
                                         **eval_policy(y_test, pred_t5, (pv_ll_t > 0.10) & qc_ok, -z_ll_t, pop_test, TARGETS)})
                remediation_rows.append({"held_release": site, "panel": tag, "method": "5b_ExactHWE_LL_Mondrian_OutGuard",
                                         **eval_policy(y_test, pred_t5, (pv_ll_t > 0.05) & (z_ll_t < t_o_ll) & qc_ok, -z_ll_t, pop_test, TARGETS)})

                # Method 6: Hybrid (Balanced RF class + Max(Mondrian RF z, Mondrian HWE-LL z))
                z_hyb_c = np.maximum(z_rf_c, class_norm_score(-ll_cal, pred_c2, y_cal, -ll_cal, pred_c2)[0])
                z_hyb_t_ll, pv_hyb_ll = class_norm_score(-ll_cal, pred_c2, y_cal, -ll_test, pred_t2)
                z_hyb_t = np.maximum(z_rf_t, z_hyb_t_ll)
                out_z_hyb = z_hyb_c[y_cal == -1]
                t_o_hyb = float(np.partition(out_z_hyb, int(0.05 * len(out_z_hyb)))[int(0.05 * len(out_z_hyb))])
                remediation_rows.append({"held_release": site, "panel": tag, "method": "6a_Hybrid_BalRF_HWE_TargetOnly_a10",
                                         **eval_policy(y_test, pred_t2, (pv_rf_t > 0.10) & (pv_hyb_ll > 0.10) & qc_ok, -z_hyb_t, pop_test, TARGETS)})
                remediation_rows.append({"held_release": site, "panel": tag, "method": "6b_Hybrid_BalRF_HWE_OutGuard",
                                         **eval_policy(y_test, pred_t2, (pv_rf_t > 0.05) & (pv_hyb_ll > 0.05) & (z_hyb_t < t_o_hyb) & qc_ok, -z_hyb_t, pop_test, TARGETS)})

                # Kurdish-withheld stress test (Bazvand & Yousefi-Mashouf at In_192)
                if tag == "In_192" and site in ("Bazvand", "Yousefi-Mashouf"):
                    no_kurd = (y_cal == -1) & (pop_cal != "Kurdish")
                    t_o_hyb_nk = float(np.partition(z_hyb_c[no_kurd], int(0.05 * no_kurd.sum()))[int(0.05 * no_kurd.sum())])
                    kurd_mask = (y_test == -1) & (pop_test == "Kurdish")
                    iss_base_nk = calibrate(s_all1, "confidence", y[rows], cal_ix[(y_cal >= 0) | no_kurd]).apply(test_ix, np.r_[call_cal, call_test])
                    iss_hyb_nk = (pv_rf_t > 0.05) & (pv_hyb_ll > 0.05) & (z_hyb_t < t_o_hyb_nk) & qc_ok
                    iss_hyb_to = (pv_rf_t > 0.10) & (pv_hyb_ll > 0.10) & qc_ok
                    kurdish_withheld_rows.append({
                        "held_release": site, "kurdish_n": int(kurd_mask.sum()),
                        "baseline_unwRF_kurdish_accepted_noKurdCal": int((kurd_mask & iss_base_nk).sum()),
                        "hybrid_outguard_kurdish_accepted_noKurdCal": int((kurd_mask & iss_hyb_nk).sum()),
                        "hybrid_targetonly_kurdish_accepted": int((kurd_mask & iss_hyb_to).sum()),
                        "hybrid_targetonly_KCI": round(float(((y_test >= 0) & iss_hyb_to & (pred_t2 == y_test)).sum() / (y_test >= 0).sum()), 4),
                    })

    return {
        "locked_cutoffs": locked_cutoffs,
        "per_breed_diag_FST500": per_breed_diag,
        "remediation_benchmark": remediation_rows,
        "kurdish_withheld_check": kurdish_withheld_rows,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=None, help="Directory containing private_alignment/records.csv")
    ap.add_argument("--data", type=Path, default=None, help="Directory containing ABC/ABC_dataset.bim")
    ap.add_argument("--work", type=Path, default=None, help="Benchmark work dir containing blinded/")
    args = ap.parse_args()

    cache_dir = args.cache
    if cache_dir is None:
        hit = find_first(REPO, "private_alignment/records.csv")
        cache_dir = hit.parent.parent if hit else None
    data_dir = args.data
    if data_dir is None:
        hit = find_first(REPO, "ABC_dataset.bim")
        data_dir = hit.parent.parent if hit else None
    work_dir = args.work
    if work_dir is None:
        hit = find_first(REPO, "ABC_Mousavi_10000_primary_0")
        work_dir = hit.parent.parent if hit else None

    report = {
        "paths_resolved": {
            "cache_dir": str(cache_dir) if cache_dir else "NOT FOUND",
            "data_dir": str(data_dir) if data_dir else "NOT FOUND",
            "work_dir": str(work_dir) if work_dir else "NOT FOUND",
        },
        "host_specs": get_host_specs(),
        "prepared_table1_sizes": inspect_prepared_sizes(work_dir),
        "marker_file_inspection": inspect_marker_files(data_dir, cache_dir),
    }
    if cache_dir and (cache_dir / "private_alignment/records.csv").is_file():
        report["openset_audit"] = run_openset_benchmark(cache_dir)
    else:
        report["openset_audit"] = "SKIPPED (cache_dir not found; rerun with --cache <path>)"

    out_dir = REPO / "cea_review_export"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "path_c_diagnostic_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Also write a compact Markdown summary
    lines = ["# CEA Path C Diagnostic & Remediation Report\n",
             "## 1. Host Specs & Paths\n", "```json\n" + json.dumps(report["host_specs"], indent=2) + "\n```\n",
             "```json\n" + json.dumps(report["paths_resolved"], indent=2) + "\n```\n",
             "## 2. Prepared Table 1 Input Sizes\n", "```json\n" + json.dumps(report["prepared_table1_sizes"], indent=2) + "\n```\n",
             "## 3. Marker File Inspection (Platform & Build Hints)\n", "```json\n" + json.dumps(report["marker_file_inspection"], indent=2) + "\n```\n"]
    if isinstance(report["openset_audit"], dict):
        oa = report["openset_audit"]
        lines.append("## 4. Locked Table 4 Cutoffs\n")
        lines.append(pd.DataFrame(oa["locked_cutoffs"]).to_markdown(index=False) + "\n")
        lines.append("\n## 5. Per-Breed Diagnostics (FST 500)\n")
        lines.append(pd.DataFrame(oa["per_breed_diag_FST500"]).to_markdown(index=False) + "\n")
        lines.append("\n## 6. Path C Open-Set Remediation Benchmark\n")
        rem = pd.DataFrame(oa["remediation_benchmark"])
        compact_cols = ["held_release", "panel", "method", "known_correct", "known", "KCI", "outside_accepted", "outside", "FAR", "AUROC_target_vs_outside", "per_target_breed", "kurdish_sub_auroc"]
        lines.append(rem[[c for c in compact_cols if c in rem.columns]].to_markdown(index=False) + "\n")
        lines.append("\n## 7. Kurdish-Withheld Stress Test\n")
        lines.append(pd.DataFrame(oa["kurdish_withheld_check"]).to_markdown(index=False) + "\n")
    (out_dir / "path_c_diagnostic_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("DONE! Wrote:", out_dir / "path_c_diagnostic_report.md")


if __name__ == "__main__":
    main()