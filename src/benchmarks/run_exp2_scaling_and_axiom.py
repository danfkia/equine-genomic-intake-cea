"""Read-only Experiment Block 2 for CEA revision (Layer 1 & Layer 2 hardening):
1. Native-scale runtime & recall scaling (4K, 10K, 18.5K, 34K, 60K SNPs):
   Packed exact (pruned), Unpruned packed, Dense exhaustive, BLAS Pearson-correlation
   baseline, and Missingness-tolerant LSH/multi-fingerprint recall-runtime sweep,
   reporting BOTH warm in-process and full subprocess CLI timings.
2. Fixed V-gate ablation: compares original max(10, ceil(0.75*V)) vs. clean proportional
   ceil(0.75*V) across F in {10, 14, 18, 22, 30} and V in {10, 15} under primary & severe damage.
3. Anchor-MAF marker dropout analysis: explains WHY In-selected 192-SNP panel loci drop out
   during marker reconciliation compared to background SNPs.
4. External Gmel et al. (2026) Axiom matrix: all-pairs (325 pairs = 13 expected duplicates vs.
   312 non-duplicates) threshold-free AUROC, separation gap, and calibrated parity thresholds
   before and after the published unreliable-probe mask.

Exports ONLY aggregate summaries (no raw genotypes, no individual IDs).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parent
REDESIGN = REPO / "results"
PKG = REPO
CODE = REPO / "src/layer1"
CORE = REPO / "src/core"
VENDOR = REPO / "src/layer1"
CACHE = REPO / "private_cache"  # requires approved local cache
OUT_DIR = REPO / "cea_review_export"

for p in (CODE, CORE, VENDOR, REDESIGN):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmark import Design, datasets
from compact_panels import eligible, ld_filter, rank
from identity import genotype_products
from packed_match import packed_search
import recovery
from sources import TARGETS

SEED = 1907


def verify_links(val_a: np.ndarray, val_b: np.ndarray, i: np.ndarray, j: np.ndarray,
                 rev: np.ndarray, use_floor10: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(i) == 0:
        return i, j, rev
    joint, same, opp = recovery.agreements(val_a, val_b, i, j)
    min_j = max(10, int(np.ceil(0.75 * len(val_a)))) if use_floor10 else int(np.ceil(0.75 * len(val_a)))
    keep = (joint >= min_j) & (np.where(rev, opp, same) >= 0.985 * joint)
    return i[keep], j[keep], rev[keep]


def blas_corr_search(fit_a: np.ndarray, fit_b: np.ndarray, val_a: np.ndarray, val_b: np.ndarray,
                     top_k: int = 8, use_floor10: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Fast BLAS-GEMM standardized Pearson-correlation baseline with exact orientation rescoring."""
    def norm_mat(m: np.ndarray) -> np.ndarray:
        called = m >= 0
        mean = np.maximum(m, 0).sum(axis=0) / np.maximum(1, called.sum(axis=0))
        x = np.where(called, m, mean).astype(np.float32)
        x -= x.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(x, axis=0, keepdims=True)
        return np.divide(x, np.maximum(norms, 1e-8), dtype=np.float32)

    za, zb = norm_mat(fit_a), norm_mat(fit_b)
    n_l, n_r = za.shape[1], zb.shape[1]
    k = min(top_k, n_r)
    blocks = []
    # Process in chunks to keep memory bounded even at 60K x 60K
    step = 2048
    for lo in range(0, n_l, step):
        hi = min(n_l, lo + step)
        corr = np.abs(za[:, lo:hi].T @ zb)
        idx = np.argpartition(corr, -k, axis=1)[:, -k:]
        ii = np.repeat(np.arange(lo, hi, dtype=np.int64), k)
        blocks.append(np.column_stack((ii, idx.ravel().astype(np.int64))))
    pairs = np.vstack(blocks)
    i, j, rev, score = recovery.keep_concordant(fit_a, fit_b, pairs)
    ok = recovery.dual_unique(i, j, score, n_l, n_r)
    i, j, rev = i[ok], j[ok], rev[ok]
    i, j, rev = verify_links(val_a, val_b, i, j, rev, use_floor10=use_floor10)
    return i, j, rev, int(len(pairs))


def lsh_multi_search(fit_a: np.ndarray, fit_b: np.ndarray, val_a: np.ndarray, val_b: np.ndarray,
                     width: int, n_tables: int, min_hits: int = 2, seed: int = 7291,
                     use_floor10: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Orientation-invariant multi-fingerprint LSH with configurable width and table count."""
    rng = np.random.default_rng(seed)
    n_l, n_r = fit_a.shape[1], fit_b.shape[1]
    t_l = np.ones(n_l, dtype=int)
    t_r = np.ones(n_r, dtype=int)
    packs = []
    for _ in range(n_tables):
        sample = rng.choice(len(fit_a), width, replace=False)
        packs.append(recovery.candidate_join(
            recovery.invariant_fingerprints(fit_a[sample], t_l, width),
            recovery.invariant_fingerprints(fit_b[sample], t_r, width),
            2,
        ))
    packed = np.concatenate(packs, axis=0) if packs else np.empty((0, 2), dtype=np.int64)
    if len(packed) == 0:
        return np.array([], int), np.array([], int), np.array([], bool), 0
    codes = packed[:, 0] * n_r + packed[:, 1]
    keys, counts = np.unique(codes, return_counts=True)
    keys = keys[counts >= min_hits]
    if len(keys) == 0:
        return np.array([], int), np.array([], int), np.array([], bool), 0
    pairs = np.column_stack((keys // n_r, keys % n_r))
    i, j, rev, score = recovery.keep_concordant(fit_a, fit_b, pairs)
    ok = recovery.dual_unique(i, j, score, n_l, n_r)
    i, j, rev = i[ok], j[ok], rev[ok]
    i, j, rev = verify_links(val_a, val_b, i, j, rev, use_floor10=use_floor10)
    return i, j, rev, int(len(pairs))


def make_challenge_matrices(g_left: np.ndarray, g_right: np.ndarray, size: int,
                            missing: float, error: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct realistic shuffled/reversed anchor matrices at arbitrary column scale (4K..60K)."""
    rng = np.random.default_rng(seed)
    n_avail = g_left.shape[1]
    n_shared = int(round(0.95 * size))
    n_extra = size - n_shared

    if size <= n_avail:
        cols = rng.choice(n_avail, size, replace=False)
        a = g_left[:, cols].copy()
        b_shared = g_right[:, cols[:n_shared]].copy()
        extra_pool = np.setdiff1d(np.arange(n_avail), cols)
        if len(extra_pool) >= n_extra:
            b_extra = g_right[:, rng.choice(extra_pool, n_extra, replace=False)].copy()
        else:
            b_extra = g_right[:, rng.choice(n_avail, n_extra, replace=True)].copy()
            # Permute rows within extra cols to guarantee non-matching distractors
            for col in range(b_extra.shape[1]):
                b_extra[:, col] = b_extra[rng.permutation(len(b_extra)), col]
    else:
        # Tile real columns with independent within-row-pair preservation for shared loci
        # and row-permuted distractors for non-shared loci, preserving real MAF & missingness
        blocks_a, blocks_b = [], []
        rem, b_idx = n_shared, 0
        while rem > 0:
            take = min(rem, n_avail)
            idx_s = rng.choice(n_avail, take, replace=False)
            aa, bb = g_left[:, idx_s].copy(), g_right[:, idx_s].copy()
            if b_idx > 0:
                rp = rng.permutation(len(aa))
                aa, bb = aa[rp], bb[rp]
            blocks_a.append(aa); blocks_b.append(bb)
            rem -= take; b_idx += 1
        a_s, b_s = np.hstack(blocks_a), np.hstack(blocks_b)
        idx_ea = rng.choice(n_avail, n_extra, replace=True)
        idx_eb = rng.choice(n_avail, n_extra, replace=True)
        a_e = g_left[:, idx_ea].copy()
        b_e = g_right[:, idx_eb].copy()
        for col in range(n_extra):
            b_e[:, col] = b_e[rng.permutation(len(b_e)), col]
        a = np.hstack([a_s, a_e])
        b_shared, b_extra = b_s, b_e

    b = np.hstack([b_shared, b_extra])
    # Shuffle b columns & randomly reverse 50% of loci
    perm_b = rng.permutation(size)
    b = b[:, perm_b]
    rev_truth = rng.random(size) < 0.5
    b = np.where((b >= 0) & rev_truth, 2 - b, b).astype(np.int8)

    # Apply missingness and dosage error to b
    if missing > 0:
        b[rng.random(b.shape) < missing] = -1
    if error > 0:
        wrong = (b >= 0) & (rng.random(b.shape) < error)
        b[wrong] = (b[wrong] + rng.integers(1, 3, int(wrong.sum()), dtype=np.int8)) % 3

    # Ground truth: left index i in [0, n_shared) maps to right index inv_perm[i]
    inv_perm = np.argsort(perm_b)
    truth_right = inv_perm[:n_shared]
    truth_rev = rev_truth[truth_right]
    return a, b, truth_right, truth_rev


def score_marker_map(i: np.ndarray, j: np.ndarray, rev: np.ndarray,
                     truth_right: np.ndarray, truth_rev: np.ndarray) -> dict:
    n_shared = len(truth_right)
    if len(i) == 0:
        return {"linked": 0, "correct_oriented": 0, "wrong_locus": 0, "wrong_orient": 0,
                "recall": 0.0, "precision": 1.0}
    in_shared = i < n_shared
    right_ok = np.zeros(len(i), dtype=bool)
    orient_ok = np.zeros(len(i), dtype=bool)
    right_ok[in_shared] = (j[in_shared] == truth_right[i[in_shared]])
    orient_ok[in_shared] = right_ok[in_shared] & (rev[in_shared] == truth_rev[i[in_shared]])
    n_corr = int(orient_ok.sum())
    n_wl = int((~right_ok).sum())
    n_wo = int((right_ok & ~orient_ok).sum())
    return {
        "linked": int(len(i)),
        "correct_oriented": n_corr,
        "wrong_locus": n_wl,
        "wrong_orient": n_wo,
        "recall": round(n_corr / n_shared, 4),
        "precision": round(n_corr / len(i), 6),
    }


def run_scaling_and_baselines(g_abc_anc: np.ndarray, g_mou_anc: np.ndarray) -> dict:
    """1) Native-scale runtime scaling (4K, 10K, 18.5K, 34K, 60K) with warm & CLI timings.
       2) Recall-runtime curve for missingness-tolerant LSH under severe (20% miss, 2% err) damage."""
    # Warm up Numba JIT once before timing
    dummy = np.zeros((30, 4), dtype=np.int8)
    packed_search(dummy, dummy, prune=True)
    packed_search(dummy, dummy, prune=False)

    scaling_rows = []
    # Sizes include 10K, native ABC-Mousavi (18,500), native Bazvand-Petersen (34,000), and 60K array scale
    for size in (4000, 10000, 18500, 34000, 60000):
        a, b, tr, trev = make_challenge_matrices(g_abc_anc, g_mou_anc, size, missing=0.10, error=0.01, seed=SEED + size)
        fa, fb, va, vb = a[:30], b[:30], a[30:45], b[30:45]

        # Methods to time at each scale (skip dense above 34K only if >30s? Actually at 60K dense takes ~85s, manageable once!)
        methods = ["packed", "unpruned", "blas_corr", "lsh_w8_r20"]
        if size <= 34000:
            methods.append("dense")

        for m in methods:
            t0 = time.perf_counter()
            if m == "packed":
                i, j, rev, cand = packed_search(fa, fb, prune=True)
                i, j, rev = verify_links(va, vb, i, j, rev, use_floor10=False)
            elif m == "unpruned":
                i, j, rev, cand = packed_search(fa, fb, prune=False)
                i, j, rev = verify_links(va, vb, i, j, rev, use_floor10=False)
            elif m == "dense":
                pairs = recovery.exhaustive_candidates(fa, fb, np.ones(size, int), np.ones(size, int))
                cand = len(pairs)
                i, j, rev, sc = recovery.keep_concordant(fa, fb, pairs)
                ok = recovery.dual_unique(i, j, sc, size, size)
                i, j, rev = verify_links(va, vb, i[ok], j[ok], rev[ok], use_floor10=False)
            elif m == "blas_corr":
                i, j, rev, cand = blas_corr_search(fa, fb, va, vb, top_k=8, use_floor10=False)
            elif m == "lsh_w8_r20":
                i, j, rev, cand = lsh_multi_search(fa, fb, va, vb, width=8, n_tables=20, min_hits=2, use_floor10=False)
            elapsed = time.perf_counter() - t0
            metrics = score_marker_map(i, j, rev, tr, trev)
            scaling_rows.append({
                "columns": size, "method": m, "warm_s": round(elapsed, 4),
                "candidates": int(cand), **metrics,
            })
            print(f"  [scale {size:>5}] {m:<11} {elapsed:6.3f}s  recall={metrics['recall']:.4f}  prec={metrics['precision']:.5f}", flush=True)

    # Full subprocess CLI wall-time comparison at 10K and 34K (packed vs dense vs blas_corr)
    cli_rows = []
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    with TemporaryDirectory(prefix="cea_cli_scale_") as tmp:
        td = Path(tmp)
        for size in (10000, 34000):
            a, b, _, _ = make_challenge_matrices(g_abc_anc, g_mou_anc, size, missing=0.10, error=0.01, seed=SEED + 99 + size)
            np.savez(td / f"in_{size}.npz", fa=a[:30], fb=b[:30], va=a[30:45], vb=b[30:45])
            for m in ("packed", "blas_corr", "dense"):
                cmd = [
                    sys.executable, "-c",
                    f"import sys, time, numpy as np; "
                    f"sys.path[:0]=[r'{CODE}', r'{VENDOR}', r'{REPO}']; "
                    f"from packed_match import packed_search; import recovery; "
                    f"from run_exp2_scaling_and_axiom import blas_corr_search, verify_links; "
                    f"z=np.load(r'{td / f'in_{size}.npz'}'); fa,fb,va,vb=z['fa'],z['fb'],z['va'],z['vb']; "
                    f"t0=time.perf_counter(); "
                    + (
                        "i,j,r,_=packed_search(fa,fb,prune=True); verify_links(va,vb,i,j,r,False)"
                        if m == "packed" else
                        "blas_corr_search(fa,fb,va,vb,8,False)"
                        if m == "blas_corr" else
                        "p=recovery.exhaustive_candidates(fa,fb,np.ones(fa.shape[1],int),np.ones(fb.shape[1],int)); "
                        "i,j,r,s=recovery.keep_concordant(fa,fb,p); ok=recovery.dual_unique(i,j,s,fa.shape[1],fb.shape[1]); "
                        "verify_links(va,vb,i[ok],j[ok],r[ok],False)"
                    )
                    + "; print(round(time.perf_counter()-t0, 4))"
                ]
                times_cli, times_in = [], []
                for _ in range(3):
                    t_wall = time.perf_counter()
                    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
                    times_cli.append(time.perf_counter() - t_wall)
                    times_in.append(float(proc.stdout.strip()))
                cli_rows.append({
                    "columns": size, "method": m,
                    "cli_wall_median_s": round(float(np.median(times_cli)), 4),
                    "in_process_median_s": round(float(np.median(times_in)), 4),
                })

    # Recall-runtime curve for LSH under SEVERE damage (10K SNPs, 20% missing, 2% error)
    a_sev, b_sev, tr_sev, trev_sev = make_challenge_matrices(g_abc_anc, g_mou_anc, 10000, missing=0.20, error=0.02, seed=SEED + 777)
    fa, fb, va, vb = a_sev[:30], b_sev[:30], a_sev[30:45], b_sev[30:45]
    lsh_curve = []
    # Include packed and blas_corr reference points on the exact same severe dataset
    for mlabel, fn in [
        ("packed_exact", lambda: verify_links(va, vb, *packed_search(fa, fb, prune=True)[:3], use_floor10=False)),
        ("blas_corr_k8", lambda: blas_corr_search(fa, fb, va, vb, top_k=8, use_floor10=False)[:3]),
        ("blas_corr_k16", lambda: blas_corr_search(fa, fb, va, vb, top_k=16, use_floor10=False)[:3]),
    ]:
        t0 = time.perf_counter()
        i, j, rev = fn()
        el = time.perf_counter() - t0
        lsh_curve.append({"method": mlabel, "warm_s": round(el, 4), **score_marker_map(i, j, rev, tr_sev, trev_sev)})

    for width in (6, 8, 10):
        for n_tables in (10, 20, 40, 80):
            t0 = time.perf_counter()
            i, j, rev, cand = lsh_multi_search(fa, fb, va, vb, width=width, n_tables=n_tables, min_hits=2, use_floor10=False)
            el = time.perf_counter() - t0
            lsh_curve.append({
                "method": f"LSH_w{width}_R{n_tables}", "width": width, "tables": n_tables,
                "warm_s": round(el, 4), "candidates": cand,
                **score_marker_map(i, j, rev, tr_sev, trev_sev),
            })

    return {"native_scaling": scaling_rows, "cli_vs_inprocess": cli_rows, "severe_recall_runtime_curve": lsh_curve}


def run_fixed_v_gate_ablation(g_abc_anc: np.ndarray, g_mou_anc: np.ndarray) -> list[dict]:
    """Compare original max(10, ceil(0.75*V)) vs. clean proportional ceil(0.75*V) across (F, V)."""
    rows = []
    for cond, miss, err in [("primary", 0.10, 0.01), ("severe", 0.20, 0.02)]:
        a, b, tr, trev = make_challenge_matrices(g_abc_anc, g_mou_anc, 10000, missing=miss, error=err, seed=SEED + (1 if cond == "primary" else 2))
        for F, V in [(10, 10), (14, 10), (14, 15), (18, 10), (18, 15), (22, 10), (22, 15), (30, 15)]:
            fa, fb = a[:F], b[:F]
            va, vb = a[30:30 + V], b[30:30 + V]
            i0, j0, r0, _ = packed_search(fa, fb, prune=True)
            for gate_label, floor10 in [("original_max10", True), ("fixed_proportional_075V", False)]:
                i, j, rev = verify_links(va, vb, i0, j0, r0, use_floor10=floor10)
                sc = score_marker_map(i, j, rev, tr, trev)
                rows.append({
                    "condition": cond, "F": F, "V": V, "gate": gate_label,
                    "passes_600_locus_gate": sc["linked"] >= 600,
                    **sc,
                })
    return rows


def run_anchor_maf_dropout_analysis(meta: pd.DataFrame, g: np.ndarray, keys: np.ndarray, y: np.ndarray,
                                    g_abc_anc: np.ndarray, g_mou_anc: np.ndarray) -> dict:
    """Test Reviewer 2's hypothesis: do In-selected 192-SNP panel loci drop out more often during
    marker matching because they have lower anchor MAF / fewer informative heterozygotes?"""
    fit, _, _, _, _, _, _ = datasets(meta, Design("file_Mousavi", "file", "Mousavi", variant="primary"))
    f = fit.row.to_numpy()
    keep_m, freq, _ = eligible(g[f], y[f])
    pruned = ld_filter(g[f], keys, keep_m)
    panel_idx = set(rank(freq, pruned)["In"][:192].tolist())

    # Use 10,000 real columns including all 192 panel loci + 9,808 background loci
    rng = np.random.default_rng(SEED + 333)
    panel_arr = np.array(sorted(panel_idx), dtype=int)
    bg_pool = np.setdiff1d(np.arange(g.shape[1]), panel_arr)
    bg_arr = rng.choice(bg_pool, 10000 - len(panel_arr), replace=False)
    cols = np.concatenate([panel_arr, bg_arr])

    a = g_abc_anc[:45, cols].copy()
    b = g_mou_anc[:45, cols].copy()
    # Permute & reverse b, apply primary 10% missing, 1% error
    perm = rng.permutation(10000)
    b = b[:, perm]
    rev_t = rng.random(10000) < 0.5
    b = np.where((b >= 0) & rev_t, 2 - b, b).astype(np.int8)
    b[rng.random(b.shape) < 0.10] = -1
    w = (b >= 0) & (rng.random(b.shape) < 0.01)
    b[w] = (b[w] + rng.integers(1, 3, int(w.sum()), dtype=np.int8)) % 3
    inv_perm = np.argsort(perm)

    i, j, rev, _ = packed_search(a[:30], b[:30], prune=True)
    i, j, rev = verify_links(a[30:45], b[30:45], i, j, rev, use_floor10=False)
    recovered_set = set(i[j == inv_perm[i]].tolist())

    # Compute anchor MAF on the 30 fitting anchors
    fa = a[:30]
    called = fa >= 0
    af = np.maximum(fa, 0).sum(axis=0) / np.maximum(1, 2 * called.sum(axis=0))
    maf = np.minimum(af, 1.0 - af)
    het_n = (fa == 1).sum(axis=0)
    is_panel = np.arange(10000) < len(panel_arr)
    rec = np.array([idx in recovered_set for idx in range(10000)], dtype=bool)

    bins = [(0.0, 0.05, "<0.05"), (0.05, 0.15, "0.05-0.15"), (0.15, 0.30, "0.15-0.30"), (0.30, 0.51, "0.30-0.50")]
    bin_rows = []
    for group_name, gmask in [("In_192_panel", is_panel), ("Background_9808", ~is_panel)]:
        for lo, hi, blbl in bins:
            m = gmask & (maf >= lo) & (maf < hi)
            bin_rows.append({
                "locus_group": group_name, "anchor_maf_bin": blbl,
                "n_loci": int(m.sum()), "share_of_group": round(float(m.sum() / gmask.sum()), 4),
                "recovered_n": int(rec[m].sum()),
                "recovery_rate": round(float(rec[m].mean()), 4) if m.any() else None,
            })

    return {
        "panel_overall_recovery": round(float(rec[is_panel].mean()), 4),
        "panel_mean_anchor_maf": round(float(maf[is_panel].mean()), 4),
        "panel_mean_anchor_hets": round(float(het_n[is_panel].mean()), 2),
        "background_overall_recovery": round(float(rec[~is_panel].mean()), 4),
        "background_mean_anchor_maf": round(float(maf[~is_panel].mean()), 4),
        "background_mean_anchor_hets": round(float(het_n[~is_panel].mean()), 2),
        "by_maf_bin": bin_rows,
    }


def run_axiom_325_allpairs() -> dict:
    """All-pairs (325 pairs = 13 expected duplicates vs. 312 non-duplicates) threshold-free ROC
    and calibrated-threshold comparison on the public Gmel et al. (2026) Axiom matrix."""
    URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC13232502.1/jkag085_supplementary_data.zip"
    DIGEST = "3355d32654db35706ff1bc9cd16f06b8cc6b72aa874d045a042f08f7f61cbbc4"
    MEMBER = "Supplementary_File_2_G3-2026-406574.7z"
    MASK = "Supplementary_File_1_G3-2026-406574.xlsx"
    BASE = "original_updated_calls/genotype_data"

    # Check if zip is already cached locally inside repo
    local_zip = next(REPO.rglob("*jkag085*.zip"), None)
    blob = local_zip.read_bytes() if local_zip else urlopen(URL, timeout=90).read()
    assert hashlib.sha256(blob).hexdigest() == DIGEST, "Gmel supplement SHA256 mismatch!"

    with TemporaryDirectory(prefix="cea_axiom_325_") as tmp:
        td = Path(tmp)
        with ZipFile(io.BytesIO(blob)) as z:
            arc = td / MEMBER
            arc.write_bytes(z.read(MEMBER))
            subprocess.run(["tar", "-xf", str(arc), "-C", str(td), *[BASE + "." + s for s in ("bed", "bim", "fam")]], check=True)
            with ZipFile(io.BytesIO(z.read(MASK))) as book:
                strings = ET.fromstring(book.read("xl/sharedStrings.xml"))
                bad = {e.text for e in strings.findall(".//{*}t") if (e.text or "").startswith("AX-")}
        prefix = td / BASE
        fam = pd.read_csv(prefix.with_suffix(".fam"), sep=r"\s+", header=None, dtype=str)
        bim = pd.read_csv(prefix.with_suffix(".bim"), sep=r"\s+", header=None)
        ids = fam[1].to_numpy(str)
        bits = np.fromfile(prefix.with_suffix(".bed"), np.uint8)
        v = bits[3:].reshape(len(bim), (len(ids) + 3) // 4)
        cols = np.arange(len(ids))
        g = np.array([0, -1, 1, 2], np.int8)[(v[:, cols // 4] >> (2 * (cols % 4))) & 3].T

        # Build exact 325 upper-triangular pairs
        stems = np.array([s[:-1] if s.endswith("d") else s for s in ids])
        iu, ju = np.triu_indices(len(ids), k=1)
        is_dup = stems[iu] == stems[ju]
        assert len(iu) == 325 and int(is_dup.sum()) == 13

        valid_mask = ~bim[1].isin(bad).to_numpy()
        pos = (10**9 * bim[0] + bim[3]).to_numpy(np.int64)

        results = []
        for panel_name, mask in [("all_published_autosomes", np.ones(len(bim), bool)),
                                 ("exclude_published_unreliable", valid_mask)]:
            c_idx = np.flatnonzero(mask)
            kept = []
            prev = -10**12
            for col in c_idx[np.argsort(pos[c_idx])]:
                if pos[col] - prev >= 100000:
                    kept.append(col)
                    prev = pos[col]
            kept = np.array(kept, dtype=int)
            sub = g[:, kept]

            # Exact KING-robust kinship & het-status discordance across all 325 pairs
            c, nh, hh, opp = genotype_products(sub, True)
            denom = np.minimum(nh, nh.T)
            het_disc = (nh + nh.T - 2 * hh) / np.maximum(1.0, c)
            ss = (nh + nh.T - 2 * hh + 4 * opp) / np.maximum(1.0, 4.0 * denom)
            phi = 0.5 - ss

            hd_all = het_disc[iu, ju]
            phi_all = phi[iu, ju]
            hd_dup, hd_non = hd_all[is_dup], hd_all[~is_dup]
            phi_dup, phi_non = phi_all[is_dup], phi_all[~is_dup]

            # Calibrated parity thresholds
            cal_checks = {}
            for thr in (0.02, 0.05, 0.08, 0.10, 0.12):
                tp = int((hd_dup <= thr).sum())
                fp = int((hd_non <= thr).sum())
                cal_checks[f"het_disc_le_{int(thr*100)}pct"] = {"dup_tp": tp, "nondup_fp": fp}
            for kthr in (0.354, 0.30, 0.25):
                tp = int((phi_dup >= kthr).sum())
                fp = int((phi_non >= kthr).sum())
                cal_checks[f"king_ge_{kthr}"] = {"dup_tp": tp, "nondup_fp": fp}

            results.append({
                "panel": panel_name,
                "autosomal_loci": int(len(c_idx)),
                "spaced_100kb_loci": int(len(kept)),
                "total_pairs": 325, "expected_dup_pairs": 13, "non_dup_pairs": 312,
                "het_disc_AUROC": round(float(roc_auc_score(is_dup, -hd_all)), 6),
                "het_disc_dup_range": [round(float(hd_dup.min()), 4), round(float(np.median(hd_dup)), 4), round(float(hd_dup.max()), 4)],
                "het_disc_nondup_range": [round(float(hd_non.min()), 4), round(float(np.median(hd_non)), 4), round(float(hd_non.max()), 4)],
                "het_disc_gap_min_nondup_minus_max_dup": round(float(hd_non.min() - hd_dup.max()), 4),
                "king_AUROC": round(float(roc_auc_score(is_dup, phi_all)), 6),
                "king_dup_range": [round(float(phi_dup.min()), 4), round(float(np.median(phi_dup)), 4), round(float(phi_dup.max()), 4)],
                "king_nondup_range": [round(float(phi_non.min()), 4), round(float(np.median(phi_non)), 4), round(float(phi_non.max()), 4)],
                "king_gap_min_dup_minus_max_nondup": round(float(phi_dup.min() - phi_non.max()), 4),
                "threshold_sweep": cal_checks,
            })

    return {"published_mask_total_probes": len(bad), "autosomal_removed": int((~valid_mask).sum()), "allpairs_325": results}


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
    target_map = {t: i for i, t in enumerate(TARGETS)}
    y = meta["target"].map(target_map).fillna(-1).astype(int).to_numpy()

    # Build 45 shared ABC-Mousavi anchor pairs from eligible cross-release duplicates
    elig = meta[meta["analysis_status"].eq("included")]
    abc_m = elig[elig["source"].eq("ABC")].drop_duplicates("individual_id").set_index("individual_id")["row"]
    mou_m = elig[elig["source"].eq("Mousavi")].drop_duplicates("individual_id").set_index("individual_id")["row"]
    shared_ids = sorted(set(abc_m.index) & set(mou_m.index))
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(shared_ids, 45, replace=False)
    g_abc_anc = g[abc_m.loc[chosen].to_numpy()]
    g_mou_anc = g[mou_m.loc[chosen].to_numpy()]

    with threadpool_limits(1):
        print("[1/4] Running Layer-1 native scaling (4K-60K), CLI timings & LSH recall-runtime curve...", flush=True)
        scale_res = run_scaling_and_baselines(g_abc_anc, g_mou_anc)

        print("[2/4] Running fixed V-gate (proportional 0.75*V vs max10) ablation...", flush=True)
        vgate_res = run_fixed_v_gate_ablation(g_abc_anc, g_mou_anc)

        print("[3/4] Running Layer-2 anchor-MAF marker dropout analysis...", flush=True)
        maf_res = run_anchor_maf_dropout_analysis(meta, g, keys, y, g_abc_anc, g_mou_anc)

        print("[4/4] Running Gmel Axiom 325-pair threshold-free ROC & calibrated sweep...", flush=True)
        axiom_res = run_axiom_325_allpairs()

    out = {
        "layer1_scaling_and_baselines": scale_res,
        "layer1_fixed_v_gate_ablation": vgate_res,
        "layer2_anchor_maf_dropout": maf_res,
        "layer1_axiom_325_allpairs": axiom_res,
    }
    OUT_DIR.mkdir(exist_ok=True)
    out_json = OUT_DIR / "exp2_layer1_layer2_results.json"
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("[DONE] Wrote:", out_json)


if __name__ == "__main__":
    main()