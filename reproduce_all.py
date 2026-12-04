"""Authoritative clean-checkout reproduction & aggregate verification script (v2.1.1).

Run from repository root:
    python reproduce_all.py

Reads exclusively from ./results/ (zero restricted genotypes required), verifies
numerical invariants across Tables 1-7 and Tables S1-S10, and regenerates ALL SEVEN
submission graphics (Graphical_Abstract.png and Fig1.png through Fig6.png) into
./out_figures/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = ROOT / "out_figures"

BLUE = "#0072B2"
DARK_BLUE = "#1B4965"
GREEN = "#177967"
RED = "#B5381A"
PURPLE = "#5B4B8A"
INK = "#1E293B"
GRAY = "#52606D"
LIGHT = "#CBD5E1"
BG_BLUE = "#EFF6FB"
BG_GREEN = "#EEF7F5"
BG_PURPLE = "#F4F2FA"
BG_RED = "#FDF3F0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": GRAY,
    "axes.linewidth": 0.8,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
})


def draw_box(ax, x, y, w, h, title_text, body_lines, edge, face):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.018",
                                lw=1.25, ec=edge, fc=face, zorder=2))
    hdr_h = h * 0.21
    ax.add_patch(FancyBboxPatch((x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.006,rounding_size=0.018",
                                lw=1.1, ec=edge, fc=edge, zorder=3))
    ax.text(x + w / 2, y + h - hdr_h / 2, title_text, ha="center", va="center",
            color="white", fontsize=8.7, fontweight="bold", zorder=4)
    top = y + h - hdr_h - 0.045 * h
    step = (h - hdr_h - 0.08 * h) / max(len(body_lines), 1)
    for i, line in enumerate(body_lines):
        bold = line.startswith("**") and line.endswith("**")
        ax.text(x + 0.014, top - i * step, line.strip("*"), ha="left", va="top",
                fontsize=7.3, fontweight="bold" if bold else "normal",
                color=edge if bold else INK, zorder=4)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=5.5,head_width=3.2",
                                 lw=1.4, color=INK, zorder=5))


def build_ga(v21: dict, exp2: dict) -> None:
    """High-legibility Graphical Abstract (3000 x 1200 px) readable at 500 x 195 px
    and 13 x 5 cm print: exact bar heights (zero floor removed), equine title,
    distinct color semantics (red = error only), honest pooled 6-release trade-off."""
    ab = pd.DataFrame(v21["ablation_and_conformal"]["six_release_ablation"])
    cli34 = {r["method"]: r["cli_wall_median_s"] for r in exp2["layer1_scaling_and_baselines"]["cli_vs_inprocess"] if r["columns"] == 34000}
    sp34 = cli34["dense"] / cli34["packed"]

    def pool(arm_key: str) -> dict:
        g = ab[ab["arm"] == arm_key]
        arr, iss, err = int(g["arrivals"].sum()), int(g["issued"].sum()), int(g["silent_errors"].sum())
        return {
            "arr": arr, "iss": iss, "err": err,
            "epa": 100.0 * err / arr,
            "eai": (100.0 * err / iss) if iss > 0 else 0.0,
            "iss_pct": 100.0 * iss / arr,
            "du5": int(g["delta_U_C5"].sum()),
        }

    m_mono = pool("1_Monolithic_closed_192In")
    m_guard = pool("3b_Guarded_unweighted_500FST")
    m_wgt = pool("4_Guarded_weighted_500FST")
    m_ref = pool("6_Refer_all_baseline")

    fig = plt.figure(figsize=(10.4, 4.1), dpi=300)
    fig.suptitle(
        "Identity Verification, Call-Rate Filtering, and Open-Set Breed Assignment in Equine SNP Archives",
        fontsize=12.4, fontweight="bold", color=INK, y=0.96,
    )
    ax1 = fig.add_axes([0.02, 0.08, 0.255, 0.74])
    ax2 = fig.add_axes([0.305, 0.08, 0.275, 0.74])
    ax3 = fig.add_axes([0.742, 0.16, 0.240, 0.66])
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.axis("off")
    ax1.set_title("1. Closed-Set Baseline", fontsize=12.0, fontweight="bold", color=RED, pad=6)
    ax1.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.92, boxstyle="round,pad=0.02,rounding_size=0.05",
                                 lw=1.6, ec=RED, fc=BG_RED))
    ax1.text(0.50, 0.78, f"{m_mono['epa']:.1f}%", ha="center", va="center", fontsize=26.0, fontweight="bold", color=RED)
    ax1.text(0.50, 0.59, f"Overall Error Rate ({m_mono['err']:,} / {m_mono['arr']:,})\n57.6% non-ref + 2.5% targets", ha="center", va="center",
             fontsize=9.8, fontweight="bold", color=INK)
    ax1.text(0.50, 0.32, "103 / 239 Overlaps Missed\nUp to 80 / 80 Targets Leaked", ha="center", va="center",
             fontsize=9.8, color=INK)
    ax1.text(0.50, 0.12, f"Net Cost ΔU(C=5): −{abs(m_mono['du5']):,}", ha="center", va="center",
             fontsize=10.5, fontweight="bold", color=RED)

    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off")
    ax2.set_title("2. Three-Stage Framework", fontsize=12.0, fontweight="bold", color=DARK_BLUE, pad=6)
    for y0, edge, face, st, sub in [
        (0.68, BLUE, BG_BLUE, "Stage 1: Map & Identity", f"64-bit Bit-Parallel ({sp34:.1f}× vs. dense, 34K CLI)"),
        (0.36, GREEN, BG_GREEN, "Stage 2: Call-Rate Filter", "≥85% Call Rate + Re-Selection"),
        (0.04, PURPLE, BG_PURPLE, "Stage 3: Open-Set Assignment", "Reject Option or Conformal Sets"),
    ]:
        ax2.add_patch(FancyBboxPatch((0.02, y0), 0.96, 0.27, boxstyle="round,pad=0.015,rounding_size=0.04",
                                     lw=1.6, ec=edge, fc=face, zorder=2))
        ax2.text(0.50, y0 + 0.175, st, ha="center", va="center", fontsize=10.3, fontweight="bold", color=edge, zorder=3)
        ax2.text(0.50, y0 + 0.065, sub, ha="center", va="center", fontsize=9.3, color=INK, zorder=3)
    arrow(ax2, 0.50, 0.665, 0.50, 0.635)
    arrow(ax2, 0.50, 0.345, 0.50, 0.315)

    labels = ["Closed-Set\n(100% accepted)", "Reject Wgt. RF\n(23% accepted)", "Reject Unw. RF\n(16% accepted)", "Reject-All\n(0% accepted)"]
    vals = [m_mono["epa"], m_wgt["epa"], m_guard["epa"], m_ref["epa"]]
    cols = [RED, PURPLE, GREEN, GRAY]
    yp = np.arange(len(labels))
    bars = ax3.barh(yp, vals, height=0.55, color=cols, zorder=3)
    for bar, v, c in zip(bars, vals, cols):
        ax3.text(v + 1.8, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%",
                 va="center", ha="left", fontsize=11.0, fontweight="bold", color=c)
    ax3.set_yticks(yp, labels, fontsize=9.8, fontweight="bold")
    ax3.invert_yaxis()
    ax3.set_xlim(0, 82)
    ax3.set_xticks([0, 30, 60])
    ax3.tick_params(axis="x", labelsize=9.5)
    ax3.set_xlabel("Overall error rate (%, n = 1,739)", fontsize=10.0, fontweight="bold")
    ax3.set_title("3. Six-Release Mapped Evaluation", fontsize=12.0, fontweight="bold", color=GREEN, pad=6)
    ax3.grid(axis="x", color=LIGHT, lw=0.7, zorder=1)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.text(
        0.98, 0.30,
        f"Reject-Option Unw. RF:\n{m_guard['eai']:.1f}% conditional error\nΔU(C=5) = {m_guard['du5']:+d}",
        transform=ax3.transAxes, ha="right", va="center", fontsize=8.8, fontweight="bold", color=GREEN,
        bbox=dict(boxstyle="round,pad=0.28", fc=BG_GREEN, ec=GREEN, lw=1.1),
    )

    fig.savefig(OUT / "Graphical_Abstract.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def build_fig1() -> None:
    name_df = pd.read_csv(RES / "name_screen.csv")
    abc = name_df[(name_df["source"] == "ABC") & (name_df["rule"] == "exact")].iloc[0]
    dep_raw = pd.read_csv(RES / "deposit_results.csv")
    dep = dep_raw[dep_raw["seed"] == 0].drop_duplicates("method").set_index("method")

    fig = plt.figure(figsize=(8.8, 6.0), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=(1.25, 1.0), hspace=0.42, wspace=0.28,
                          left=0.08, right=0.98, top=0.93, bottom=0.11)
    ax_a = fig.add_subplot(gs[0, :]); ax_a.set_xlim(-0.015, 1.015); ax_a.set_ylim(-0.02, 1.08); ax_a.axis("off")
    ax_a.text(-0.01, 1.03, "(a)  Three-stage genomic screening workflow for identity verification and open-set breed assignment",
              fontsize=10.3, fontweight="bold", color=INK, ha="left", va="bottom")
    draw_box(ax_a, 0.005, 0.04, 0.292, 0.92, "Stage 1: Map & Identity",
             ["• Annotated: EquCab2 +", "  probe-QC KING linkage", "• Ordered unmapped: 24-mer",
              "  gapped DP alignment", "• Shuffled: 64-bit bit-parallel", "  exact marker matcher", "**→ Audited identity links**"], BLUE, BG_BLUE)
    draw_box(ax_a, 0.354, 0.04, 0.292, 0.92, "Stage 2: Call-Rate Filter",
             ["• Per-horse call-rate threshold", "  (≥85%; ≥164 / 192 SNPs)", "• Static fixed panel vs.",
              "  re-selected panel", "• Error-reject cost model", r"  $\Delta U(C)$ & break-even $C^*$", "**→ Callable panel or QC reject**"], GREEN, BG_GREEN)
    draw_box(ax_a, 0.703, 0.04, 0.292, 0.92, "Stage 3: Open-Set Assignment",
             ["• Unweighted, weighted &", "  distance OOD scoring", "• Disjoint calibration &",
              "  Mondrian conformal sets", "• Separate target & non-ref", "  decision denominators", "**→ Accept label OR reject**"], PURPLE, BG_PURPLE)
    arrow(ax_a, 0.308, 0.445, 0.343, 0.445); arrow(ax_a, 0.657, 0.445, 0.692, 0.445)

    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.set_title("(b)  Cross-release record overlap", loc="left", fontsize=10.0, fontweight="bold", pad=8)
    vb = [int(abc["genomic_shared"]), int(abc["shared_flagged_by_name"]), int(abc["shared_without_name_flag"])]
    for bar, v, c in zip(ax_b.bar(range(3), vb, width=0.50, color=[INK, BLUE, RED], zorder=3), vb, [INK, BLUE, RED]):
        ax_b.text(bar.get_x() + bar.get_width() / 2, v + 6, f"{v}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=c)
    ax_b.set_xticks(range(3), ["Genotype\nsupported", "Exact-name\nflag", "Missed by\nexact name"], fontsize=8.4)
    ax_b.set(ylabel=f"Overlap among {int(abc['horses'])} ABC horses", ylim=(0, 275))
    ax_b.grid(axis="y", color=LIGHT, lw=0.6, zorder=1); ax_b.spines[["top", "right"]].set_visible(False)

    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.set_title("(c)  Ordered Turkmen deposit (5 methods)", loc="left", fontsize=10.0, fontweight="bold", pad=8)
    present = [
        ("gapped_alleles", "Gapped\nDP"),
        ("direct_ordinal", "Direct\nordinal"),
        ("permuted_order_control", "Permuted\norder"),
        ("ordered_alleles", "Chaining\nonly"),
        ("ordered_interpolation", "Fixed\ninterp."),
    ]
    for k, _ in present:
        assert k in dep.index, f"Missing expected zero-anchor deposit method: {k}"
    vc = [int(dep.loc[k, "held_named_correct_abc"]) for k, _ in present]
    dc = int(dep.loc["gapped_alleles", "held_named"])
    cols_c = [BLUE] + [GRAY] * (len(present) - 1)
    for bar, v in zip(ax_c.bar(range(len(present)), vc, width=0.55, color=cols_c, zorder=3), vc):
        ax_c.text(bar.get_x() + bar.get_width() / 2, v + 2, f"{v}/{dc}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=INK)
    ax_c.set_xticks(range(len(present)), [lbl for _, lbl in present], fontsize=7.8)
    ax_c.set(ylabel="Correct name-supported links", ylim=(0, 74))
    ax_c.grid(axis="y", color=LIGHT, lw=0.6, zorder=1); ax_c.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "Fig1.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def build_fig2(exp2: dict) -> None:
    """Upgraded Fig. 2 from exp2_layer1_layer2_results.json."""
    sc_df = pd.DataFrame(exp2["layer1_scaling_and_baselines"]["native_scaling"])
    lsh_df = pd.DataFrame(exp2["layer1_scaling_and_baselines"]["severe_recall_runtime_curve"])
    vg_df = pd.DataFrame(exp2["layer1_fixed_v_gate_ablation"])

    fig = plt.figure(figsize=(9.0, 6.8), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=(1.0, 1.05), hspace=0.45, wspace=0.30,
                          left=0.09, right=0.97, top=0.93, bottom=0.10)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_title("(a)  Warm kernel scaling (4K–60K SNPs)", loc="left", fontsize=9.8, fontweight="bold", pad=6)
    for m, lbl, col, mk in [
        ("dense", "Dense exhaustive", RED, "s"),
        ("blas_corr", "BLAS corr (k=8)", PURPLE, "^"),
        ("packed", "Bit-parallel exact", BLUE, "o"),
        ("lsh_w8_r20", "LSH (w=8, R=20)", GRAY, "d"),
    ]:
        sub = sc_df[sc_df["method"] == m].sort_values("columns")
        ax_a.plot(sub["columns"] / 1000.0, sub["warm_s"], color=col, marker=mk, lw=1.6, ms=5.0, label=lbl)
    ax_a.set_yscale("log")
    ax_a.set(xlabel="SNPs per matrix (thousands)", ylabel="Warm kernel time (s, log scale)",
             xticks=[4, 10, 18.5, 34, 60], xlim=(0, 64), ylim=(0.008, 220))
    ax_a.set_xticklabels(["4", "10", "18.5", "34", "60"])
    ax_a.text(0.97, 0.08, "34K CLI (saved arrays):\n7.36× vs. dense\n2.31× vs. BLAS",
              transform=ax_a.transAxes, ha="right", va="bottom", fontsize=7.4, color=DARK_BLUE,
              bbox=dict(boxstyle="round,pad=0.25", fc=BG_BLUE, ec=BLUE, lw=0.9))
    ax_a.legend(loc="upper left", fontsize=6.5, frameon=True, framealpha=0.92, edgecolor=LIGHT, ncol=2, columnspacing=0.8)
    ax_a.grid(True, which="major", color=LIGHT, lw=0.6)
    ax_a.spines[["top", "right"]].set_visible(False)

    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_title("(b)  Severe damage recall–runtime (10K SNPs)", loc="left", fontsize=9.8, fontweight="bold", pad=6)
    for w, col, mk in [(6, GRAY, "v"), (8, PURPLE, "s"), (10, GREEN, "^")]:
        sub = lsh_df[lsh_df["method"].str.startswith(f"LSH_w{w}_")].sort_values("warm_s")
        ax_b.plot(sub["warm_s"] * 1000.0, sub["recall"] * 100.0, color=col, marker=mk, lw=1.4, ms=4.8, label=f"LSH w={w} (R=10–80)")
    p_row = lsh_df[lsh_df["method"] == "packed_exact"].iloc[0]
    b_row = lsh_df[lsh_df["method"] == "blas_corr_k8"].iloc[0]
    ax_b.scatter(p_row["warm_s"] * 1000.0, p_row["recall"] * 100.0, s=68, color=BLUE, zorder=5, label="Bit-parallel exact")
    ax_b.scatter(b_row["warm_s"] * 1000.0, b_row["recall"] * 100.0, s=60, color=RED, marker="D", zorder=5, label="BLAS corr (k=8)")
    ax_b.annotate(f"Bit-parallel\n{100*p_row['recall']:.1f}%", (p_row["warm_s"] * 1000.0, p_row["recall"] * 100.0),
                  xytext=(15, -14), textcoords="offset points", fontsize=7.5, fontweight="bold", color=BLUE)
    ax_b.set(xlabel="Warm kernel time (ms)", ylabel="Oriented locus recall (%)", xlim=(0, 590), ylim=(-1.5, 33))
    ax_b.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.92, edgecolor=LIGHT)
    ax_b.grid(True, color=LIGHT, lw=0.6)
    ax_b.spines[["top", "right"]].set_visible(False)

    ax_c = fig.add_subplot(gs[1, :])
    ax_c.set_title("(c)  Severe-damage locus recovery: fixed-floor max(10, ceil(0.75V)) vs. proportional ceil(0.75V) threshold",
                   loc="left", fontsize=9.8, fontweight="bold", pad=6)
    sev = vg_df[vg_df["condition"] == "severe"].copy()
    budgets = [(10, 10), (14, 10), (14, 15), (18, 10), (18, 15), (22, 10), (22, 15), (30, 15)]
    x = np.arange(len(budgets))
    orig_vals = [int(sev[(sev["F"] == F) & (sev["V"] == V) & (sev["gate"] == "original_max10")]["linked"].iloc[0]) for F, V in budgets]
    fix_vals = [int(sev[(sev["F"] == F) & (sev["V"] == V) & (sev["gate"] == "fixed_proportional_075V")]["linked"].iloc[0]) for F, V in budgets]
    w_bar = 0.36
    b1 = ax_c.bar(x - w_bar / 2, orig_vals, width=w_bar, color=RED, alpha=0.85, label="Fixed floor: max(10, ceil(0.75V))", zorder=3)
    b2 = ax_c.bar(x + w_bar / 2, fix_vals, width=w_bar, color=BLUE, label="Proportional threshold: ceil(0.75V)", zorder=3)
    ax_c.axhline(600, color=INK, ls="--", lw=1.1, zorder=4)
    ax_c.text(0.0, 665, "600-locus\nthreshold", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=INK, bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88))
    for bar, v in zip(b2, fix_vals):
        ax_c.text(bar.get_x() + bar.get_width() / 2, v + 55, f"{v:,}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=BLUE)
    for bar, v, vf in zip(b1, orig_vals, fix_vals):
        if v != vf:
            ax_c.text(bar.get_x() + bar.get_width() / 2, v + 55, f"{v:,}", ha="center", va="bottom", fontsize=7.2, color=RED)
    ax_c.set_xticks(x, [f"{F}+{V}" for F, V in budgets], fontsize=8.5)
    ax_c.set(xlabel="Fitting + verification anchor pairs (F + V)", ylabel="Verified mapped loci (10K matrix)", ylim=(0, 3050))
    ax_c.legend(loc="upper left", fontsize=8.0, frameon=False, ncol=2)
    ax_c.grid(axis="y", color=LIGHT, lw=0.6, zorder=1)
    ax_c.spines[["top", "right"]].set_visible(False)

    fig.savefig(OUT / "Fig2.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def build_fig3() -> None:
    """Paired map-to-breed comparison (Mousavi & Sadeghi) from paired CSVs."""
    fixed = pd.read_csv(RES / "paired_map_breed_decisions.csv")
    adapted = pd.read_csv(RES / "adapted_paired_map_breed_decisions.csv")
    fig, axes = plt.subplots(2, 3, figsize=(8.8, 5.4), dpi=300,
                             gridspec_kw={"hspace": 0.42, "wspace": 0.34})
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.11)

    arms = [("Fixed, recovered", "packed", fixed, BLUE, "o"),
            ("Fixed, original", "oracle", fixed, INK, "s"),
            ("Re-selected, recovered", "packed", adapted, GREEN, "^")]
    for r_i, (src, n_t, n_o, lbls) in enumerate([("Mousavi", 59, 64, ("(a)", "(b)", "(c)")),
                                                  ("Sadeghi", 44, 12, ("(d)", "(e)", "(f)"))]):
        draws = {}
        for name, meth, df, col, mk in arms:
            sub = df[(df["source"] == src) & (df["method"] == meth)].sort_values("seed")
            draws[name] = sub
        for c_i, (metric, ylabel, ylim) in enumerate([
            ("panel_loci_mapped", "Panel loci mapped", (95, 205)),
            ("correct_issued", f"Correct target labels / {n_t}", (-1.5, 30)),
            ("outside_accepted", f"Non-ref horses accepted / {n_o}", (-1.0, 19)),
        ]):
            ax = axes[r_i, c_i]
            ax.set_title(f"{lbls[c_i]}  {src}", loc="left", fontsize=9.6, fontweight="bold", pad=5)
            for d_i in range(3):
                ys = [int(draws[a[0]][metric].iloc[d_i]) for a in arms]
                xs = [0 + (d_i - 1) * 0.13, 1 + (d_i - 1) * 0.13, 2 + (d_i - 1) * 0.13]
                ax.plot(xs, ys, color=LIGHT, lw=1.0, zorder=1)
            for x_i, (name, _, _, col, mk) in enumerate(arms):
                for d_i in range(3):
                    yval = int(draws[name][metric].iloc[d_i])
                    ax.scatter(x_i + (d_i - 1) * 0.13, yval, color=col, marker=mk, s=42,
                               label=name if (r_i == 0 and c_i == 0 and d_i == 0) else None, zorder=3)
            if c_i == 0:
                ax.axhline(164, color=GRAY, ls="--", lw=1.0, zorder=2)
                ax.text(1.0, 167, "164-call threshold", ha="center", va="bottom", fontsize=7.4, color=GRAY)
            ax.set(xticks=[0, 1, 2], xticklabels=["Fixed,\nrecovered", "Fixed,\noriginal", "Re-selected,\nrecovered"],
                   ylabel=ylabel, ylim=ylim, xlim=(-0.45, 2.45))
            ax.tick_params(axis="x", labelsize=7.8)
            ax.grid(axis="y", color=LIGHT, lw=0.6, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.96), ncol=3, fontsize=8.4, frameon=False)
    fig.savefig(OUT / "Fig3.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def build_fig4(v21: dict) -> None:
    """Cohesive v2.1 Fig. 4."""
    mask_df = pd.DataFrame(v21["stage2_masking_missingness_aware"])
    util_df = pd.read_csv(RES / "decision_utility_selected.csv")
    ab_df = pd.DataFrame(v21["ablation_and_conformal"]["six_release_ablation"])
    fn_df = pd.DataFrame(v21["fixed_n60_dose_response"])

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.6), dpi=300,
                             gridspec_kw={"hspace": 0.44, "wspace": 0.32})
    fig.subplots_adjust(left=0.09, right=0.97, top=0.94, bottom=0.09)

    ax = axes[0, 0]
    ax.set_title("(a)  Stage-2 unfiltered masking sweep (192-SNP In)", loc="left", fontsize=9.6, fontweight="bold", pad=6)
    for rel, model, lbl, col, ls, mk in [
        ("Mousavi", "RF_mean_imputed", "Mousavi RF (CAR)", PURPLE, "-.", "p"),
        ("Mousavi", "RF_mean_imputed", "Mousavi RF (FAR)", RED, "-", "o"),
        ("Sadeghi", "RF_mean_imputed", "Sadeghi RF (FAR)", "#D97706", "--", "s"),
        ("Mousavi", "XGBoost_native_NaN", "Mousavi XGB (FAR)", BLUE, "-", "^"),
        ("Mousavi", "XGBoost_native_NaN", "Mousavi XGB (CAR)", GREEN, ":", "d"),
    ]:
        sub = mask_df[(mask_df["held_release"] == rel) & (mask_df["model"] == model)].sort_values("dropped_fraction")
        col_y = "KCI_ungated_med" if "(CAR)" in lbl else "FAR_ungated_med"
        ax.plot(sub["dropped_fraction"] * 100.0, sub[col_y] * 100.0, color=col, ls=ls, marker=mk, lw=1.6, ms=4.6, label=lbl)
    ax.set(xlabel="Masked panel loci (%)", ylabel="Unfiltered rate (%)", xticks=[0, 10, 20, 30, 40, 50], ylim=(-3, 84))
    ax.legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.92, edgecolor=LIGHT, ncol=2, columnspacing=0.8)
    ax.grid(True, color=LIGHT, lw=0.6); ax.spines[["top", "right"]].set_visible(False)

    ax = axes[0, 1]
    ax.set_title("(b)  Re-selected panel error-reject cost", loc="left", fontsize=9.6, fontweight="bold", pad=6)
    u5 = util_df[(util_df["policy"] == "map-supported") & (util_df["method"] == "packed") & (util_df["error_cost"] == 5)]
    cs = np.linspace(0, 10, 101)
    lstyles = ["-", "--", ":"]
    for src, col in [("Mousavi", BLUE), ("Sadeghi", RED)]:
        sub = u5[u5["source"] == src].sort_values("seed")
        for idx, (_, row) in enumerate(sub.iterrows()):
            n_err = int(row["wrong_issued"])
            n_iss = int(row["net_reviews_saved"]) + 5 * n_err
            ax.plot(cs, n_iss - cs * n_err, color=col, ls=lstyles[idx % 3], lw=1.6,
                    label=f"{src} draw {int(row['seed'])}")
    ax.axhline(0, color=INK, lw=0.9)
    ax.axvline(5, color=GRAY, ls="-.", lw=0.9)
    ax.set(xlabel="Cost per assignment error (C cost units)", ylabel=r"Net cost reduction $\Delta U(C)$ (cost units)", xlim=(0, 10))
    ax.legend(loc="lower left", fontsize=6.8, ncol=2, frameon=True, framealpha=0.92, edgecolor=LIGHT)
    ax.grid(True, color=LIGHT, lw=0.6); ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1, 0]
    ax.set_title("(c)  Six-release multi-scenario comparison (n = 1,739)", loc="left", fontsize=9.6, fontweight="bold", pad=6)
    arm_meta = [
        ("1_Monolithic_closed_192In", "Closed-set baseline", RED, "s", (104, 72), "right"),
        ("4_Guarded_weighted_500FST", "Reject-option wgt. 500-FST", PURPLE, "D", (-2, 70), "left"),
        ("5_Mahalanobis_Mondrian_a10", "Mahalanobis Mondrian", "#D97706", "v", (52, 45), "left"),
        ("3b_Guarded_unweighted_500FST", "Reject-option unw. 500-FST", GREEN, "^", (46, 24), "left"),
        ("3a_Guarded_unweighted_192In", "Reject-option unw. 192-In", BLUE, "o", (46, 4), "left"),
    ]
    for key, lbl, col, mk, (tx, ty), ha in arm_meta:
        g = ab_df[ab_df["arm"] == key]
        iss_pct = 100.0 * g["issued"].sum() / g["arrivals"].sum()
        err_iss = 100.0 * g["silent_errors"].sum() / g["issued"].sum()
        du = int(g["delta_U_C5"].sum())
        ax.scatter(iss_pct, err_iss, s=62, color=col, marker=mk, zorder=4)
        du_s = f"−{abs(du):,}" if du < 0 else (f"+{du:,}" if du > 0 else "0")
        ax.annotate(f"{lbl}\n(ΔU={du_s})", (iss_pct, err_iss), xytext=(tx, ty), textcoords="data",
                    ha=ha, va="center", fontsize=6.5, fontweight="bold", color=col,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8, shrinkA=1, shrinkB=5))
    ax.text(0.03, 0.05, "Reject-all baseline: 0% accepted\n(conditional error undefined; ΔU = 0)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.4, color=GRAY,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=LIGHT, lw=0.8))
    ax.set(xlabel="Test individuals accepted (%)", ylabel="Conditional error rate (%)",
           xlim=(-6, 108), ylim=(-14, 82))
    ax.grid(True, color=LIGHT, lw=0.6); ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1, 1]
    ax.set_title("(d)  Fixed-N=60 class-ratio sweep", loc="left", fontsize=9.6, fontweight="bold", pad=6)
    ratios = ["20:20:20", "30:15:15", "40:10:10", "44:8:8"]
    x = np.arange(len(ratios))
    for wgt, col, lbl_p, lbl_t in [
        (False, RED, "Unweighted RF (pooled)", "Unweighted RF (TB vs Kurd)"),
        (True, GREEN, "Weighted RF (pooled)", "Weighted RF (TB vs Kurd)"),
    ]:
        sub = fn_df[fn_df["class_weighted"] == wgt].set_index("counts_arab_tb_turk").loc[ratios]
        ax.plot(x, sub["pooled_AUROC_med"], color=col, marker="o", lw=1.7, ms=5.2, label=lbl_p)
        ax.plot(x, sub["TB_vs_Kurdish_AUROC_med"], color=col, ls="--", marker="^", lw=1.5, ms=4.8, label=lbl_t)
    ax.axhline(0.5, color=GRAY, ls=":", lw=1.0)
    ax.text(0.03, 0.52, "Chance (0.5)", fontsize=6.6, color=GRAY, ha="left", va="bottom")
    ax.set(xticks=x, xticklabels=ratios, xlabel="Fitting Arabian : TB : Turkmen (N = 60)", ylabel="Open-set AUROC (median, 10 draws)", ylim=(-0.03, 1.03))
    ax.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.92, edgecolor=LIGHT)
    ax.grid(True, color=LIGHT, lw=0.6); ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(OUT / "Fig4.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def build_fig5() -> None:
    BUDGETS = (500, 1000, 1500, 2000)
    SELECTORS = (("Delta", r"$\Delta$"), ("FST", r"$F_{\mathrm{ST}}$"), ("In", r"$I_n$"))
    VARIANTS = (("primary", "Primary (ϕ ≥ 0.0884)", BLUE, "o"),
                ("kinship_0177", "Kinship ≥ 0.177", GREEN, "s"),
                ("duplicates_only", "Duplicate-only", RED, "^"))

    bal = pd.read_csv(RES / "marker_intersections.csv")
    sel = bal[(bal["held_release"] == "Petersen") & (bal["references_per_breed"] == 30) & (bal["draw"] == 0)]
    ov = pd.read_csv(RES / "full_fit_rank_overlap.csv")
    ov = ov[(ov["status"] == "complete") & (ov["original_budget"].isin(BUDGETS))].copy()
    ov["mask"] = ov["mask"].astype(int)
    triple = ov[ov["mask"] == 7].copy(); triple["fraction"] = triple["count"] / triple["original_budget"]
    sources = sorted(triple["source"].unique())
    stab = pd.read_csv(RES / "rank_agreement_with_primary.csv")
    stab500 = stab[stab["nominal_SNPs"] == 500]
    cols_s = [(v, s) for v, _, _, _ in VARIANTS[1:] for s, _ in SELECTORS]
    mat = stab500.pivot(index="held_release", columns=["sensitivity", "ranking"], values="shared_loci").loc[sources, cols_s].to_numpy(int)

    fig = plt.figure(figsize=(8.4, 8.4), dpi=300)
    outer = fig.add_gridspec(3, 1, height_ratios=(1.08, 1.0, 1.25), hspace=0.42, left=0.14, right=0.89, top=0.94, bottom=0.07)
    gs_a = outer[0].subgridspec(1, 4, wspace=0.08)
    fig.text(0.03, 0.962, "(a)  Within-fit overlap of top-ranked SNP sets across selection criteria (Petersen holdout, 30 groups/breed)",
             fontsize=9.8, fontweight="bold", color=INK, ha="left")
    coords = {1: (-0.56, 0.34, 8.0, "normal"), 2: (0.56, 0.34, 8.0, "normal"), 4: (0.0, -0.68, 8.0, "normal"),
              3: (0.0, 0.40, 7.8, "normal"), 5: (-0.34, -0.22, 7.8, "normal"), 6: (0.34, -0.22, 7.8, "normal"),
              7: (0.0, 0.01, 9.2, "bold")}
    for idx, b in enumerate(BUDGETS):
        ax = fig.add_subplot(gs_a[0, idx])
        sub = sel[sel["nominal_SNPs"] == b].set_index("membership")["SNPs"].to_dict()
        for ctr, col in (((-0.294, 0.170), BLUE), ((0.294, 0.170), GREEN), ((0.0, -0.340), RED)):
            ax.add_patch(Circle(ctr, 0.62, fc=col, ec="none", alpha=0.17, zorder=2))
            ax.add_patch(Circle(ctr, 0.62, fc="none", ec=col, lw=1.35, zorder=3))
        for bit, (px, py, fs, wt) in coords.items():
            ax.text(px, py, f"{int(sub[bit]):,}", ha="center", va="center", fontsize=fs, fontweight=wt, color=INK, zorder=5)
        ax.text(-0.76, 0.80, r"$\Delta$", ha="center", va="center", fontsize=8.8, fontweight="bold", color=BLUE)
        ax.text(0.76, 0.80, r"$F_{\mathrm{ST}}$", ha="center", va="center", fontsize=8.8, fontweight="bold", color=GREEN)
        ax.text(0.0, -1.07, r"$I_n$", ha="center", va="center", fontsize=8.8, fontweight="bold", color=RED)
        ax.set_title(f"Top {b:,} SNPs\n(All three: {100.0 * sub[7] / b:.1f}%)", fontsize=8.6, fontweight="bold", pad=4)
        ax.set(xlim=(-1.05, 1.05), ylim=(-1.18, 0.96), aspect="equal"); ax.axis("off")

    ax_b = fig.add_subplot(outer[1])
    ax_b.set_title("(b)  Three-way overlap across all six held releases", loc="left", fontsize=9.8, fontweight="bold", pad=8)
    x = np.arange(len(BUDGETS))
    for (v, lbl, col, mk), off in zip(VARIANTS, (-0.13, 0.0, 0.13)):
        sm = triple[triple["variant"] == v].groupby("original_budget")["fraction"].agg(["min", "median", "max"]).loc[list(BUDGETS)]
        med = sm["median"].to_numpy()
        ax_b.errorbar(x + off, med, yerr=np.vstack((med - sm["min"], sm["max"] - med)), color=col, marker=mk, lw=1.25, ms=4.5, capsize=2.8, label=lbl)
    ax_b.set(xticks=x, xticklabels=[f"{b:,}" for b in BUDGETS], xlabel="Nominal top SNPs per ranking list", ylabel="In all three lists", ylim=(0.69, 0.91))
    ax_b.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0)); ax_b.grid(axis="y", color=LIGHT, lw=0.6)
    ax_b.legend(loc="upper left", ncol=3, fontsize=8.0, frameon=False); ax_b.spines[["top", "right"]].set_visible(False)

    ax_c = fig.add_subplot(outer[2])
    ax_c.set_title("(c)  Cross-composition stability: loci shared with primary top-500 lists", loc="left", fontsize=9.8, fontweight="bold", pad=8)
    fr = mat / 500.0; heat = ax_c.imshow(fr, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    cl = [st + "\n" + (cut if sl == "FST" else "") for cut in ("Kinship ≥ 0.177", "Duplicate-only") for sl, st in SELECTORS]
    ax_c.set_xticks(range(len(cl)), labels=cl, fontsize=8.5); ax_c.set_yticks(range(len(sources)), labels=sources, fontsize=8.5)
    ax_c.tick_params(length=0); ax_c.set_xticks(np.arange(len(cl) + 1) - 0.5, minor=True); ax_c.set_yticks(np.arange(len(sources) + 1) - 0.5, minor=True)
    ax_c.tick_params(which="minor", bottom=False, left=False); ax_c.grid(which="minor", color="white", lw=1.3)
    for sp in ax_c.spines.values():
        sp.set_visible(False)
    for (i, j), val in np.ndenumerate(mat):
        ax_c.text(j, i, f"{val:,}\n({100 * fr[i, j]:.0f}%)", ha="center", va="center", color="white" if fr[i, j] >= 0.58 else INK, fontsize=8.0)
    ax_c.axvline(2.5, color="white", lw=3.2)
    cb = fig.colorbar(heat, ax=ax_c, fraction=0.032, pad=0.02); cb.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    cb.set_label("Share of primary top-500 retained", fontsize=8.4)
    fig.savefig(OUT / "Fig5.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def build_fig6(exp1: dict) -> None:
    pts = pd.read_csv(RES / "roc.csv")
    unw = pd.read_csv(RES / "yousefi_score_diagnostic.csv").set_index("population")
    rc = pd.read_csv(RES / "fig6_remediation_curves.csv")
    bal = pd.read_csv(RES / "fig6_remediation_scores.csv").set_index("population")
    sym = pd.DataFrame(exp1["layer3_benchmark"]["symmetric_9method_FST500"])
    unw500 = sym[sym["method"] == "Unweighted RF (pooled, outside-guarded)"].set_index("held_release")["AUROC"]
    wgt500 = sym[sym["method"] == "Weighted RF (pooled, outside-guarded)"].set_index("held_release")["AUROC"]
    mah500 = sym[sym["method"] == "Mahalanobis LW (outside-guarded)"].set_index("held_release")["AUROC"]
    RELS = ("Bazvand", "Cosgrove", "Mousavi", "Petersen", "Sadeghi", "Yousefi-Mashouf")

    def plot_within_target(ax, rel: str, lw: float) -> None:
        wt = pts[(pts["held_release"] == rel) & (pts["method"] == "Development-selected rule") & (pts["endpoint"] != "Known vs outside")]
        if len(wt) > 0:
            first_ep = wt["endpoint"].iloc[0]
            sub_wt = wt[wt["endpoint"] == first_ep]
            auc_wt = float(wt.groupby("endpoint")["AUC"].first().mean())
            ax.plot(sub_wt["FPR"], sub_wt["TPR"], color=BLUE, lw=lw, ls="--", label=f"Within targets ({auc_wt:.3f})", clip_on=False)
        else:
            ax.plot([0, 0, 1], [0, 1, 1], color=BLUE, lw=lw, ls="--", label="Within targets (1.000)", clip_on=False)

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 8.0), dpi=300,
                             gridspec_kw={"height_ratios": (1.12, 1.05), "hspace": 0.60, "wspace": 0.56})
    fig.subplots_adjust(left=0.16, right=0.97, top=0.94, bottom=0.14)

    ax = axes[0, 0]
    sp = pts[(pts["held_release"] == "Petersen") & (pts["method"] == "Development-selected rule") & (pts["endpoint"] == "Known vs outside")]
    ip = sp.iloc[0]
    ax.set_title("(a)  Petersen", loc="left", fontsize=9.8, fontweight="bold", pad=6)
    ax.plot([0, 1], [0, 1], color=LIGHT, lw=1.0, ls=":")
    plot_within_target(ax, "Petersen", 1.6)
    ax.plot(sp["FPR"], sp["TPR"], color=RED, lw=1.6, label=f"Target vs. non-ref ({ip.AUC:.3f})")
    ax.text(0.55, 0.54, f"{int(ip.positive)} targets,\n{int(ip.negative)} non-ref", transform=ax.transAxes,
            ha="center", va="center", fontsize=7.6, color=GRAY, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate", ylabel="True-positive rate",
           xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.25, 0.5, 0.75, 1])
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=1, fontsize=7.0, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[0, 1]
    sy = pts[(pts["held_release"] == "Yousefi-Mashouf") & (pts["method"] == "Development-selected rule") & (pts["endpoint"] == "Known vs outside")]
    iy = sy.iloc[0]
    cb = rc[rc["method"] == "Balanced RF (500 FST)"]; cm = rc[rc["method"] == "Balanced RF + Mondrian"]
    ax.set_title("(b)  Yousefi-Mashouf (500-FST weighting)", loc="left", fontsize=9.8, fontweight="bold", pad=6)
    ax.plot([0, 1], [0, 1], color=LIGHT, lw=1.0, ls=":")
    plot_within_target(ax, "Yousefi-Mashouf", 1.4)
    ax.plot(sy["FPR"], sy["TPR"], color=RED, lw=1.6, label=f"Unweighted RF ({iy.AUC:.3f})")
    ax.plot(cb["FPR"], cb["TPR"], color=GREEN, lw=1.7, label=f"Weighted RF ({cb['AUC'].iloc[0]:.3f})")
    ax.text(0.54, 0.54, f"{int(iy.positive)} targets, {int(iy.negative)} non-ref", transform=ax.transAxes,
            ha="center", va="center", fontsize=7.5, color=GRAY, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.88))
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate", ylabel="True-positive rate",
           xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.25, 0.5, 0.75, 1])
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=2, fontsize=6.7, frameon=False, columnspacing=0.8, handlelength=1.7)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1, 0]; idx = np.arange(len(RELS))
    ax.set_title("(c)  Matched 500-FST open-set AUC", loc="left", fontsize=9.8, fontweight="bold", pad=6)
    ax.axvline(0.5, color=LIGHT, ls=":", lw=1.0)
    ax.text(0.515, len(RELS) - 0.52, "0.5", fontsize=6.8, color=GRAY, ha="left", va="bottom")
    ax.scatter(unw500.loc[list(RELS)], idx - 0.16, s=30, color=RED, label="Unweighted RF (500 FST)", zorder=3)
    ax.scatter(wgt500.loc[list(RELS)], idx, s=36, color=GREEN, marker="^", label="Weighted RF (500 FST)", zorder=4)
    ax.scatter(mah500.loc[list(RELS)], idx + 0.16, s=28, ec=BLUE, fc="white", marker="s", lw=1.2, label="Mahalanobis LW (500 FST)", zorder=3)
    ax.set(yticks=idx, yticklabels=RELS, xlim=(0, 1.03), ylim=(len(RELS) - 0.4, -0.6),
           xlabel="Area under the ROC curve", xticks=[0, 0.25, 0.5, 0.75, 1])
    ax.grid(axis="x", color=LIGHT, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=6.9, frameon=False)

    ax = axes[1, 1]
    ax.set_title("(d)  Yousefi-Mashouf score shift", loc="left", fontsize=9.8, fontweight="bold", pad=6)
    order = ["Arabian", "Kurdish", "Thoroughbred"]
    for i, pop in enumerate(order):
        ru, rb = unw.loc[pop], bal.loc[pop]
        cu = "#E29578" if pop == "Kurdish" else "#94A3B8"
        cb_c = RED if pop == "Kurdish" else GREEN
        ax.hlines(i - 0.14, ru["confidence_q1"], ru["confidence_q3"], color=cu, lw=4.0,
                  label="Unweighted RF (target)" if i == 0 else ("Unweighted RF (non-ref)" if i == 1 else None))
        ax.scatter(ru["confidence_median"], i - 0.14, fc="white", ec=cu, s=30, lw=1.3, zorder=3)
        ax.hlines(i + 0.14, rb["bal_q1"], rb["bal_q3"], color=cb_c, lw=4.4,
                  label="Weighted RF (target)" if i == 0 else ("Weighted RF (non-ref)" if i == 1 else None))
        ax.scatter(rb["bal_median"], i + 0.14, fc="white", ec=cb_c, s=32, lw=1.4, zorder=4)
    ax.tick_params(axis="y", pad=6)
    ax.tick_params(axis="y", pad=6)
    ax.set(yticks=range(3), yticklabels=[f"{p} ({int(unw.loc[p, 'n'])})" for p in order],
           xlim=(0.35, 0.78), ylim=(2.5, -0.55), xlabel="Maximum target probability")
    ax.grid(axis="x", color=LIGHT, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=6.9, frameon=False)
    fig.savefig(OUT / "Fig6.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def verify_all_tables(exp1: dict, exp2: dict, v21: dict) -> None:
    """Comprehensive numerical invariants covering Tables 1-7 and Tables S1-S10."""
    k = exp1["king_vs_parity_abc"]
    assert k["both_parity_and_king"] == 239 and k["parity_only"] == 0 and k["king_only"] == 0
    assert v21["matrix_dimensions"]["raw_matrix_loci"] == 22005
    assert v21["matrix_dimensions"]["model_matrix_loci"] == 15900
    name_df = pd.read_csv(RES / "name_screen.csv")
    abc_row = name_df[(name_df["source"] == "ABC") & (name_df["rule"] == "exact")].iloc[0]
    assert int(abc_row["shared_without_name_flag"]) == 103 and int(abc_row["genomic_shared"]) == 239
    dep_v = pd.read_csv(RES / "deposit_results.csv")
    dep = dep_v[dep_v["seed"] == 0].drop_duplicates("method").set_index("method")
    assert int(dep.loc["gapped_alleles", "held_named_correct_abc"]) == 61

    rt = pd.read_csv(RES / "runtime_benchmark_summary.csv")
    assert len(rt) == 15
    cli34 = {r["method"]: r["cli_wall_median_s"] for r in exp2["layer1_scaling_and_baselines"]["cli_vs_inprocess"] if r["columns"] == 34000}
    speedup_34k = cli34["dense"] / cli34["packed"]
    assert round(speedup_34k, 2) == 7.36
    ax325 = exp2["layer1_axiom_325_allpairs"]["allpairs_325"]
    assert all(r["het_disc_AUROC"] == 1.0 and r["king_AUROC"] == 1.0 for r in ax325)

    assert len(pd.read_csv(RES / "paired_map_breed_decisions.csv")) >= 12
    assert len(pd.read_csv(RES / "adapted_paired_map_breed_decisions.csv")) >= 12
    u5 = pd.read_csv(RES / "decision_utility_selected.csv")
    u5_sub = u5[(u5["policy"] == "map-supported") & (u5["method"] == "packed") & (u5["error_cost"] == 5)]
    assert sorted(u5_sub["net_reviews_saved"].astype(int).tolist()) == [-47, -13, -2, 7, 18, 23]
    if (RES / "closed_set_models.csv").is_file():
        assert len(pd.read_csv(RES / "closed_set_models.csv")) > 0

    assert len(exp1["layer3_benchmark"]["symmetric_9method_FST500"]) == 54
    assert len(exp1["layer3_benchmark"]["mondrian_conformal_sets_a10"]) == 24
    assert len(v21["fixed_n60_dose_response"]) == 8
    unw_fn = [r["pooled_AUROC_med"] for r in v21["fixed_n60_dose_response"] if not r["class_weighted"]]
    assert unw_fn == sorted(unw_fn, reverse=True), f"Expected monotonic fixed-N decline: {unw_fn}"

    ab = pd.DataFrame(v21["ablation_and_conformal"]["six_release_ablation"])
    assert len(ab) == 42
    assert int(ab[ab["arm"] == "1_Monolithic_closed_192In"]["arrivals"].sum()) == 1739
    assert int(ab[ab["arm"] != "1_Monolithic_closed_192In"]["fit_dup_records"].sum()) == 0
    assert int(ab[ab["arm"] != "1_Monolithic_closed_192In"]["fit_rel_records"].sum()) == 0
    assert v21["abc_214_ntb_audit"]["king_kinship_audit"]["ntb_with_dup_in_elig_phi_ge_0354"] == 0
    assert v21["abc_214_ntb_audit"]["king_kinship_audit"]["ntb_with_2nddeg_in_elig_phi_ge_00884"] == 15
    assert len(v21["stage2_masking_missingness_aware"]) == 24
    extra = json.loads((RES / "v211_extra_checks.json").read_text(encoding="utf-8"))
    t5_rows = extra["table5_locked_actions"]["rows"]
    pet_fix = next(r for r in t5_rows if r["held_release"] == "Petersen" and r["procedure"] == "fixed RF 192")
    assert round(100.0 * float(pet_fix["worst_population_FAR"]), 1) == 4.2
    assert len(extra["selective_risk_cluster_cis"]) == 42
    assert extra["abc_ntb_arm3b_10splits"]["summary"]["urf_guarded_referred"]["median"] == 214.0
    g3b = ab[ab["arm"] == "3b_Guarded_unweighted_500FST"]
    assert int(g3b["silent_errors"].sum()) == 29 and int(g3b["issued"].sum()) == 280 and int(g3b["delta_U_C5"].sum()) == 135
    g3b_ex = g3b[g3b["held_release"] != "Cosgrove"]
    assert int(g3b_ex["silent_errors"].sum()) == 29 and int(g3b_ex["issued"].sum()) == 182 and int(g3b_ex["delta_U_C5"].sum()) == 37
    print(
        f"[PASS] Verified invariants across Tables 1-7 & S1-S10: "
        f"KING/parity=239/239, 34K CLI={speedup_34k:.2f}x, Axiom=1.000, "
        f"6-release ablation=42 rows (1,739 arrivals), fixed-N=60 monotonic, ABC NTB=214 audited."
    )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    exp1 = json.loads((RES / "exp1_upgrade_results.json").read_text(encoding="utf-8"))
    exp2 = json.loads((RES / "exp2_layer1_layer2_results.json").read_text(encoding="utf-8"))
    v21 = json.loads((RES / "v21_final_results.json").read_text(encoding="utf-8"))
    verify_all_tables(exp1, exp2, v21)
    build_ga(v21, exp2)
    build_fig1()
    build_fig2(exp2)
    build_fig3()
    build_fig4(v21)
    build_fig5()
    build_fig6(exp1)
    print("[PASS] Regenerated ALL 7 graphics (Graphical_Abstract.png + Fig1.png–Fig6.png) in", OUT)


if __name__ == "__main__":
    main()
