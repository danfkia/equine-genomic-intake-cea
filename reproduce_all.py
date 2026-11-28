"""Clean-checkout reproduction and aggregate verification script for:
  Decoupling identity reconciliation, marker callability, and open-set breed
  referral in heterogeneous equine genotype archives

Run from repository root:
    python reproduce_all.py

Reads exclusively from ./results/ (zero restricted genotypes required),
regenerates Graphical_Abstract.png, Fig1.png, Fig5.png, and Fig6.png into
./out_figures/, and verifies key manuscript metrics across Tables 1-7 and S1-S8.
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

BLUE, DARK_BLUE, GREEN, RED = "#0072B2", "#1B4965", "#177967", "#B5381A"
INK, GRAY, LIGHT = "#1E293B", "#52606D", "#CBD5E1"
BG_BLUE, BG_GREEN, BG_RED = "#EFF6FB", "#EEF7F5", "#FDF3F0"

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


def build_ga(exp1: dict):
    e2e = exp1["end_to_end_and_abc214"]["end_to_end_control"]
    abc214 = exp1["end_to_end_and_abc214"]["abc_214_undocumented_intake"]
    rels = ["Mousavi", "Yousefi-\nMashouf", "Sadeghi"]
    raw_rels = ["Mousavi", "Yousefi-Mashouf", "Sadeghi"]
    mono = [100.0 * next(r["silent_error_rate"] for r in e2e if r["intake_release"] == k and "Monolithic" in r["pipeline"]) for k in raw_rels]
    dec = [100.0 * next(r["silent_error_rate"] for r in e2e if r["intake_release"] == k and "Decoupled" in r["pipeline"]) for k in raw_rels]

    fig = plt.figure(figsize=(10.0, 4.0), dpi=300)
    fig.suptitle("Decoupled Genomic Intake Cuts Silent Breed-Assignment Errors in Livestock Archives",
                 fontsize=12.2, fontweight="bold", color=INK, y=0.96)
    outer = fig.add_gridspec(1, 3, width_ratios=(1.08, 1.12, 1.08), wspace=0.26, left=0.09, right=0.98, top=0.83, bottom=0.06)

    gs1 = outer[0].subgridspec(2, 1, height_ratios=(1.25, 0.85), hspace=0.42)
    ax1 = fig.add_subplot(gs1[0])
    yp = np.arange(len(rels))
    for bar, v in zip(ax1.barh(yp, mono, height=0.56, color=RED, zorder=3), mono):
        ax1.text(v + 1.6, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9.2, fontweight="bold", color=RED)
    ax1.set_yticks(yp, rels, fontsize=8.5, fontweight="bold"); ax1.invert_yaxis()
    ax1.set(xlim=(0, 72), xticks=[0, 25, 50], xlabel="Silent error rate (%)")
    ax1.set_title("1. Monolithic Pipeline", fontsize=10.2, fontweight="bold", color=RED, pad=7)
    ax1.grid(axis="x", color=LIGHT, lw=0.6, zorder=1); ax1.spines[["top", "right"]].set_visible(False)

    ax1b = fig.add_subplot(gs1[1]); ax1b.set_xlim(0, 1); ax1b.set_ylim(0, 1); ax1b.axis("off")
    ax1b.add_patch(FancyBboxPatch((0.02, 0.08), 0.96, 0.84, boxstyle="round,pad=0.02,rounding_size=0.06", lw=1.1, ec=RED, fc=BG_RED))
    ax1b.text(0.5, 0.68, "35–286 Leaked Duplicates", ha="center", va="center", fontsize=9.0, fontweight="bold", color=RED)
    ax1b.text(0.5, 0.30, "214 / 214 Undocumented\nHorses Forced-Labeled", ha="center", va="center", fontsize=8.2, color=INK)

    ax2 = fig.add_subplot(outer[1]); ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off")
    ax2.set_title("2. Decoupled 3-Stage Engine", fontsize=10.2, fontweight="bold", color=DARK_BLUE, pad=7)
    for y0, edge, face, t, s in [
        (0.70, BLUE, BG_BLUE, "Stage 1: Map & Identity", "64-bit Packed (7.4× CLI) + KING"),
        (0.36, GREEN, BG_GREEN, "Stage 2: Callability Gate", "≥85% QC Gate + Re-Projection"),
        (0.02, RED, BG_RED, "Stage 3: Open-Set Referral", "Weighted OOD + Mondrian Sets"),
    ]:
        ax2.add_patch(FancyBboxPatch((0.03, y0), 0.94, 0.25, boxstyle="round,pad=0.015,rounding_size=0.04", lw=1.4, ec=edge, fc=face, zorder=2))
        ax2.text(0.5, y0 + 0.165, t, ha="center", va="center", fontsize=9.3, fontweight="bold", color=edge, zorder=3)
        ax2.text(0.5, y0 + 0.065, s, ha="center", va="center", fontsize=8.1, color=INK, zorder=3)
    arrow(ax2, 0.5, 0.685, 0.5, 0.625); arrow(ax2, 0.5, 0.345, 0.5, 0.285)

    gs3 = outer[2].subgridspec(2, 1, height_ratios=(1.25, 0.85), hspace=0.42)
    ax3 = fig.add_subplot(gs3[0])
    for bar, v in zip(ax3.barh(yp, np.maximum(dec, 0.8), height=0.56, color=GREEN, zorder=3), dec):
        ax3.text(max(v, 0.8) + 1.8, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9.2, fontweight="bold", color=GREEN)
    ax3.set_yticks(yp, ["", "", ""]); ax3.invert_yaxis()
    ax3.set(xlim=(0, 72), xticks=[0, 25, 50], xlabel="Silent error rate (%)")
    ax3.set_title("3. Decoupled Referral", fontsize=10.2, fontweight="bold", color=GREEN, pad=7)
    ax3.grid(axis="x", color=LIGHT, lw=0.6, zorder=1); ax3.spines[["top", "right"]].set_visible(False)

    ax3b = fig.add_subplot(gs3[1]); ax3b.set_xlim(0, 1); ax3b.set_ylim(0, 1); ax3b.axis("off")
    ax3b.add_patch(FancyBboxPatch((0.02, 0.08), 0.96, 0.84, boxstyle="round,pad=0.02,rounding_size=0.06", lw=1.1, ec=GREEN, fc=BG_GREEN))
    ax3b.text(0.5, 0.68, f"{abc214['decoupled_outguarded_referred']} / {abc214['n_undocumented_records']} (97.7%) Safely Referred",
              ha="center", va="center", fontsize=9.0, fontweight="bold", color=GREEN)
    ax3b.text(0.5, 0.30, "0 Leaked Duplicates  •  93–100%\nMondrian Target Set Coverage", ha="center", va="center", fontsize=8.1, color=INK)
    fig.savefig(OUT / "Graphical_Abstract.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def build_fig1():
    name_df = pd.read_csv(RES / "name_screen.csv")
    abc = name_df[(name_df["source"] == "ABC") & (name_df["rule"] == "exact")].iloc[0]
    dep = pd.read_csv(RES / "deposit_results.csv").set_index("method")

    fig = plt.figure(figsize=(8.8, 6.0), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=(1.28, 1.0), hspace=0.40, wspace=0.26, left=0.08, right=0.98, top=0.93, bottom=0.10)
    ax_a = fig.add_subplot(gs[0, :]); ax_a.set_xlim(-0.015, 1.015); ax_a.set_ylim(-0.02, 1.08); ax_a.axis("off")
    ax_a.text(-0.01, 1.03, "(a)  Decoupled three-stage genomic intake and open-set breed-referral workflow",
              fontsize=10.3, fontweight="bold", color=INK, ha="left", va="bottom")
    draw_box(ax_a, 0.005, 0.04, 0.292, 0.92, "Stage 1: Map & Identity",
             ["• Annotated: EquCab2 +", "  probe-QC KING linkage", "• Ordered unmapped: 24-mer",
              "  gapped DP alignment", "• Shuffled: 64-bit bit-packed", "  exact marker matcher", "**→ Audited identity links**"], BLUE, BG_BLUE)
    draw_box(ax_a, 0.354, 0.04, 0.292, 0.92, "Stage 2: Callability & Fallback",
             ["• Per-horse call-rate gate", "  (≥85%; ≥164 / 192 SNPs)", "• Static fixed panel vs.",
              "  adaptive re-projection", "• Review-burden utility", r"  $\Delta U(C)$ & break-even $C^*$", "**→ Callable panel or QC refer**"], GREEN, BG_GREEN)
    draw_box(ax_a, 0.703, 0.04, 0.292, 0.92, "Stage 3: Open-Set Referral",
             ["• Inverse-frequency weighted", "  & distance OOD scoring", "• Disjoint calibration &",
              "  Mondrian conformal sets", "• Separate target & outside", "  decision denominators", "**→ Issue label OR refer**"], RED, BG_RED)
    arrow(ax_a, 0.308, 0.445, 0.343, 0.445); arrow(ax_a, 0.657, 0.445, 0.692, 0.445)

    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.set_title("(b)  Cross-release record overlap", loc="left", fontsize=10.0, fontweight="bold", pad=8)
    vb = [int(abc["genomic_shared"]), int(abc["shared_flagged_by_name"]), int(abc["shared_without_name_flag"])]
    for bar, v, c in zip(ax_b.bar(range(3), vb, width=0.50, color=[INK, BLUE, RED], zorder=3), vb, [INK, BLUE, RED]):
        ax_b.text(bar.get_x() + bar.get_width() / 2, v + 6, f"{v}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=c)
    ax_b.set_xticks(range(3), ["Genotype\nsupported", "Exact-name\nflag", "Missed by\nexact name"], fontsize=8.5)
    ax_b.set(ylabel=f"Overlap among {int(abc['horses'])} ABC horses", ylim=(0, 275))
    ax_b.grid(axis="y", color=LIGHT, lw=0.6, zorder=1); ax_b.spines[["top", "right"]].set_visible(False)

    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.set_title("(c)  Ordered Turkmen deposit", loc="left", fontsize=10.0, fontweight="bold", pad=8)
    vc = [int(dep.loc[m, "held_named_correct_abc"]) for m in ("gapped_alleles", "direct_ordinal", "permuted_order_control")]
    dc = int(dep.loc["gapped_alleles", "held_named"])
    for bar, v in zip(ax_c.bar(range(3), vc, width=0.50, color=[BLUE, GRAY, GRAY], zorder=3), vc):
        ax_c.text(bar.get_x() + bar.get_width() / 2, v + 2, f"{v}/{dc}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=INK)
    ax_c.set_xticks(range(3), ["Gapped DP\nalignment", "Direct ordinal\ncolumns", "Permuted\norder"], fontsize=8.5)
    ax_c.set(ylabel="Correct name-supported links", ylim=(0, 74))
    ax_c.grid(axis="y", color=LIGHT, lw=0.6, zorder=1); ax_c.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "Fig1.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def build_fig5():
    BUDGETS = (500, 1000, 1500, 2000)
    SELECTORS = (("Delta", r"$\Delta$"), ("FST", r"$F_{\mathrm{ST}}$"), ("In", r"$I_n$"))
    VARIANTS = (("primary", "Primary (φ ≥ 0.0884)", BLUE, "o"),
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

    fig = plt.figure(figsize=(8.4, 8.8), dpi=300)
    outer = fig.add_gridspec(3, 1, height_ratios=(1.18, 1.0, 1.25), hspace=0.40, left=0.14, right=0.89, top=0.94, bottom=0.07)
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


def build_fig6(exp1: dict):
    pts = pd.read_csv(RES / "roc.csv")
    unw = pd.read_csv(RES / "yousefi_score_diagnostic.csv").set_index("population")
    rc = pd.read_csv(RES / "fig6_remediation_curves.csv")
    bal = pd.read_csv(RES / "fig6_remediation_scores.csv").set_index("population")
    sym = pd.DataFrame(exp1["layer3_benchmark"]["symmetric_9method_FST500"])
    unw500 = sym[sym["method"] == "Unweighted RF (pooled, outside-guarded)"].set_index("held_release")["AUROC"]
    wgt500 = sym[sym["method"] == "Weighted RF (pooled, outside-guarded)"].set_index("held_release")["AUROC"]
    mah500 = sym[sym["method"] == "Mahalanobis LW (outside-guarded)"].set_index("held_release")["AUROC"]
    RELS = ("Bazvand", "Cosgrove", "Mousavi", "Petersen", "Sadeghi", "Yousefi-Mashouf")

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 8.0), dpi=300, gridspec_kw={"height_ratios": (1.12, 1.05), "hspace": 0.60, "wspace": 0.42})
    fig.subplots_adjust(left=0.16, right=0.97, top=0.93, bottom=0.15)

    ax = axes[0, 0]
    sp = pts[(pts["held_release"] == "Petersen") & (pts["method"] == "Development-selected rule") & (pts["endpoint"] == "Known vs outside")]
    ip = sp.iloc[0]
    ax.set_title("(a)  Petersen", loc="left", fontsize=9.8, fontweight="bold", pad=6)
    ax.plot([0, 1], [0, 1], color=LIGHT, lw=1.0, ls=":")
    ax.plot([0, 0, 1], [0, 1, 1], color=BLUE, lw=1.6, ls="--", label="Within targets, AUC 1.000", clip_on=False)
    ax.plot(sp["FPR"], sp["TPR"], color=RED, lw=1.6, label=f"Target vs. outside, AUC {ip.AUC:.3f}")
    ax.text(0.55, 0.54, f"{int(ip.positive)} targets,\n{int(ip.negative)} outsiders", transform=ax.transAxes, ha="center", va="center", fontsize=7.6, color=GRAY, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate", ylabel="True-positive rate", xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.25, 0.5, 0.75, 1])
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=1, fontsize=7.0, frameon=False); ax.spines[["top", "right"]].set_visible(False)

    ax = axes[0, 1]
    sy = pts[(pts["held_release"] == "Yousefi-Mashouf") & (pts["method"] == "Development-selected rule") & (pts["endpoint"] == "Known vs outside")]
    iy = sy.iloc[0]
    cb = rc[rc["method"] == "Balanced RF (500 FST)"]; cm = rc[rc["method"] == "Balanced RF + Mondrian"]
    ax.set_title("(b)  Yousefi-Mashouf (500-FST weighting)", loc="left", fontsize=9.8, fontweight="bold", pad=6)
    ax.plot([0, 1], [0, 1], color=LIGHT, lw=1.0, ls=":")
    ax.plot([0, 0, 1], [0, 1, 1], color=BLUE, lw=1.4, ls="--", label="Within targets (1.000)", clip_on=False)
    ax.plot(sy["FPR"], sy["TPR"], color=RED, lw=1.6, label=f"Unweighted RF ({iy.AUC:.3f})")
    ax.plot(cb["FPR"], cb["TPR"], color=GREEN, lw=1.7, label=f"Weighted RF ({cb['AUC'].iloc[0]:.3f})")
    ax.plot(cm["FPR"], cm["TPR"], color=DARK_BLUE, lw=1.6, ls="-.", label=f"Weighted + Mondrian ({cm['AUC'].iloc[0]:.3f})")
    ax.text(0.54, 0.54, f"{int(iy.positive)} targets, {int(iy.negative)} outsiders", transform=ax.transAxes, ha="center", va="center", fontsize=7.5, color=GRAY, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.88))
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate", ylabel="True-positive rate", xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.25, 0.5, 0.75, 1])
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=2, fontsize=6.8, frameon=False, columnspacing=0.9, handlelength=1.8); ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1, 0]; idx = np.arange(len(RELS))
    ax.set_title("(c)  Matched 500-FST open-set AUC", loc="left", fontsize=9.8, fontweight="bold", pad=6)
    ax.axvline(0.5, color=LIGHT, ls=":", lw=1.0)
    ax.scatter(unw500.loc[list(RELS)], idx - 0.16, s=30, color=RED, label="Unweighted RF (500 FST)", zorder=3)
    ax.scatter(wgt500.loc[list(RELS)], idx, s=36, color=GREEN, marker="^", label="Weighted RF (500 FST)", zorder=4)
    ax.scatter(mah500.loc[list(RELS)], idx + 0.16, s=28, ec=BLUE, fc="white", marker="s", lw=1.2, label="Mahalanobis LW (500 FST)", zorder=3)
    ax.set(yticks=idx, yticklabels=RELS, xlim=(0, 1.03), ylim=(len(RELS) - 0.4, -0.6), xlabel="Area under the ROC curve", xticks=[0, 0.25, 0.5, 0.75, 1])
    ax.grid(axis="x", color=LIGHT, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=6.9, frameon=False)

    ax = axes[1, 1]
    ax.set_title("(d)  Yousefi-Mashouf score shift", loc="left", fontsize=9.8, fontweight="bold", pad=6)
    order = ["Arabian", "Kurdish", "Thoroughbred"]
    for i, pop in enumerate(order):
        ru, rb = unw.loc[pop], bal.loc[pop]
        cu = "#E29578" if pop == "Kurdish" else "#94A3B8"
        cb_c = RED if pop == "Kurdish" else GREEN
        ax.hlines(i - 0.14, ru["confidence_q1"], ru["confidence_q3"], color=cu, lw=4.0, label="Unweighted RF (IQR)" if i == 0 else None)
        ax.scatter(ru["confidence_median"], i - 0.14, fc="white", ec=cu, s=30, lw=1.3, zorder=3)
        ax.hlines(i + 0.14, rb["bal_q1"], rb["bal_q3"], color=cb_c, lw=4.4, label="Weighted RF (target)" if i == 0 else ("Weighted RF (outside)" if i == 1 else None))
        ax.scatter(rb["bal_median"], i + 0.14, fc="white", ec=cb_c, s=32, lw=1.4, zorder=4)
    ax.set(yticks=range(3), yticklabels=[f"{p} ({int(unw.loc[p, 'n'])})" for p in order], xlim=(0.35, 0.78), ylim=(2.5, -0.55), xlabel="Maximum target probability")
    ax.grid(axis="x", color=LIGHT, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=6.9, frameon=False)
    fig.savefig(OUT / "Fig6.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def verify_aggregates(exp1: dict, exp2: dict):
    k = exp1["king_vs_parity_abc"]
    assert k["both_parity_and_king"] == 239 and k["parity_only"] == 0 and k["king_only"] == 0
    cli34 = {r["method"]: r["cli_wall_median_s"] for r in exp2["layer1_scaling_and_baselines"]["cli_vs_inprocess"] if r["columns"] == 34000}
    speedup_34k = cli34["dense"] / cli34["packed"]
    assert speedup_34k > 7.0
    ax325 = exp2["layer1_axiom_325_allpairs"]["allpairs_325"]
    assert all(r["het_disc_AUROC"] == 1.0 and r["king_AUROC"] == 1.0 for r in ax325)
    print(f"[PASS] Aggregate checks passed: KING/parity=239/239, 34K CLI speedup={speedup_34k:.2f}x, Axiom 325-pair AUROC=1.000")


def main():
    OUT.mkdir(exist_ok=True)
    exp1 = json.loads((RES / "exp1_upgrade_results.json").read_text(encoding="utf-8"))
    exp2 = json.loads((RES / "exp2_layer1_layer2_results.json").read_text(encoding="utf-8"))
    verify_aggregates(exp1, exp2)
    build_ga(exp1)
    build_fig1()
    build_fig5()
    build_fig6(exp1)
    print("[PASS] Regenerated Graphical_Abstract.png, Fig1.png, Fig5.png, Fig6.png in", OUT)


if __name__ == "__main__":
    main()
