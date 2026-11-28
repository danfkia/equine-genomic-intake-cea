"""Render the four main figures from released aggregate tables.

Run with Python, matplotlib, NumPy and pandas. No individual records are read.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BLUE = "#0072B2"
RED = "#A64024"
GREEN = "#007650"
INK = "#222222"
GRAY = "#777777"
LIGHT = "#D8D8D8"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GRAY,
    "axes.axisbelow": True,
    "axes.labelcolor": INK,
    "grid.color": LIGHT,
    "grid.linewidth": 0.6,
    "legend.fontsize": 8.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})


def table(name):
    return pd.read_csv(ROOT / name)


def title(ax, letter, phrase):
    ax.set_title(f"({letter})  {phrase}", loc="left", fontweight="bold", pad=9)


def save(fig, number):
    for suffix in ("png", "pdf"):
        fig.savefig(HERE / f"Fig{number}.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)


def workflow():
    abc = table("name_screen.csv").query("source == 'ABC' and rule == 'exact'").iloc[0]
    deposit = table("deposit_results.csv").set_index("method")
    fig = plt.figure(figsize=(7.2, 4.95), layout="constrained")
    g = fig.add_gridspec(2, 2, height_ratios=(0.95, 1))
    ax = fig.add_subplot(g[0, :])
    ax.set_axis_off()
    title(ax, "a", "Genotype reconciliation and breed decisions")
    sections = [
        (0.012, "Inspect input", "Marker metadata\nCall completeness\nShared reference samples"),
        (0.349, "Resolve loci", "Use a supplied map\nAlign ordered markers\nSearch with shared samples"),
        (0.686, "Evaluate evidence", "Check record identity\nCheck panel callability\nIssue a label or refer"),
    ]
    for left, heading, detail in sections:
        ax.add_patch(FancyBboxPatch((left, 0.28), 0.30, 0.53, boxstyle="round,pad=0.01",
                                    facecolor="#F4F7FA", edgecolor="#6F889B",
                                    linewidth=0.8, transform=ax.transAxes))
        ax.text(left + 0.15, 0.71, heading, ha="center", va="center",
                fontweight="bold", transform=ax.transAxes)
        ax.text(left + 0.15, 0.47, detail, ha="center", va="center",
                linespacing=1.35, fontsize=8.5, transform=ax.transAxes)
    for left, right in ((0.318, 0.344), (0.655, 0.681)):
        ax.annotate("", xy=(right, 0.54), xytext=(left, 0.54),
                    xycoords="axes fraction",
                    arrowprops={"arrowstyle": "->", "lw": 1, "color": INK})
    ax.text(0.5, 0.09, "Identity and breed decisions use separate evidence rules.",
            ha="center", va="center", transform=ax.transAxes)

    a = fig.add_subplot(g[1, 0])
    title(a, "b", "Cross-release record overlap")
    totals = [abc.genomic_shared, abc.shared_flagged_by_name, abc.shared_without_name_flag]
    labels = ["Genotype\nsupported", "Exact-name\nflag", "No exact-name\nflag"]
    colors = [INK, BLUE, RED]
    for i, (n, color) in enumerate(zip(totals, colors)):
        a.bar(i, n, width=0.52, color=color)
        a.text(i, n + 5, f"{n:g}", ha="center", va="bottom", color=color)
    a.set_xticks(range(len(labels)), labels)
    a.set(ylim=(0, 275), ylabel=f"Overlap among {abc.horses:g} records")
    a.grid(axis="y")

    a = fig.add_subplot(g[1, 1])
    title(a, "c", "Ordered Turkmen deposit")
    comparisons = [
        ("Gapped\nalignment", "gapped_alleles"),
        ("Same-column\nposition", "direct_ordinal"),
        ("Permuted\norder", "permuted_gapped_control"),
    ]
    for i, (_, key) in enumerate(comparisons):
        row = deposit.loc[key]
        count = row.held_named_correct_abc
        a.bar(i, count, width=0.52, color=BLUE if i == 0 else GRAY)
        a.text(i, count + 1.2, f"{count:g}/{row.held_named:g}", ha="center", va="bottom")
    a.set_xticks(range(len(comparisons)), [x[0] for x in comparisons])
    a.set(ylim=(0, 76), ylabel="Correct name-supported links")
    a.grid(axis="y")
    save(fig, 1)


def anchor_budget():
    rows = table("anchor_budget_summary.csv")
    pairs = [
        ("ABC_Mousavi", "ABC / Mousavi"),
        ("ABC_Sadeghi", "ABC / Sadeghi"),
        ("BazvandExotic_Petersen", "Bazvand / Petersen"),
    ]
    budgets = [(10, 10), (14, 10), (14, 15), (18, 10),
               (18, 15), (22, 10), (22, 15), (30, 15)]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.05), sharex=True,
                             sharey=True, layout="constrained")
    for i, condition in enumerate(("primary", "severe")):
        for j, (key, label) in enumerate(pairs):
            ax = axes[i, j]
            selected = rows.loc[rows.pair.eq(key) & rows.condition.eq(condition)]
            n = selected.represented_per_setting.unique().item()
            letter = "abcdef"[i * 3 + j]
            title(ax, letter, f"{label}\n      {n} represented queries")
            for method, color, marker, offset in (
                ("packed", BLUE, "o", -0.13), ("multi", RED, "s", 0.13)
            ):
                selected_method = selected.loc[selected.method.eq(method)].set_index(
                    ["nfit", "nverify"]
                ).loc[budgets]
                x = np.arange(len(budgets)) + offset
                lo = 100 * selected_method.min_correct / n
                hi = 100 * selected_method.max_correct / n
                ax.vlines(x, lo, hi, lw=1.15, color=color)
                ax.plot(x, hi, ls="none", marker=marker, ms=3.8,
                        mfc=color, mec=color)
            ax.set_ylim(-5, 106)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(axis="y")
            ax.set_xticks(range(len(budgets)), [f"{fit}+{ver}" for fit, ver in budgets],
                          rotation=60, ha="right")
            if j == 0:
                ax.set_ylabel(f"{condition.capitalize()} recovery (%)")
    fig.supxlabel("Fitting + verification pairs", fontsize=9.5)
    handles = [
        Line2D([], [], ls="none", marker="o", color=BLUE, label="Packed exact"),
        Line2D([], [], ls="none", marker="s", color=RED, label="Multiple fingerprints"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
    save(fig, 2)


def bridge():
    paired = table("bridge/paired_map_breed_decisions.csv")
    adapted = table("bridge/adapted_paired_map_breed_decisions.csv")
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.95), sharex=True, layout="constrained")
    styles = [
        ("Fixed, recovered map", "packed", paired, BLUE, "o"),
        ("Fixed, known map", "oracle", paired, INK, "s"),
        ("Replacement panel", "packed", adapted, GREEN, "^"),
    ]
    fields = [
        ("panel_loci_mapped", "Panel loci mapped"),
        ("correct_issued", "Correct target labels"),
        ("outside_accepted", "Outside horses admitted"),
    ]
    for i, source in enumerate(("Mousavi", "Sadeghi")):
        for j, (field, label) in enumerate(fields):
            ax = axes[i, j]
            letter = "abcdef"[i * 3 + j]
            title(ax, letter, f"{source}")
            values, colors, markers = [], [], []
            for _, method, data, color, marker in styles:
                selected = data.loc[data.source.eq(source) & data.method.eq(method)]
                selected = selected.sort_values("seed")
                values.append(selected[field].to_numpy())
                colors.append(color)
                markers.append(marker)
            if field == "panel_loci_mapped":
                ax.axhline(164, ls="--", color=GRAY, lw=1)
                ax.text(1.47, 165, "164 calls per horse", ha="center", va="bottom",
                        fontsize=7.5, color=GRAY,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
                ax.set_ylim(95, 205)
                ax.set_yticks([100, 125, 150, 175, 200])
            else:
                denom = "known" if field == "correct_issued" else "outside"
                total = paired.loc[paired.source.eq(source), denom].unique().item()
                label = f"{label} / {total}"
                ax.set_ylim(-1.2, 30 if field == "correct_issued" else 19)
                ax.set_yticks([0, 10, 20, 30] if field == "correct_issued" else [0, 5, 10, 15])
            offset = np.array([-0.11, 0, 0.11])
            for seed, delta in enumerate(offset):
                ax.plot(np.arange(3) + delta, [arr[seed] for arr in values],
                        color=LIGHT, lw=0.7, zorder=1)
            for p, (arr, color, marker) in enumerate(zip(values, colors, markers)):
                ax.scatter(p + offset, arr, c=color, marker=marker, s=26, zorder=2)
            ax.set_ylabel(label)
            ax.set_xticks([0, 1, 2], ["Recovered", "Known", "Replaced"])
            ax.set_xlim(-0.35, 2.35)
            ax.grid(axis="y")
    handles = [
        Line2D([], [], ls="none", marker=marker, color=color, label=label)
        for label, _, _, color, marker in styles
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
    save(fig, 3)


def decision_outcomes():
    actions = table("targeted/damage_geometry_actions.csv")
    utility = table("decision_utility.csv").query(
        "policy == 'map-supported' and method == 'packed' and error_cost <= 10"
    )
    calls = table("rejection/locked_actions.csv").query("procedure == 'development-selected'")
    order = ["Bazvand", "Cosgrove", "Mousavi", "Petersen", "Sadeghi", "Yousefi-Mashouf"]
    calls = calls.set_index("held_release").loc[order].reset_index()
    fig = plt.figure(figsize=(7.2, 6.4), layout="constrained")
    g = fig.add_gridspec(2, 2, height_ratios=(1, 1.13))
    ax = fig.add_subplot(g[0, 0])
    title(ax, "a", "Matched missingness geometry")
    for j, source in enumerate(("Mousavi", "Sadeghi")):
        rows = actions.loc[actions.source.eq(source) & actions.method.eq("repair")]
        for i, geom in enumerate(("scattered", "block")):
            sel = rows.loc[rows.geometry.eq(geom)]
            for data, color, marker, shift in (
                (100 * sel.known_correct / sel.known, BLUE, "o", -0.10),
                (100 * sel.outside_accepted / sel.outside, RED, "s", 0.10),
            ):
                x = 2 * j + i + shift
                ax.plot([x, x], [data.min(), data.max()], color=color, lw=1.15)
                ax.plot(x, data.median(), marker=marker, color=color, ms=4.5)
    ax.set(ylim=(-3, 59), xlim=(-0.4, 3.4),
           ylabel="Share of corresponding group (%)")
    ax.set_xticks(range(4), ["Mousavi\nScattered", "Mousavi\nBlock",
                             "Sadeghi\nScattered", "Sadeghi\nBlock"])
    ax.grid(axis="y")
    small_legend = [
        Line2D([], [], ls="none", marker="o", color=BLUE, label="Correct target label"),
        Line2D([], [], ls="none", marker="s", color=RED, label="Outside admission"),
    ]
    ax.legend(handles=small_legend, loc="upper right", fontsize=7.5)

    ax = fig.add_subplot(g[0, 1])
    title(ax, "b", "Review burden")
    for source, subgroup in utility.groupby("source"):
        color = BLUE if source == "Mousavi" else RED
        for seed, draw in subgroup.groupby("seed"):
            draw = draw.sort_values("error_cost")
            ax.plot(draw.error_cost, draw.net_reviews_saved, color=color,
                    ls=["-", "--", ":"][seed], lw=1.25, label=source if seed == 0 else None)
    ax.axhline(0, color=INK, lw=0.65)
    ax.axvline(5, color=GRAY, lw=0.75, ls="-.")
    ax.set(xlabel="Cost per error (review units)",
           ylabel="Net savings (review units)")
    ax.grid(axis="y")
    ax.legend(loc="lower left", fontsize=7.5)

    ax = fig.add_subplot(g[1, 0])
    title(ax, "c", "Target horses")
    y = np.arange(len(calls))
    forced = 100 * calls.known_forced_accuracy
    correct = 100 * calls.known_correct_issue_rate
    ax.hlines(y, correct, forced, color=LIGHT, lw=1.0)
    ax.scatter(forced, y, marker="o", facecolor="white", edgecolor=INK, s=28,
               label="Correct forced label", zorder=3)
    ax.scatter(correct, y, marker="o", c=BLUE, s=25, label="Correct issued label", zorder=3)
    ax.set(yticks=y, yticklabels=[f"{a} ({b})" for a, b in zip(calls.held_release, calls.known)],
           xlim=(0, 105), ylim=(-1.5, len(y) - 0.45), xlabel="Share of target horses (%)")
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.legend(loc="upper center", fontsize=7.0, ncol=2, columnspacing=0.9,
              handletextpad=0.2)

    ax = fig.add_subplot(g[1, 1])
    title(ax, "d", "Outside horses")
    outside = 100 * calls.outside_false_acceptance
    ax.barh(y, outside, height=0.48, color=RED)
    for j, (rate, passed, total) in enumerate(zip(outside, calls.outside_accepted, calls.outside)):
        ax.text(rate + 0.65, j, f"{passed}/{total}", va="center", fontsize=8.0)
    ax.set(yticks=y, yticklabels=[], xlim=(0, 28),
           ylim=(-1.5, len(y) - 0.45), xlabel="Share given a target label (%)")
    ax.set_xticks(range(0, 26, 5))
    ax.invert_yaxis()
    ax.grid(axis="x")
    save(fig, 4)


if __name__ == "__main__":
    workflow()
    anchor_budget()
    bridge()
    decision_outcomes()

