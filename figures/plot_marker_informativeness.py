"""Draw marker-ranking overlap and stability using only released aggregate counts."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from plot_main_figures import BLUE, GREEN, INK, RED, save, table, title

BUDGETS = (500, 1000, 1500, 2000)
SELECTORS = (
    ("Delta", r"$\Delta$"),
    ("FST", r"$F_{\mathrm{ST}}$"),
    ("In", r"$I_n$"),
)
MEMBERSHIP = (
    (1, r"$\Delta$"),
    (2, r"$F_{\mathrm{ST}}$"),
    (4, r"$I_n$"),
    (3, r"$\Delta, F_{\mathrm{ST}}$"),
    (5, r"$\Delta, I_n$"),
    (6, r"$F_{\mathrm{ST}}, I_n$"),
    (7, "All three"),
)
VARIANTS = (
    ("primary", "Primary", BLUE, "o"),
    ("kinship_0177", "Kinship ≥ 0.177", GREEN, "s"),
    ("duplicates_only", "Duplicate-only", RED, "^"),
)


def balanced_petersen():
    balanced = table("results/marker_intersections.csv")
    selected = balanced.loc[
        balanced.held_release.eq("Petersen")
        & balanced.references_per_breed.eq(30)
        & balanced.draw.eq(0)
    ]
    counts = selected.pivot(index="nominal_SNPs", columns="membership", values="SNPs")
    counts = counts.loc[list(BUDGETS), [code for code, _ in MEMBERSHIP]].to_numpy(dtype=int)
    for bit in (1, 2, 4):
        columns = [idx for idx, (code, _) in enumerate(MEMBERSHIP) if code & bit]
        if not np.array_equal(counts[:, columns].sum(axis=1), BUDGETS):
            raise ValueError("Balanced intersection counts disagree with nominal budgets")
    return counts


def three_way_full_fit():
    overlap = table("results/full_fit_rank_overlap.csv")
    df = overlap.loc[
        overlap.status.eq("complete")
        & overlap.original_budget.isin(BUDGETS)
    ].copy()
    df["mask"] = df["mask"].astype(int)
    groups = ["source", "variant", "original_budget"]
    for key, part in df.groupby(groups, sort=False):
        budget = key[-1]
        masks = part.set_index("mask")["count"]
        if len(masks) != 7 or set(masks.index) != set(range(1, 8)):
            raise ValueError(f"Missing exclusive membership for {key}")
        if any(int(masks.loc[[code for code in masks.index if code & bit]].sum()) != budget
               for bit in (1, 2, 4)):
            raise ValueError(f"Intersection counts disagree with the nominal budget for {key}")
    triple = df.loc[df["mask"].eq(7)].copy()
    triple["fraction"] = triple["count"] / triple.original_budget
    return triple


def stability_at_500(sources):
    stability = table("results/rank_agreement_with_primary.csv")
    selected = stability.loc[stability.nominal_SNPs.eq(500)].copy()
    columns = [(variant, selector) for variant, _, _, _ in VARIANTS[1:]
               for selector, _ in SELECTORS]
    counts = selected.pivot(
        index="held_release", columns=["sensitivity", "ranking"], values="shared_loci"
    ).loc[sources, columns].to_numpy(dtype=int)
    if np.any(counts < 0) or np.any(counts > 500) or len(selected) != counts.size:
        raise ValueError("Unexpected counts or incomplete coverage for ranking stability")
    return counts


def annotated_grid(ax, counts, fractions, rows, columns):
    heat = ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(columns)), labels=columns)
    ax.set_yticks(range(len(rows)), labels=rows)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(len(columns) + 1) - .5, minor=True)
    ax.set_yticks(np.arange(len(rows) + 1) - .5, minor=True)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.grid(which="minor", color="white", linewidth=1.25)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (i, j), value in np.ndenumerate(counts):
        ax.text(j, i, f"{value:,}", ha="center", va="center",
                color="white" if fractions[i, j] >= .58 else INK, fontsize=9)
    return heat


def main():
    petersen = balanced_petersen()
    overlap = three_way_full_fit()
    sources = sorted(overlap.source.unique())
    if len(sources) != 6:
        raise ValueError("Expected the six held releases with all three reference breeds")
    stability = stability_at_500(sources)
    fig = plt.figure(figsize=(7.2, 8.0), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=(1.05, 1.07, 1.23))

    ax = fig.add_subplot(grid[0])
    title(ax, "a", "Exclusive membership of the ranked lists")
    ax.set_ylabel("Top SNPs per list")
    annotated_grid(
        ax, petersen, petersen / np.asarray(BUDGETS)[:, None],
        [f"{budget:,}" for budget in BUDGETS],
        [label for _, label in MEMBERSHIP],
    )

    ax = fig.add_subplot(grid[1])
    title(ax, "b", "Three-way overlap across held releases")
    x = np.arange(len(BUDGETS))
    for (variant, label, color, marker), offset in zip(VARIANTS, (-.13, 0, .13)):
        arm = overlap.loc[overlap.variant.eq(variant)]
        grouped = arm.groupby("original_budget")["fraction"]
        if (grouped.count() != len(sources)).any():
            raise ValueError(f"Incomplete held releases for {variant}")
        summary = grouped.agg(["min", "median", "max"]).loc[list(BUDGETS)]
        median = summary["median"].to_numpy()
        ax.errorbar(
            x + offset, median,
            yerr=np.vstack((median - summary["min"], summary["max"] - median)),
            color=color, marker=marker, lw=1.15, ms=4, capsize=2.5, label=label,
        )
    ax.set(
        xticks=x, xticklabels=[f"{budget:,}" for budget in BUDGETS],
        xlabel="Top SNPs per list", ylabel="In all three lists", ylim=(.69, .91),
    )
    ax.grid(axis="y")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.legend(loc="upper left", ncol=3)

    ax = fig.add_subplot(grid[2])
    title(ax, "c", "Loci shared with each primary top-500 list")
    columns = [stat + "\n" + (cutoff if selector == "FST" else "")
               for cutoff in ("Kinship ≥ 0.177", "Duplicate-only")
               for selector, stat in SELECTORS]
    heat = annotated_grid(ax, stability, stability / 500, sources, columns)
    ax.axvline(2.5, color="white", linewidth=3)
    colorbar = fig.colorbar(heat, ax=fig.axes[::2], shrink=.85, pad=.025)
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    colorbar.set_label("Share of nominal list size")
    save(fig, 5)


if __name__ == "__main__":
    main()

