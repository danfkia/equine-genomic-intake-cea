"""Render held-release ROC diagnostics from released aggregate scores and curve points."""

import numpy as np

from plot_main_figures import BLUE, GRAY, GREEN, INK, LIGHT, RED, plt, save, table, title

SELECTED = "Development-selected rule"
FIXED = "Fixed RF, 192 SNPs"
OUTSIDE = "Known vs outside"
RELEASES = ("Bazvand", "Cosgrove", "Mousavi", "Petersen", "Sadeghi", "Yousefi-Mashouf")


def check_aggregate_auc(points):
    summary_indices = []
    for key, group in points.groupby(["held_release", "method", "endpoint"], sort=False):
        if group[["AUC", "positive", "negative"]].nunique().ne(1).any():
            raise ValueError(f"Inconsistent summary values for {key}")
        x = group.FPR.to_numpy()
        y = group.TPR.to_numpy()
        if not (np.all(np.diff(x) >= 0) and np.all(np.diff(y) >= 0)):
            raise ValueError(f"Nonmonotone curve for {key}")
        if not np.allclose([x[0], y[0], x[-1], y[-1]], [0, 0, 1, 1]):
            raise ValueError(f"Missing ROC endpoints for {key}")
        integrated = np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2)
        row = group.iloc[0]
        if not np.isclose(integrated, row.AUC, atol=1e-8, rtol=0):
            raise ValueError(f"Curve integral differs from recorded AUC for {key}")
        summary_indices.append(row.name)
    return points.loc[summary_indices]


def roc_panel(axis, points, release, letter):
    subset = points.loc[points.held_release.eq(release) & points.method.eq(SELECTED)]
    target_breeds = subset.loc[subset.endpoint.ne(OUTSIDE)]
    if set(target_breeds.endpoint) != {"Arabian", "Thoroughbred"} or not target_breeds.AUC.eq(1).all():
        raise ValueError(f"Unexpected breed-specific ROC in {release}")
    roc = subset.loc[subset.endpoint.eq(OUTSIDE)]
    info = roc.iloc[0]
    title(axis, letter, release)
    axis.plot([0, 1], [0, 1], color=LIGHT, linewidth=1, linestyle=":", zorder=1)
    axis.plot([0, 0, 1], [0, 1, 1], color=BLUE, linewidth=1.6, linestyle="--",
              label="Within targets, AUC 1.000", clip_on=False)
    axis.plot(roc.FPR, roc.TPR, color=RED, linewidth=1.6,
              label=f"Target vs. outside, AUC {info.AUC:.3f}")
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate", ylabel="True-positive rate")
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
    location = ("center right", (1.0, .31)) if letter == "a" else ("upper left", (0.025, .95))
    axis.legend(loc=location[0], bbox_to_anchor=location[1], fontsize=7.0, handlelength=1.4,
                handletextpad=0.4)
    axis.text(0.97, 0.52, f"{int(info.positive)} targets, {int(info.negative)} outsiders",
              fontsize=7.4, transform=axis.transAxes, ha="right", color=GRAY)


def summary_panel(axis, summary):
    title(axis, "c", "Open-set AUC by release")
    values = summary.loc[summary.endpoint.eq(OUTSIDE)].pivot(
        index="held_release", columns="method", values="AUC"
    ).loc[list(RELEASES)]
    indices = np.arange(len(values))
    axis.axvline(0.5, color=LIGHT, linestyle=":", linewidth=1, zorder=1)
    axis.scatter(values[SELECTED], indices - 0.12, s=27, color=RED, label="Development-selected")
    axis.scatter(values[FIXED], indices + 0.12, s=29, edgecolor=INK, facecolor="white",
                 marker="s", label="Fixed 192-SNP forest")
    axis.set(yticks=indices, yticklabels=values.index, xlim=(0, 1.03), ylim=(len(values) - 0.45, -0.62),
             xlabel="Area under the ROC curve")
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axis.grid(axis="x")
    axis.legend(loc="upper left", bbox_to_anchor=(0, -0.19), ncol=2, fontsize=7.2,
                handletextpad=0.2, columnspacing=0.95)


def diagnostic_panel(axis, diagnostics, pairs, pooled):
    title(axis, "d", "Yousefi-Mashouf scores")
    order = ["Arabian", "Kurdish", "Thoroughbred"]
    diagnostics = diagnostics.set_index("population").loc[order]
    pair_auc = pairs.auc @ pairs.target_n / pairs.target_n.sum()
    if (int(pooled.positive) != pairs.target_n.sum()
            or not pairs.outside_n.eq(pooled.negative).all()
            or round(pair_auc, 3) != round(pooled.AUC, 3)):
        raise ValueError("Yousefi-Mashouf subgroup values do not reconcile to the pooled ROC")
    axis.set(yticks=range(len(order)),
             yticklabels=[f"{label} ({int(diagnostics.loc[label, 'n'])})" for label in order],
             xlim=(0.33, 0.8), ylim=(len(order) - 0.55, -0.5),
             xlabel="Maximum target probability")
    for i, row in enumerate(diagnostics.itertuples()):
        color = RED if row.Index == "Kurdish" else GREEN
        axis.hlines(i, row.confidence_q1, row.confidence_q3, color=color, linewidth=4)
        axis.scatter(row.confidence_median, i, color="white", edgecolor=color, s=32,
                     linewidth=1.3, zorder=3)
    axis.grid(axis="x")
    axis.text(0, -0.19, "Point: median. Bar: middle 50% of scores.", transform=axis.transAxes,
              fontsize=7.2, color=GRAY, va="top")


def main():
    points = table("results/roc.csv")
    summary = check_aggregate_auc(points)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.35), layout="constrained",
                             gridspec_kw={"height_ratios": (1.18, 1)})
    roc_panel(axes[0, 0], points, "Petersen", "a")
    roc_panel(axes[0, 1], points, "Yousefi-Mashouf", "b")
    summary_panel(axes[1, 0], summary)
    diagnostic_panel(
        axes[1, 1],
        table("rejection/source_tables/yousefi_score_diagnostic.csv"),
        table("rejection/source_tables/yousefi_auc_by_target.csv"),
        summary.loc[summary.held_release.eq("Yousefi-Mashouf")
                    & summary.method.eq(SELECTED) & summary.endpoint.eq(OUTSIDE)].iloc[0],
    )
    save(fig, 6)
    print(f"Verified the numerical integrals of {len(summary)} ROC curves and wrote Fig6.")


if __name__ == "__main__":
    main()

