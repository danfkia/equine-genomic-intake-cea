"""Compare archived breed decisions with referring every eligible horse for review."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
ERROR_COSTS = [0, 1, 2, 5, 10, 20]
KEY = ["source", "seed", "policy", "method"]
COUNTS = ["eligible", "known", "outside", "correct_issued", "wrong_breed_issued",
          "known_referred", "outside_accepted", "outside_rejected"]


def bridge_counts() -> pd.DataFrame:
    files = {"fixed": "paired_map_breed_decisions.csv",
             "map-supported": "adapted_paired_map_breed_decisions.csv"}
    frames = []
    for policy, filename in files.items():
        frame = pd.read_csv(ROOT / "bridge" / filename)
        frame["policy"] = policy
        frames.append(frame[KEY + COUNTS])
    counts = pd.concat(frames, ignore_index=True).sort_values(KEY)
    if counts.duplicated(KEY).any() or counts[COUNTS].isna().any().any():
        raise ValueError("Bridge conditions must have unique keys and complete outcomes.")
    if counts[COUNTS].lt(0).any().any() or (counts[COUNTS] % 1 != 0).any().any():
        raise ValueError("Outcomes must be nonnegative whole horses.")
    same_queries = counts.groupby(["source", "seed"])[["eligible", "known", "outside"]].nunique()
    if not same_queries.eq(1).all().all() or counts.eligible.le(0).any():
        raise ValueError("Policies must use the same nonempty query groups.")
    if not counts.known.add(counts.outside).equals(counts.eligible):
        raise ValueError("Eligible total differs from known plus outside.")
    if not (counts.correct_issued + counts.wrong_breed_issued + counts.known_referred).equals(counts.known):
        raise ValueError("Known outcomes must partition all target horses.")
    if not (counts.outside_accepted + counts.outside_rejected).equals(counts.outside):
        raise ValueError("Outside outcomes must partition all outside horses.")

    counts["referred"] = counts.known_referred + counts.outside_rejected
    counts["wrong_issued"] = counts.wrong_breed_issued + counts.outside_accepted
    counts["reviews_avoided"] = counts.eligible - counts.referred
    if not counts.reviews_avoided.equals(counts.correct_issued + counts.wrong_issued):
        raise ValueError("Every avoided review must correspond to one issued breed label.")

    counts["break_even_error_cost"] = counts.reviews_avoided / counts.wrong_issued.where(counts.wrong_issued > 0)
    counts["break_even_status"] = "finite"
    counts.loc[counts.wrong_issued.eq(0), "break_even_status"] = "observed gain at all finite costs"
    counts.loc[counts.reviews_avoided.eq(0), "break_even_status"] = "identical to refer-all at every cost"
    return counts


def plot_scenarios(scenarios: pd.DataFrame) -> None:
    panel = scenarios[(scenarios.policy == "map-supported") & (scenarios.method == "packed")]
    sources = sorted(panel.source.unique())
    colors = ["#276C95", "#BB592D", "#177967"]
    markers = ["o", "s", "^"]
    fig, axes = plt.subplots(1, len(sources), figsize=(8.2, 4.0), sharey=True, squeeze=False)
    for axis, source in zip(axes[0], sources):
        subset = panel[(panel.source == source) & (panel.error_cost <= 10)]
        axis.set_title(f"{source}  ·  {int(subset.eligible.iloc[0])} horses", loc="left", fontsize=11)
        for idx, (seed, points) in enumerate(subset.groupby("seed")):
            axis.plot(points.error_cost, points.net_reviews_per_100, label=f"Draw {seed}",
                      color=colors[idx], marker=markers[idx], markersize=4, linewidth=1.5)
        axis.axhline(0, color="#303030", linestyle="--", linewidth=1.0, label="Refer all")
        axis.set_xticks([0, 2, 5, 10])
        axis.set_xlim(-0.25, 10.25)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#dddddd", linewidth=0.6)
        axis.set_axisbelow(True)
    axes[0, 0].set_ylabel("Net review units saved\nper 100 eligible horses")
    fig.supxlabel("Assumed cost per wrong breed label (review units)", y=0.04, fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=4, frameon=False, fontsize=9)
    fig.subplots_adjust(top=0.80, bottom=0.21, left=0.12, right=0.98, wspace=0.14)
    for extension in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"decision_utility.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    counts = bridge_counts()
    scenarios = counts.merge(pd.DataFrame({"error_cost": ERROR_COSTS}), how="cross")
    scenarios["policy_cost"] = scenarios.referred + scenarios.error_cost * scenarios.wrong_issued
    scenarios["net_reviews_saved"] = scenarios.eligible - scenarios.policy_cost
    scenarios["net_reviews_per_100"] = 100 * scenarios.net_reviews_saved / scenarios.eligible
    plot_scenarios(scenarios)
    counts.to_csv(ROOT / "decision_utility_summary.csv", index=False, float_format="%.8g")
    scenarios.to_csv(ROOT / "decision_utility.csv", index=False, float_format="%.8g")
    scenarios.loc[scenarios.error_cost.eq(5)].to_csv(
        ROOT / "decision_utility_selected.csv", index=False, float_format="%.8g"
    )


if __name__ == "__main__":
    main()
