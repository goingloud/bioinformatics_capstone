"""Group statistics and a summary figure for the MSIT ERP measures.

For each measure (N2, P3, LSP), a paired t-test of hard against
easy across people, a Welch t-test of that effect between APOE e4 carriers and
non-carriers, and one bar chart. Like processing.py, it takes data in and hands
results back; run.py saves them.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import stats

from processing import CONDITIONS, MEASURES
from subject import Subject

# Colours for easy and hard and the chart's ink.
CONDITION_COLORS = {"easy": "#2a78d6", "hard": "#eb6834"}  # blue and orange
MUTED = "#898781"  # grey


def measures_table(subjects: list[Subject]) -> pd.DataFrame:
    """One row per person: APOE e4 count (0-2), then each ERP measure, e.g. "p3_easy" (µV)."""
    rows = []
    for subject in subjects:
        row = {"sub_id": subject.sub_id, "apoe_e4": subject.apoe_e4}
        row.update(subject.erp_measures)  # add n2_easy, p3_easy, ...
        rows.append(row)
    return pd.DataFrame(rows).set_index("sub_id")


def statistics(subjects: list[Subject]) -> pd.DataFrame:
    """Paired t-test of hard vs easy for each measure, one row per measure.

    Columns: number of people, mean easy and hard (µV), mean difference (hard - easy),
    t, p, and Cohen's dz (mean difference / SD of the differences).
    """
    table = measures_table(subjects)
    rows = []
    for measure in MEASURES:
        easy, hard = table[f"{measure}_easy"], table[f"{measure}_hard"]
        difference = hard - easy
        result = stats.ttest_rel(hard, easy)
        rows.append(
            {
                "measure": measure,
                "n": len(table),
                "mean_easy": easy.mean(),
                "mean_hard": hard.mean(),
                "difference": difference.mean(),
                "t": result.statistic,
                "p": result.pvalue,
                "dz": difference.mean() / difference.std(ddof=1),
                # use the sample standard deviation by dividing the sum of
                # squared deviations by N - 1 instead of N.
            }
        )
    return pd.DataFrame(rows)


def apoe_comparison(subjects: list[Subject]) -> pd.DataFrame:
    """Welch t-test of the conflict effect (hard - easy) between APOE e4 carriers and not.

    A carrier has at least one e4 allele. Welch's test doesn't assume the two groups
    have equal variance, which suits their unequal sizes. One row per measure; t and p
    are empty when either group has fewer than 2 people.
    """
    table = measures_table(subjects)
    carrier = table["apoe_e4"] >= 1
    rows = []
    for measure in MEASURES:
        difference = table[f"{measure}_hard"] - table[f"{measure}_easy"]
        carriers = difference[carrier]
        non_carriers = difference[~carrier]  # ~ means "not"
        if len(carriers) >= 2 and len(non_carriers) >= 2:
            t, p = stats.ttest_ind(carriers, non_carriers, equal_var=False)
        else:
            t, p = np.nan, np.nan
        rows.append(
            {
                "measure": measure,
                "n_carriers": len(carriers),
                "n_non_carriers": len(non_carriers),
                "effect_carriers": carriers.mean(),
                "effect_non_carriers": non_carriers.mean(),
                "t": t,
                "p": p,
            }
        )
    return pd.DataFrame(rows)


def figure(subjects: list[Subject]) -> Figure:
    """Bar chart of mean easy and hard voltage per measure, with each person on top.

    Bars are group means with standard-error whiskers; the grey dots and lines are each
    person's easy and hard values, joined because they come from the same person.
    """
    table = measures_table(subjects)
    measures = list(MEASURES)
    labels = []
    for measure in measures:
        labels.append(measure.upper())
    x = np.arange(len(measures))
    width = 0.38
    offsets = {"easy": -width / 2, "hard": width / 2}

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for condition in CONDITIONS:
        columns = []
        for measure in measures:
            columns.append(f"{measure}_{condition}")
        values = table[columns]
        if len(table) > 1:
            error = values.sem()  # standard error of the mean
        else:
            error = None  # one person has no spread
        ax.bar(
            x + offsets[condition],
            values.mean(),
            width=width,
            yerr=error,
            color=CONDITION_COLORS[condition],
            edgecolor="white",  # thin gap between the two bars of a measure
            linewidth=2,
            error_kw=dict(ecolor="#52514e", elinewidth=1.5, capsize=4),
            label=condition,
        )

    for i, measure in enumerate(measures):  # each person with easy joined to hard
        for _, person in table.iterrows():
            ax.plot(
                [i + offsets["easy"], i + offsets["hard"]],
                [person[f"{measure}_easy"], person[f"{measure}_hard"]],
                color=MUTED,
                linewidth=1,
                marker="o",
                markersize=4,
                alpha=0.6,
            )

    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks(x, labels)
    ax.set_ylabel("mean voltage (µV)")
    ax.set_title(f"ERP measures, easy vs hard (n = {len(table)})", loc="left")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors="#52514e")
    fig.tight_layout()
    return fig
