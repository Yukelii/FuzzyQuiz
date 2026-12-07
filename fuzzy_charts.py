"""Charts that show every step of the fuzzy decision.

Each function takes the data from ``fuzzy_engine.explain_difficulty`` and
returns the finished picture as PNG bytes, so the screen can show it and
the download button can hand out the very same file.
"""

import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from fuzzy_engine import (
    accuracy,
    difficulty,
    output_sets,
    response_time,
)

# Colours kept in one place so every chart looks the same
COLOURS = {
    "low": "#3b82f6",
    "medium": "#f59e0b",
    "high": "#ef4444",
    "fast": "#3b82f6",
    "moderate": "#f59e0b",
    "slow": "#ef4444",
    "easy": "#22c55e",
    "medium_out": "#f59e0b",
    "hard": "#ef4444",
}

ACCURACY_COLOURS = ["#3b82f6", "#f59e0b", "#ef4444"]
TIME_COLOURS = ["#3b82f6", "#f59e0b", "#ef4444"]
OUTPUT_COLOURS = ["#22c55e", "#f59e0b", "#ef4444"]

LINE_COLOUR = "#111827"
FILL_COLOUR = "#6366f1"


def _png(figure):
    """Turn a finished figure into PNG bytes."""

    buffer = io.BytesIO()

    figure.savefig(
        buffer, format="png", dpi=140, bbox_inches="tight", facecolor="white"
    )

    plt.close(figure)

    buffer.seek(0)

    return buffer.getvalue()


def _style(axis, title, xlabel, ylabel):
    axis.set_title(title, fontsize=12, fontweight="bold")
    axis.set_xlabel(xlabel, fontsize=10)
    axis.set_ylabel(ylabel, fontsize=10)
    axis.set_ylim(-0.05, 1.15)
    axis.grid(True, linestyle=":", alpha=0.4)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def _membership_curve(axis, universe, term_mf, label, colour, value=None):
    """Draw one membership set, plus a marker where the learner landed."""

    axis.plot(universe, term_mf, colour, linewidth=2.4, label=label)
    axis.fill_between(universe, term_mf, color=colour, alpha=0.12)

    if value is not None:
        degree = float(np.interp(value, universe, term_mf))
        axis.plot(
            [value], [degree], "o", color=LINE_COLOUR, markersize=7, zorder=5
        )
        axis.annotate(
            f"{degree:.2f}",
            (value, degree),
            textcoords="offset points",
            xytext=(6, 8),
            fontsize=9,
            fontweight="bold",
            color=LINE_COLOUR,
        )


def accuracy_chart(steps):
    """The three accuracy sets with the learner's accuracy marked."""

    figure, axis = plt.subplots(figsize=(7, 4))

    for term, colour in zip(["low", "medium", "high"], ACCURACY_COLOURS):
        _membership_curve(
            axis,
            accuracy.universe,
            accuracy[term].mf,
            f"{term} ({steps['accuracy_membership'][term]:.2f})",
            colour,
            steps["accuracy"],
        )

    axis.axvline(
        steps["accuracy"],
        color=LINE_COLOUR,
        linestyle="--",
        linewidth=1.4,
        label=f"accuracy = {steps['accuracy']:.1f}",
    )

    _style(axis, "Step 2 - Accuracy membership functions", "Accuracy (%)", "Degree of truth")
    axis.legend(loc="upper right", fontsize=8, frameon=False)

    return _png(figure)


def response_time_chart(steps):
    """The three response-time sets with the learner's time marked."""

    figure, axis = plt.subplots(figsize=(7, 4))

    for term, colour in zip(["fast", "moderate", "slow"], TIME_COLOURS):
        _membership_curve(
            axis,
            response_time.universe,
            response_time[term].mf,
            f"{term} ({steps['time_membership'][term]:.2f})",
            colour,
            steps["capped_time"],
        )

    axis.axvline(
        steps["capped_time"],
        color=LINE_COLOUR,
        linestyle="--",
        linewidth=1.4,
        label=f"avg. time = {steps['capped_time']:.1f}s",
    )

    _style(
        axis,
        "Step 3 - Response-time membership functions",
        "Average time per question (seconds)",
        "Degree of truth",
    )
    axis.legend(loc="upper right", fontsize=8, frameon=False)

    return _png(figure)


def rule_chart(steps):
    """Nine bars, one per rule, at the strength each rule fired."""

    rules = steps["rules"]

    names = [
        f"R{rule['number']}: {rule['accuracy_term']} + {rule['time_term']}"
        f" -> {rule['output_term']}"
        for rule in rules
    ]
    strengths = [rule["strength"] for rule in rules]

    figure, axis = plt.subplots(figsize=(7, 5))

    bars = axis.barh(
        names, strengths, color=FILL_COLOUR, alpha=0.85
    )

    for bar, strength in zip(bars, strengths):
        axis.text(
            strength + 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{strength:.2f}",
            va="center",
            fontsize=8,
            fontweight="bold",
        )

    axis.set_title("Step 5 - Rule firing strength", fontsize=12, fontweight="bold")
    axis.set_xlabel("Firing strength (the smaller of the two conditions)", fontsize=10)
    axis.set_xlim(0, 1.15)
    axis.grid(True, axis="x", linestyle=":", alpha=0.4)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

    return _png(figure)


def clipped_chart(steps):
    """Easy / Medium / Hard shapes cut to the strength their rule fired."""

    term_strength, clipped, _ = output_sets(
        steps["accuracy"], steps["capped_time"]
    )

    figure, axis = plt.subplots(figsize=(7, 4))

    for term, colour in zip(["easy", "medium", "hard"], OUTPUT_COLOURS):
        axis.plot(
            difficulty.universe,
            difficulty[term].mf,
            colour,
            linewidth=1.2,
            linestyle="--",
            alpha=0.55,
            label=f"{term} (full set)",
        )
        axis.fill_between(
            difficulty.universe,
            clipped[term],
            color=colour,
            alpha=0.45,
            label=f"{term} (clipped at {term_strength[term]:.2f})",
        )

    _style(
        axis,
        "Step 6 - Output sets after clipping",
        "Difficulty output (0 = easy, 100 = hard)",
        "Degree of truth",
    )
    axis.legend(loc="upper right", fontsize=8, frameon=False)

    return _png(figure)


def aggregation_chart(steps):
    """All three clipped shapes merged into one area, plus the centroid."

    The learner's accuracy and average time also go in the title, so every
    downloaded picture says what input produced it.
    """

    _, _, aggregated = output_sets(steps["accuracy"], steps["capped_time"])

    figure, axis = plt.subplots(figsize=(7, 4))

    axis.fill_between(
        difficulty.universe,
        aggregated,
        color=FILL_COLOUR,
        alpha=0.45,
        label="Aggregated output area (rule strength)",
    )
    axis.plot(difficulty.universe, aggregated, FILL_COLOUR, linewidth=2)

    axis.axvline(
        steps["defuzzified"],
        color=LINE_COLOUR,
        linestyle="--",
        linewidth=1.5,
        label=f"centroid = {steps['defuzzified']:.2f}",
    )

    _style(
        axis,
        "Step 7 - Aggregated output and defuzzified score",
        "Difficulty output (0 = easy, 100 = hard)",
        "Degree of truth",
    )

    axis.text(
        0.02,
        0.94,
        f"accuracy {steps['accuracy']:.1f}% | avg. time {steps['capped_time']:.1f}s",
        transform=axis.transAxes,
        fontsize=8,
        va="top",
        color="#374151",
    )
    axis.legend(loc="upper right", fontsize=8, frameon=False)

    return _png(figure)


def band_chart(steps):
    """The score placed on the Easy / Medium / Hard zones."""

    easy_cutoff, medium_cutoff = steps["band_cutoffs"]

    figure, axis = plt.subplots(figsize=(7, 2.6))

    axis.fill_between([0, easy_cutoff], 0, 1, color="#22c55e", alpha=0.35)
    axis.fill_between([easy_cutoff, medium_cutoff], 0, 1, color="#f59e0b", alpha=0.35)
    axis.fill_between([medium_cutoff, 100], 0, 1, color="#ef4444", alpha=0.35)

    axis.text(easy_cutoff / 2, 0.72, "Easy", ha="center", fontsize=11, fontweight="bold")
    axis.text(
        (easy_cutoff + medium_cutoff) / 2, 0.72, "Medium",
        ha="center", fontsize=11, fontweight="bold",
    )
    axis.text(
        (medium_cutoff + 100) / 2, 0.72, "Hard",
        ha="center", fontsize=11, fontweight="bold",
    )

    axis.axvline(steps["defuzzified"], color=LINE_COLOUR, linewidth=2.5)
    axis.annotate(
        f"{steps['defuzzified']:.2f} = {steps['band']}",
        (steps["defuzzified"], 0.28),
        textcoords="offset points",
        xytext=(0, 0),
        ha="center",
        fontsize=10,
        fontweight="bold",
        color=LINE_COLOUR,
    )

    axis.set_xlim(0, 100)
    axis.set_ylim(0, 1)
    axis.set_yticks([])
    axis.set_xlabel("Defuzzified difficulty score", fontsize=10)
    axis.set_title("Step 8 - Which band the score lands in", fontsize=12, fontweight="bold")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_visible(False)

    return _png(figure)
