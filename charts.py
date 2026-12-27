import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    closed = tickets[tickets["resolution_hours"].notna()]
    means = (
        closed[closed["city"].isin(METRO_CITIES)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )

    fig, ax = plt.subplots()
    ax.bar(means.index, means.values)
    ax.set_ylim(bottom=0)
    ax.set_title(
        f"Mean resolution time by city (highest: {means.idxmax()} {means.max():.1f}h)"
    )
    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution hours")
    return fig


def chart_resolution_hist(tickets):
    closed = tickets["resolution_hours"].dropna()

    fig, ax = plt.subplots()
    ax.hist(closed, bins=30)
    ax.set_title(f"Resolution time distribution (n={len(closed)})")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Ticket count")
    return fig


def chart_corr_heatmap(features):
    numeric = features.select_dtypes(include="number")
    corr = numeric.corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.columns)

    fig.colorbar(image, ax=ax)
    ax.set_title(f"Subscriber feature correlations ({len(corr.columns)} features)")
    fig.tight_layout()
    return fig