"""Three descriptive charts. Functions return figures and never write image files."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def chart_city_bar(tickets):
    frame = tickets.copy()
    frame["resolution_hours"] = pd.to_numeric(frame.resolution_hours, errors="coerce")
    frame = frame[frame.city.isin(["Bengaluru", "Delhi", "Hyderabad", "Mumbai"])]
    means = frame.groupby("city").resolution_hours.mean().reindex(["Bengaluru", "Delhi", "Hyderabad", "Mumbai"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(means.index, means.values, color="#df2a2f")
    ax.set_title("4-city mean resolution range: %.2f–%.2f hours" % (means.min(), means.max()))
    ax.set_ylabel("Mean hours")
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    values = pd.to_numeric(tickets.resolution_hours, errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(values, bins=30, color="#e4771b", edgecolor="white")
    ax.set_title("Closed ticket resolution distribution (n=%d)" % len(values))
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Ticket count")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    numeric = features.select_dtypes(include="number").drop(columns=["subscriber_id"], errors="ignore")
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr.columns)), corr.columns, fontsize=7)
    ax.set_title("Subscriber feature correlations (%d fields)" % len(corr.columns))
    fig.colorbar(image, ax=ax, shrink=.8)
    fig.tight_layout()
    return fig
