import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist


def test_city_bar_title_has_digit_and_axis_starts_at_zero():
    fig = chart_city_bar(pd.read_csv("data/clean/tickets.csv"))
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    assert ax.get_ylim()[0] == 0
    assert ax.get_legend() is None
    plt.close(fig)


def test_resolution_hist_title_and_bars():
    fig = chart_resolution_hist(pd.read_csv("data/clean/tickets.csv"))
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    assert len(ax.patches) > 5
    plt.close(fig)


def test_correlation_heatmap_title_has_digit():
    fig = chart_corr_heatmap(pd.read_csv("outputs/subscriber_features.csv"))
    assert any(ch.isdigit() for ch in fig.axes[0].get_title())
    plt.close(fig)
