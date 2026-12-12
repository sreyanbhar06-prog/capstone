"""Produce reproducible statistical evidence from cleaned tickets and agents."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
TICKETS = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
CLOSED = TICKETS[TICKETS.resolution_hours.astype(str).str.strip() != ""].copy()
CLOSED["resolution_hours"] = CLOSED.resolution_hours.astype(float)
CLOSED["created_at"] = pd.to_datetime(CLOSED.created_at)
VALUES = CLOSED.resolution_hours.to_numpy()


def save_descriptives():
    s = pd.Series(VALUES)
    d = [{"metric": "n", "value": len(s)}, {"metric": "mean", "value": s.mean()},
         {"metric": "median", "value": s.median()}, {"metric": "std_sample", "value": s.std(ddof=1)},
         {"metric": "std_population", "value": s.std(ddof=0)}, {"metric": "skew", "value": s.skew()},
         {"metric": "q1", "value": s.quantile(.25)}, {"metric": "q3", "value": s.quantile(.75)}]
    pd.DataFrame(d).to_csv(OUT / "descriptives.csv", index=False)
    q1, q3 = s.quantile(.25), s.quantile(.75)
    iqr = q3 - q1
    outliers = [
        {"method": "IQR", "parameter": 1.0, "count": int((s > q3 + 1.0 * iqr).sum())},
        {"method": "IQR", "parameter": 1.5, "count": int((s > q3 + 1.5 * iqr).sum())},
        {"method": "IQR", "parameter": 3.0, "count": int((s > q3 + 3.0 * iqr).sum())},
        {"method": "z-score", "parameter": 3, "count": int((np.abs((VALUES - VALUES.mean()) / VALUES.std(ddof=0)) > 3).sum())},
    ]
    pd.DataFrame(outliers).to_csv(OUT / "outliers.csv", index=False)


def save_sampling():
    population_mean = VALUES.mean()
    pop_share = CLOSED.city.value_counts(normalize=True)
    samples = []
    srs = CLOSED.sample(400, random_state=7)
    strat = CLOSED.groupby("city", group_keys=False).sample(frac=400 / len(CLOSED), random_state=7)
    conv = CLOSED.sort_values(["city", "ticket_id"]).head(400)
    for name, frame in [("srs", srs), ("stratified", strat), ("convenience", conv)]:
        share = frame.city.value_counts(normalize=True).reindex(pop_share.index, fill_value=0)
        samples.append({"method": name, "n": len(frame), "mean_error": abs(frame.resolution_hours.mean() - population_mean),
                        "city_tvd": 0.5 * abs(share - pop_share).sum()})
    pd.DataFrame(samples).to_csv(OUT / "sampling.csv", index=False)
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(VALUES, size=50, replace=True).mean() for _ in range(500)])
    sd = VALUES.std(ddof=0) / np.sqrt(50)
    with open(OUT / "clt.json", "w") as f:
        json.dump({"empirical_sd_of_means": float(means.std(ddof=1)), "theoretical_se": float(sd),
                   "ratio": float(means.std(ddof=1) / sd), "skew_of_means": float(stats.skew(means)),
                   "skew_of_population": float(stats.skew(VALUES))}, f, indent=2)


def save_tests():
    rows = []
    alpha = 0.05

    def append(test_id, desc, statistic, df, p):
        rows.append({"test_id": test_id, "description": desc, "statistic": statistic, "df": df,
                     "p_value": p, "decision": "reject_H0" if p < alpha else "fail_to_reject_H0"})

    n = len(VALUES); mean = VALUES.mean(); sd = VALUES.std(ddof=1)
    t1 = (mean - 24) / (sd / np.sqrt(n))
    append("T1", "One-sample mean resolution time versus 24 hours", t1, n - 1,
           2 * stats.t.sf(abs(t1), n - 1))

    weekday = CLOSED.loc[CLOSED.created_at.dt.dayofweek < 5, "resolution_hours"].to_numpy()
    weekend = CLOSED.loc[CLOSED.created_at.dt.dayofweek >= 5, "resolution_hours"].to_numpy()
    t2 = (weekday.mean() - weekend.mean()) / np.sqrt(weekday.var(ddof=1) / len(weekday) + weekend.var(ddof=1) / len(weekend))
    append("T2", "Weekday versus weekend mean resolution time", t2, len(weekday) + len(weekend) - 2,
           2 * stats.t.sf(abs(t2), len(weekday) + len(weekend) - 2))

    agents = pd.read_csv("data/agents.csv")
    differences = (agents.hours_before - agents.hours_after).to_numpy()
    t3 = differences.mean() / (differences.std(ddof=1) / np.sqrt(len(differences)))
    append("T3", "Paired agent hours before versus after", t3, len(differences) - 1,
           2 * stats.t.sf(abs(t3), len(differences) - 1))

    metro = CLOSED[CLOSED.city.isin(["Bengaluru", "Delhi", "Hyderabad", "Mumbai"])]
    groups = [g.resolution_hours.to_numpy() for _, g in metro.groupby("city")]
    f_stat, p4 = stats.f_oneway(*groups)
    append("T4", "ANOVA of resolution time across four metro cities", f_stat, len(groups) - 1, p4)

    table = pd.crosstab(metro.city, metro.channel)
    chi2, p5, df5, _ = stats.chi2_contingency(table, correction=False)
    append("T5", "City and channel independence", chi2, df5, p5)
    pd.DataFrame(rows).to_csv(OUT / "hypothesis_tests.csv", index=False)


def save_intervals_and_errors():
    city_rows = []
    for city in ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]:
        v = CLOSED.loc[CLOSED.city == city, "resolution_hours"].to_numpy()
        m, n, s = v.mean(), len(v), v.std(ddof=1)
        margin = stats.t.ppf(.975, n - 1) * s / np.sqrt(n)
        city_rows.append({"city": city, "n": n, "mean": m, "ci_low": m - margin, "ci_high": m + margin})
    pd.DataFrame(city_rows).to_csv(OUT / "confidence_intervals.csv", index=False)

    rows = []
    for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        shifted = VALUES - VALUES.mean() + true_mean
        rng = np.random.default_rng(11)
        critical = stats.t.ppf(.975, sample_size - 1)
        reject = 0
        for _ in range(2000):
            sample = rng.choice(shifted, size=sample_size, replace=True)
            t_value = (sample.mean() - 24) / (sample.std(ddof=1) / np.sqrt(sample_size))
            reject += abs(t_value) > critical
        rows.append({"true_mean": true_mean, "sample_size": sample_size, "rejection_rate": reject / 2000})
    pd.DataFrame(rows).to_csv(OUT / "error_rates.csv", index=False)


def main():
    save_descriptives(); save_sampling(); save_tests(); save_intervals_and_errors()
    print("Wrote statistical evidence for %s closed tickets" % len(CLOSED))


if __name__ == "__main__":
    main()
