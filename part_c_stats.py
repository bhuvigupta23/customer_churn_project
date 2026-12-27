
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

# Load closed tickets only.
tickets = pd.read_csv(DATA / "clean" / "tickets.csv")
closed = tickets[
    tickets["resolution_hours"].notna()
].copy()

values = closed["resolution_hours"].astype(float)
n = len(values)

# Task 1A: Descriptive statistics
descriptives = [
    ("n", n),
    ("mean", values.mean()),
    ("median", values.median()),
    ("std_sample", values.std(ddof=1)),
    ("std_population", values.std(ddof=0)),
    ("skew", values.skew()),
    ("q1", values.quantile(0.25)),
    ("q3", values.quantile(0.75)),
]

pd.DataFrame(
    descriptives, columns=["metric", "value"]
).to_csv(OUTPUTS / "descriptives.csv", index=False)

# Task 1B: Outlier counts
q1 = values.quantile(0.25)
q3 = values.quantile(0.75)
iqr = q3 - q1
population_std = values.std(ddof=0)
z_scores = (values - values.mean()) / population_std

outliers = []

for multiplier in [1.0, 1.5, 3.0]:
    upper_fence = q3 + multiplier * iqr
    count = int((values > upper_fence).sum())
    outliers.append((f"IQR", multiplier, count))

z_count = int((z_scores.abs() > 3).sum())
outliers.append(("z-score", 3, z_count))

pd.DataFrame(
    outliers, columns=["method", "parameter", "count"]
).to_csv(OUTPUTS / "outliers.csv", index=False)

print("Task 1 complete.")
print(pd.DataFrame(descriptives, columns=["metric", "value"]))
print(pd.DataFrame(outliers, columns=["method", "parameter", "count"]))


# ==========================================
# TASK 2: SAMPLING AND CENTRAL LIMIT THEOREM
# ==========================================

# 2A. Three sampling methods

population_mean = values.mean()
population_city_shares = closed["city"].value_counts(normalize=True)

# Simple random sample
srs = closed.sample(400, random_state=7)

# Stratified sample
stratified = closed.groupby(
    "city", group_keys=False
).sample(frac=400 / len(closed), random_state=7)

# Convenience sample
convenience = (
    closed.sort_values(["city", "ticket_id"])
    .head(400)
)

def sampling_metrics(sample):
    sample_city_shares = sample["city"].value_counts(normalize=True)

    all_cities = population_city_shares.index.union(
        sample_city_shares.index
    )

    city_tvd = 0.5 * sum(
        abs(
            sample_city_shares.get(city, 0)
            - population_city_shares.get(city, 0)
        )
        for city in all_cities
    )

    return (
        len(sample),
        abs(sample["resolution_hours"].mean() - population_mean),
        city_tvd
    )

sampling_results = []

for method, sample in [
    ("srs", srs),
    ("stratified", stratified),
    ("convenience", convenience)
]:
    n_sample, mean_error, city_tvd = sampling_metrics(sample)
    sampling_results.append(
        (method, n_sample, mean_error, city_tvd)
    )

pd.DataFrame(
    sampling_results,
    columns=["method", "n", "mean_error", "city_tvd"]
).to_csv(OUTPUTS / "sampling.csv", index=False)


# 2B. Central Limit Theorem simulation

rng = np.random.default_rng(42)
population_values = values.to_numpy()

sample_means = np.array([
    rng.choice(population_values, size=50, replace=True).mean()
    for _ in range(500)
])

theoretical_se = values.std(ddof=0) / np.sqrt(50)
empirical_sd = sample_means.std(ddof=1)

clt_results = {
    "empirical_sd_of_means": float(empirical_sd),
    "theoretical_se": float(theoretical_se),
    "ratio": float(empirical_sd / theoretical_se),
    "skew_of_means": float(pd.Series(sample_means).skew()),
    "skew_of_population": float(values.skew())
}

with open(OUTPUTS / "clt.json", "w", encoding="utf-8") as f:
    json.dump(clt_results, f, indent=4)

print("\nTask 2 complete.")
print(pd.DataFrame(
    sampling_results,
    columns=["method", "n", "mean_error", "city_tvd"]
))
print("\nCLT results:")
print(json.dumps(clt_results, indent=4))


# ==========================================
# TASK 3: HYPOTHESIS TESTS
# ==========================================

alpha = 0.05
test_results = []

def add_test(test_id, description, statistic, df, p_value):
    decision = (
        "reject_H0" if p_value < alpha
        else "fail_to_reject_H0"
    )
    test_results.append((
        test_id, description, float(statistic),
        df, float(p_value), decision
    ))


# T1: One-sample t-test
x = values.to_numpy()
n1 = len(x)
mean1 = np.mean(x)
sd1 = np.std(x, ddof=1)

t1 = (mean1 - 24) / (sd1 / np.sqrt(n1))
p1 = 2 * stats.t.sf(abs(t1), df=n1 - 1)

add_test(
    "T1",
    "One-sample test: mean resolution time equals 24 hours",
    t1, n1 - 1, p1
)


# T2: Weekday versus weekend, independent two-sample test
closed["weekday"] = (
    pd.to_datetime(closed["created_at"]).dt.day_of_week < 5
)

weekday = closed.loc[
    closed["weekday"], "resolution_hours"
].to_numpy()

weekend = closed.loc[
    ~closed["weekday"], "resolution_hours"
].to_numpy()

n_weekday = len(weekday)
n_weekend = len(weekend)

t2 = (
    (np.mean(weekday) - np.mean(weekend))
    / np.sqrt(
        np.var(weekday, ddof=1) / n_weekday
        + np.var(weekend, ddof=1) / n_weekend
    )
)

df2 = n_weekday + n_weekend - 2
p2 = 2 * stats.t.sf(abs(t2), df=df2)

add_test(
    "T2",
    "Two-sample test: weekday and weekend mean resolution times are equal",
    t2, df2, p2
)


# T3: Paired test, hours before versus after for agents
agents = pd.read_csv(DATA / "agents.csv")

differences = (
    agents["hours_before"].to_numpy()
    - agents["hours_after"].to_numpy()
)

n3 = len(differences)
mean_diff = np.mean(differences)
sd_diff = np.std(differences, ddof=1)

t3 = mean_diff / (sd_diff / np.sqrt(n3))
p3 = 2 * stats.t.sf(abs(t3), df=n3 - 1)

add_test(
    "T3",
    "Paired test: mean agent resolution-time improvement equals zero",
    t3, n3 - 1, p3
)


# T4: One-way ANOVA for four metro cities
metro_cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

city_groups = [
    closed.loc[
        closed["city"] == city, "resolution_hours"
    ].to_numpy()
    for city in metro_cities
]

f_stat, p4 = stats.f_oneway(*city_groups)
df_between = len(metro_cities) - 1

add_test(
    "T4",
    "One-way ANOVA: mean resolution times are equal across four metro cities",
    f_stat, df_between, p4
)


# T5: Chi-square test of independence between city and channel
metro_closed = closed[
    closed["city"].isin(metro_cities)
]

contingency = pd.crosstab(
    metro_closed["city"],
    metro_closed["channel"]
)

chi2, p5, df5, expected = stats.chi2_contingency(
    contingency
)

add_test(
    "T5",
    "Chi-square test: channel mix is independent of city",
    chi2, df5, p5
)


# Save all five tests
pd.DataFrame(
    test_results,
    columns=[
        "test_id", "description", "statistic",
        "df", "p_value", "decision"
    ]
).to_csv(
    OUTPUTS / "hypothesis_tests.csv",
    index=False
)

print("\nTask 3 complete.")
print(pd.DataFrame(
    test_results,
    columns=[
        "test_id", "description", "statistic",
        "df", "p_value", "decision"
    ]
).to_string(index=False))


# ==========================================
# TASK 4: CONFIDENCE INTERVALS AND ERROR RATES
# ==========================================

# 4A. 95% confidence intervals for four metro cities

confidence_results = []

for city in metro_cities:
    city_values = closed.loc[
        closed["city"] == city, "resolution_hours"
    ].to_numpy()

    n_city = len(city_values)
    mean_city = np.mean(city_values)
    std_city = np.std(city_values, ddof=1)

    critical_t = stats.t.ppf(0.975, df=n_city - 1)
    margin = critical_t * std_city / np.sqrt(n_city)

    confidence_results.append((
        city,
        n_city,
        mean_city,
        mean_city - margin,
        mean_city + margin
    ))

pd.DataFrame(
    confidence_results,
    columns=["city", "n", "mean", "ci_low", "ci_high"]
).to_csv(
    OUTPUTS / "confidence_intervals.csv",
    index=False
)


# 4B. Simulated rejection rates

error_scenarios = [
    (24, 40),
    (28, 40),
    (24, 160),
    (28, 160)
]

error_results = []

for true_mean, sample_size in error_scenarios:
    # Shift population so its mean equals the scenario's true mean.
    shifted_population = (
        population_values
        + true_mean - population_values.mean()
    )

    # Fresh generator for each scenario, as required.
    rng = np.random.default_rng(11)

    critical_t = stats.t.ppf(
        0.975, df=sample_size - 1
    )

    rejected = 0

    for _ in range(2000):
        sample = rng.choice(
            shifted_population,
            size=sample_size,
            replace=True
        )

        sample_mean = np.mean(sample)
        sample_std = np.std(sample, ddof=1)

        t_stat = (
            (sample_mean - 24)
            / (sample_std / np.sqrt(sample_size))
        )

        if abs(t_stat) > critical_t:
            rejected += 1

    rejection_rate = rejected / 2000

    error_results.append((
        true_mean, sample_size, rejection_rate
    ))


# Save both outputs
pd.DataFrame(
    error_results,
    columns=["true_mean", "sample_size", "rejection_rate"]
).to_csv(
    OUTPUTS / "error_rates.csv",
    index=False
)

print("\nTask 4 complete.")

print("\nConfidence intervals:")
print(pd.DataFrame(
    confidence_results,
    columns=["city", "n", "mean", "ci_low", "ci_high"]
).to_string(index=False))

print("\nError rates:")
print(pd.DataFrame(
    error_results,
    columns=["true_mean", "sample_size", "rejection_rate"]
).to_string(index=False))
