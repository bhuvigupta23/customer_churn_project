
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

# Fixed candidate features
numeric_candidates = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]

categorical_candidates = ["line", "contract"]
leakage_candidates = ["retention_offer_declined", "cancellation_reason"]

# Load data without sorting or shuffling
df = pd.read_csv(OUTPUTS / "subscriber_features.csv")

# Fill empty count columns with zero before anything else
df["tickets_90d"] = df["tickets_90d"].fillna(0)
df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

y = df["churned"].astype(int)

# Encode categorical columns before splitting
X = pd.get_dummies(
    df[numeric_candidates + categorical_candidates],
    columns=categorical_candidates,
    drop_first=True
).astype(float)

# Exact prescribed split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TASK 1: Split and baseline
lazy_predictions = np.zeros(len(y_test), dtype=int)

split_results = {
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "train_churners": int(y_train.sum()),
    "test_churners": int(y_test.sum()),
    "lazy_accuracy": float((lazy_predictions == y_test.to_numpy()).mean()),
    "lazy_recall": 0.0,
}

with open(OUTPUTS / "split_and_baseline.json", "w") as f:
    json.dump(split_results, f, indent=4)

print("Task 1 complete.")
print(json.dumps(split_results, indent=4))
print("Encoded feature columns:", list(X.columns))


from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# TASK 2A: Single-feature leakage scan

leakage_features = numeric_candidates + leakage_candidates
leakage_results = []

for feature in leakage_features:
    if feature == "retention_offer_declined":
        feature_values = df[feature].fillna(0).astype(int)
    elif feature == "cancellation_reason":
        feature_values = (df[feature].fillna("").astype(str).str.strip().ne("").astype(int))
    else:
        feature_values = pd.to_numeric(df[feature], errors="coerce")
        feature_values = feature_values.fillna(feature_values.median())

    auc = roc_auc_score(y, feature_values)
    direction_free_auc = max(auc, 1 - auc)

    leakage_results.append({
        "feature": feature,
        "single_feature_auc": direction_free_auc,
        "flagged": direction_free_auc >= 0.90
    })

pd.DataFrame(leakage_results).to_csv(
    OUTPUTS / "leakage_scan.csv", index=False
)

# TASK 2B: Logistic regression comparison

# Encode the two leakage candidates
X_with_leaks = pd.concat(
    [
        X,
        df["retention_offer_declined"].fillna(0).astype(float).rename(
            "retention_offer_declined_present"),
        df["cancellation_reason"].fillna("").astype(str).str.strip().ne("").astype(float).rename("cancellation_reason_present"),
    ],
    axis=1
)

X_clean_train, X_clean_test, y_clean_train, y_clean_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_leak_train, X_leak_test, y_leak_train, y_leak_test = train_test_split(
    X_with_leaks,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

def fit_logistic_and_measure(Xtr, Xte, ytr, yte):
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42)
    )
    model.fit(Xtr, ytr)
    probabilities = model.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(yte, probabilities)

    coefficients = model.named_steps["logisticregression"].coef_[0]
    absolute_coefficients = np.abs(coefficients)

    largest = absolute_coefficients.max()
    median_others = np.median(
        np.delete(absolute_coefficients, absolute_coefficients.argmax())
    )

    return auc, largest, median_others

clean_metrics = fit_logistic_and_measure(
    X_clean_train, X_clean_test, y_clean_train, y_clean_test
)

leak_metrics = fit_logistic_and_measure(
    X_leak_train, X_leak_test, y_leak_train, y_leak_test
)

leakage_comparison = pd.DataFrame([
    ("clean", *clean_metrics),
    ("with_leaks", *leak_metrics),
], columns=[
    "variant",
    "test_auc",
    "largest_abs_coefficient",
    "median_abs_other_coefficients"
])

leakage_comparison.to_csv(
    OUTPUTS / "leakage_model_comparison.csv", index=False
)

print("\nTask 2 complete.")
print(pd.DataFrame(leakage_results).to_string(index=False))
print("\nLeakage model comparison:")
print(leakage_comparison.to_string(index=False))

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import time

models = {
    "lr": LogisticRegression(max_iter=1000, random_state=42),

    "knn_k3": KNeighborsClassifier(n_neighbors=3),
    "knn_k5": KNeighborsClassifier(n_neighbors=5),
    "knn_k7": KNeighborsClassifier(n_neighbors=7),
    "knn_k9": KNeighborsClassifier(n_neighbors=9),
    "knn_k11": KNeighborsClassifier(n_neighbors=11),
    "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),

    "dt_entropy": DecisionTreeClassifier(
        criterion="entropy", random_state=42
    ),
    "dt_gini": DecisionTreeClassifier(
        criterion="gini", random_state=42
    ),
    "dt_entropy_d4": DecisionTreeClassifier(
        criterion="entropy", max_depth=4, random_state=42
    ),

    "rf_10": RandomForestClassifier(n_estimators=10, random_state=42),
    "rf_20": RandomForestClassifier(n_estimators=20, random_state=42),
    "rf_50": RandomForestClassifier(n_estimators=50, random_state=42),
    "rf_100": RandomForestClassifier(n_estimators=100, random_state=42),

    "gb_lr0.1": GradientBoostingClassifier(
        learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42
    ),
    "gb_lr0.5": GradientBoostingClassifier(
        learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42
    ),
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "f1": "f1",
    "auc": "roc_auc",
    "accuracy": "accuracy"
}

model_results = []

for model_name, model in models.items():
    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        model
    )

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True
    )

    f1_mean = scores["test_f1"].mean()
    f1_std = scores["test_f1"].std(ddof=1)

    auc_mean = scores["test_auc"].mean()
    auc_std = scores["test_auc"].std(ddof=1)

    accuracy_mean = scores["test_accuracy"].mean()
    train_accuracy_mean = scores["train_accuracy"].mean()

    model_results.append({
        "model": model_name,
        "cv_f1_mean": f1_mean,
        "cv_f1_std": f1_std,
        "cv_auc_mean": auc_mean,
        "cv_auc_std": auc_std,
        "cv_auc_low": auc_mean - 2 * auc_std,
        "cv_auc_high": auc_mean + 2 * auc_std,
        "cv_accuracy_mean": accuracy_mean,
        "train_accuracy_mean": train_accuracy_mean,
        "fit_seconds_mean": scores["fit_time"].mean()
    })

print("Cross-validation complete.")

model_comparison = pd.DataFrame(model_results)

model_comparison.to_csv(
    OUTPUTS / "model_comparison.csv",
    index=False
)

print("\nTask 3 complete.")
print(
    model_comparison[
        ["model", "cv_f1_mean", "cv_auc_mean", "train_accuracy_mean"]
    ].round(3).to_string(index=False)
)

from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Fit preprocessing on training data only
imputer = SimpleImputer(strategy="median")

X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

# Plain Logistic Regression
lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

lr_model.fit(X_train_scaled, y_train)

print("Task 4 preprocessing complete.")

# TASK 4: IMBALANCE COMPARISON

from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Fit imputer and scaler using training data only
imputer = SimpleImputer(strategy="median")
X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

# Prepare the three strategies
strategies = {
    "none": LogisticRegression(max_iter=1000, random_state=42),
    "class_weight_balanced": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )
}

imbalance_results = []

def evaluate_strategy(name, model, train_X, train_y):
    model.fit(train_X, train_y)

    predictions = model.predict(X_test_scaled)
    probabilities = model.predict_proba(X_test_scaled)[:, 1]

    return {
        "strategy": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities)
    }

# Strategy 1: No imbalance correction
for name, model in strategies.items():
    imbalance_results.append(
        evaluate_strategy(name, model, X_train_scaled, y_train)
    )

# Strategy 2: SMOTE on training data only
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(
    X_train_scaled,
    y_train
)

smote_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

imbalance_results.append(
    evaluate_strategy(
        "smote",
        smote_model,
        X_train_smote,
        y_train_smote
    )
)

# Update split and baseline JSON with SMOTE counts
with open(OUTPUTS / "split_and_baseline.json", "r") as f:
    split_results = json.load(f)

split_results["smote_train_rows"] = int(len(X_train_smote))
split_results["smote_train_churners"] = int(y_train_smote.sum())

with open(OUTPUTS / "split_and_baseline.json", "w") as f:
    json.dump(split_results, f, indent=4)

# Save comparison
imbalance_comparison = pd.DataFrame(imbalance_results)

imbalance_comparison.to_csv(
    OUTPUTS / "imbalance_comparison.csv",
    index=False
)

print("\nTask 4 complete.")
print(imbalance_comparison.round(3).to_string(index=False))
print("\nSMOTE training rows:", len(X_train_smote))
print("SMOTE training churners:", y_train_smote.sum())

# TASK 5: THRESHOLD OPTIMISATION

from sklearn.metrics import confusion_matrix

# Use probabilities from the plain logistic regression model
train_probabilities = lr_model.predict_proba(X_test_scaled)[:, 1]

threshold_results = []

thresholds = np.round(np.arange(0.10, 0.701, 0.05), 2)

for threshold in thresholds:
    predictions = (train_probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    net_value = tp * 0.35 * 4800 - (tp + fp) * 500

    threshold_results.append({
        "threshold": threshold,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "net_value_inr": net_value
    })

threshold_table = pd.DataFrame(threshold_results)

threshold_table.to_csv(
    OUTPUTS / "threshold_table.csv",
    index=False
)

# Threshold with maximum net value; ties go to lower threshold
best_net = threshold_table.sort_values(
    ["net_value_inr", "threshold"],
    ascending=[False, True]
).iloc[0]

# F1-optimal threshold; ties go to lower threshold
best_f1 = threshold_table.sort_values(
    ["f1", "threshold"],
    ascending=[False, True]
).iloc[0]

chosen_threshold = {
    "threshold": float(best_net["threshold"]),
    "net_value_inr": float(best_net["net_value_inr"]),
    "f1_optimal_threshold": float(best_f1["threshold"]),
    "net_value_at_f1_optimal_inr": float(best_f1["net_value_inr"])
}

with open(OUTPUTS / "chosen_threshold.json", "w") as f:
    json.dump(chosen_threshold, f, indent=4)

print("\nTask 5 complete.")
print(threshold_table.round(3).to_string(index=False))
print("\nChosen threshold:")
print(json.dumps(chosen_threshold, indent=4))

# TASK 6: COEFFICIENTS AND CHURN SCORES

from sklearn.model_selection import cross_val_predict

# 1. Save logistic regression coefficients
coefficients = pd.DataFrame({
    "feature": X.columns,
    "coefficient": lr_model.coef_[0]
})

coefficients.to_csv(
    OUTPUTS / "lr_coefficients.csv",
    index=False
)

# 2. Generate out-of-fold churn probabilities
oof_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

oof_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_probabilities = cross_val_predict(
    oof_pipeline,
    X,
    y,
    cv=oof_cv,
    method="predict_proba"
)[:, 1]

# 3. Assign risk bands using chosen threshold
with open(OUTPUTS / "chosen_threshold.json", "r") as f:
    chosen_threshold_data = json.load(f)

threshold = chosen_threshold_data["threshold"]

risk_bands = np.where(
    oof_probabilities >= threshold,
    "High",
    np.where(
        oof_probabilities >= threshold / 2,
        "Medium",
        "Low"
    )
)

# 4. Save individual churn scores
churn_scores = pd.DataFrame({
    "subscriber_id": df["subscriber_id"],
    "churn_probability": np.round(oof_probabilities, 4),
    "risk_band": risk_bands
})

churn_scores.to_csv(
    OUTPUTS / "churn_scores.csv",
    index=False
)

# 5. Calculate risk-band summary
summary = {}

for band in ["High", "Medium", "Low"]:
    mask = risk_bands == band

    summary[band] = {
        "rows": int(mask.sum()),
        "churn_rate": float(y.iloc[np.where(mask)[0]].mean())
    }

churn_scores_summary = {
    "oof_roc_auc": float(roc_auc_score(y, oof_probabilities)),
    "threshold": float(threshold),
    "rows_per_band": {
        band: summary[band]["rows"]
        for band in summary
    },
    "churn_rate_per_band": {
        band: summary[band]["churn_rate"]
        for band in summary
    }
}

with open(OUTPUTS / "churn_scores_summary.json", "w") as f:
    json.dump(churn_scores_summary, f, indent=4)

print("\nTask 6 complete.")
print("\nLogistic regression coefficients:")
print(coefficients.round(3).to_string(index=False))

print("\nChurn score summary:")
print(json.dumps(churn_scores_summary, indent=4))