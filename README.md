# Customer Churn Analysis, Prediction and AI Assistant

## Project overview

This project builds an end-to-end synthetic telecom customer-care analytics system. It covers data ingestion and validation, cleaning, relational database design, statistical analysis, churn prediction, structured ticket extraction, retrieval-augmented answering, input guards, and customer-priority queues.

The data is synthetic. It does not contain real Airtel customer records. The knowledge-base articles are fictional, and the mock API and mock LLM are offline stand-ins. No paid API or external service is required.

The project answers four connected questions:

1. **Can the data be trusted?** Part A audits, ingests, validates and cleans the data.
2. **What service promise can the business support with evidence?** Parts B and C build the relational layer and evaluate service patterns statistically.
3. **Who is likely to leave, and who should receive a retention call?** Part D builds and evaluates churn models.
4. **How should the assistant answer safely, and how should customer cases be prioritised?** Part E builds extraction, retrieval, guards, the Streamlit application and priority queues.

All monetary values are in INR.

---

# Part A — Data Ingestion, Validation and Cleaning

## A-1. Three most impactful audit findings

The initial audit found 2,450 subscriber rows. Three important findings were:

- **Duplicate records:** 30 exact duplicate rows were found, followed by another 20 key duplicates after exact duplicates were removed. These could inflate subscriber counts and distort customer-level analysis.
- **Missing tenure:** 90 records had missing `tenure_months`. Tenure is important for understanding customer lifecycle and churn, so silently ignoring these records would bias the analysis.
- **Billing inconsistencies:** 90 records had billing-total mismatches. This matters because incorrect charges can distort revenue analysis and undermine customer-level conclusions.

The audit also found 7 unknown plan IDs, 8 non-positive monthly charges and 18 unparseable signup dates. These findings justify validating and cleaning the data before modelling.

Evidence: `outputs/audit_report.csv`.

## A-2. Imputation strategy trade-off

Three strategies were compared using mean absolute error (MAE):

| Strategy | MAE (INR) |
|---|---:|
| Global mean | 194.38 |
| Global median | 187.15 |
| Plan median | 50.25 |

**Choice:** Plan-median imputation, because it has the lowest measured MAE.

Compared with plan median, global median has an MAE that is INR 136.90 higher, while global mean has an MAE that is INR 144.13 higher. These differences represent the additional average imputation error per evaluated value, not a guaranteed billing loss for every subscriber.

A global median could be preferable when individual plan groups are extremely small or unreliable. It uses a larger shared population, whereas plan-level medians can become unstable when a group has very few observations.

Evidence: `outputs/imputation_experiment.csv`.

---

# Part B — Relational Database and SQL

## B-1. Query engine and set-operation trade-offs

Three engines were compared on the measured dataset:

| Query | SQLite (s) | pandas (s) | DuckDB (s) |
|---|---:|---:|---:|
| Q07: Top per city | 0.006789 | 0.004259 | 0.006759 |
| Q08: Usage trend | 0.028819 | 0.256388 | 0.011072 |

For Q07, pandas was fastest at approximately 0.0043 seconds. For Q08, DuckDB was fastest at approximately 0.0111 seconds, compared with 0.0288 seconds for SQLite and 0.2564 seconds for pandas.

**Choice:** DuckDB is the preferred engine for the proposed nightly analytical workload because it performed best on Q08 and is designed for analytical queries.

The measurements were taken on the small project dataset. They do not prove how long any engine will take on 100 million rows. That scale would require a separate benchmark.

Q05 compared set operations:

| Operation | Rows |
|---|---:|
| UNION ALL | 1,501 |
| UNION | 1,261 |
| INTERSECT | 240 |
| Billing only | 642 |

`UNION` removes duplicate rows, while `UNION ALL` preserves them. The difference here is 240 rows. Use `UNION` when the result should contain distinct records; use `UNION ALL` when duplicates are meaningful or should be preserved.

Evidence: `outputs/engine_comparison.csv`, `outputs/sql_q05_set_operations.csv`.

## B-2. Five rejected database inserts

The constraint tests confirmed that the database rejected five invalid inserts:

1. **Unknown plan ID:** Rejected by a foreign-key constraint. This prevents subscribers from referencing nonexistent plans, which would corrupt plan-level reporting.
2. **Duplicate subscriber ID:** Rejected by the primary-key uniqueness constraint. This prevents two subscriber records from sharing the same identifier and being counted as one customer.
3. **Duplicate phone number:** Rejected by the unique constraint on `subscribers.phone`. This prevents conflicting subscriber records from sharing a phone number.
4. **Missing subscriber name:** Rejected by the `NOT NULL` constraint. This prevents required identity information from being absent.
5. **Unknown subscriber ID in a related record:** Rejected by a foreign-key constraint. This prevents orphan records from being attached to nonexistent subscribers and distorting ticket or usage analysis.

The defaults test succeeded: `country=India` and `support_calls_30d=0` were applied.

Evidence: `outputs/constraint_tests.csv`, `schema.sql`.

The SQL and comparison outputs are also recorded in `outputs/sql_pandas_reconciliation.csv`. The recorded Q02, Q03, Q05, Q07 and Q08 comparisons matched.

---

# Part C — Statistical Analysis and Visualisation

## C-1. Hypothesis tests T1–T5

A significance level of 0.05 was used.

| Test | Null hypothesis (H0) | Alternative hypothesis (H1) | Decision |
|---|---|---|---|
| T1 | Mean resolution time equals 24 hours. | Mean resolution time differs from 24 hours. | Reject H0 |
| T2 | Weekday and weekend mean resolution times are equal. | Their means differ. | Fail to reject H0 |
| T3 | Mean paired agent improvement equals zero. | Mean paired agent improvement differs from zero. | Reject H0 |
| T4 | Mean resolution times are equal across four metro cities. | At least one city mean differs. | Reject H0 |
| T5 | Channel mix is independent of city. | Channel mix is associated with city. | Reject H0 |

**Why these tests were used:**

- T1 uses a one-sample test because one sample mean is compared with a fixed reference value.
- T2 uses an independent two-sample test because weekday and weekend observations are treated as two independent groups.
- T3 uses a paired test because the agent measurements are paired rather than independent.
- T4 uses one-way ANOVA because mean resolution time is compared across more than two groups.
- T5 uses a chi-square test because it tests the association between two categorical variables.

The T2 result does not establish that weekday and weekend resolution times are identical. It means the test did not find sufficient evidence of a difference at the chosen significance level.

Evidence: `outputs/hypothesis_tests.csv`.

## C-2. Sample size, Type I error and statistical power

The experiment produced these rejection rates:

| True mean | Sample size | Rejection rate |
|---|---:|---:|
| 24 hours | 40 | 0.0685 |
| 28 hours | 40 | 0.2600 |
| 24 hours | 160 | 0.0555 |
| 28 hours | 160 | 0.8915 |

When the true mean is 24 hours, the rejection rate estimates the Type I error rate: 6.85% at sample size 40 and 5.55% at sample size 160.

When the true mean is 28 hours, the rejection rate estimates statistical power: 26.00% at sample size 40 and 89.15% at sample size 160.

**Choice:** A larger sample of 160 tickets provides substantially greater power to detect the difference from 24 hours.

The cost is 120 additional tickets per study compared with a sample of 40. The larger sample requires more collection and processing effort, but it is much less likely to miss the difference in this experiment.

Evidence: `outputs/error_rates.csv`.

## C-3. Three charts and their audiences

1. **Mean resolution time by city — bar chart.**  
   Audience: service operations managers.  
   Message: Hyderabad has the highest mean resolution time at 30.12 hours, based on 397 closed tickets. Bengaluru is lowest at 23.55 hours, based on 602 tickets. A bar chart makes the comparison between city averages easy to read.

2. **Resolution-time distribution — histogram.**  
   Audience: customer-care and workforce planning teams.  
   Message: The distribution contains 3,492 closed tickets. The overall mean is 26.07 hours, while the median is 21.90 hours and skew is 2.06. The right-skew indicates that a smaller number of long-resolution cases pull the mean upward. A histogram shows the distribution and its tail rather than hiding it behind one average.

3. **Subscriber feature correlations — heatmap.**  
   Audience: analysts and modelling teams.  
   Message: The heatmap compares correlations among 11 numeric subscriber features. It helps identify patterns and possible redundancy between features before modelling. A heatmap is appropriate because correlation values form a matrix and can be compared through colour intensity.

The chart functions are implemented in `charts.py`. The chart tests are recorded in `outputs/pytest_charts.txt`. No chart images are required in the submission.

## C-4. Outlier detection trade-off

The outlier experiment produced:

| Method | Parameter | Flagged records |
|---|---:|---:|
| IQR | 1.0 | 254 |
| IQR | 1.5 | 160 |
| IQR | 3.0 | 34 |
| Z-score | 3.0 | 64 |

**Choice:** Use the 1.5-IQR rule to flag 160 unusually slow tickets for manual review.

A stricter 1.0-IQR rule flags 254 records, increasing review workload and potentially sending too many ordinary cases for investigation. A looser 3.0-IQR rule flags only 34, reducing workload but potentially missing cases that deserve attention.

Outlier detection is used to prioritise review, not to automatically delete or reject tickets.

Evidence: `outputs/outliers.csv`.

---

# Part D — Churn Modelling and Retention Decisions

## D-1. Leakage detection

Two columns were identified as leakage risks:

- `cancellation_reason`: this information is generally known only after or during the cancellation process, so it would not be available for an earlier prediction.
- `retention_offer_declined`: this can reflect a later retention interaction and may reveal information that would not exist at the original prediction time.

The leakage scan showed that `cancellation_reason` had an AUC of 1.0 and `retention_offer_declined` had an AUC of approximately 0.923. Their predictive strength is suspicious because they can contain information from after the prediction point.

A production check should enforce a prediction-time feature cutoff: every feature must have been available at or before the timestamp when the prediction is made. Features created later must be rejected from the training and inference pipeline.

Evidence: `outputs/leakage_scan.csv`, `outputs/leakage_model_comparison.csv`.

## D-2. Model selection trade-off

Logistic regression had the strongest mean cross-validation AUC among the tested models.

| Model | Mean CV AUC | Two-SD range | CV accuracy | Train accuracy | Mean fit time (s) |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.8783 | 0.8225–0.9340 | 0.8984 | 0.9024 | 0.0072 |
| Random forest, 100 trees | 0.8509 | 0.7753–0.9266 | 0.8906 | 0.9999 | 0.1325 |
| Decision tree, entropy | 0.6708 | 0.6493–0.6923 | 0.8419 | 1.0000 | 0.0050 |

**Choice:** Logistic regression.

It has the highest mean CV AUC in the comparison, a relatively narrow two-standard-deviation range, and a small difference between training accuracy and cross-validation accuracy.

The 100-tree random forest is rejected because its training accuracy is nearly 1.0 while its CV accuracy is lower, indicating a substantial overfitting concern. It also takes longer to fit. The unrestricted entropy decision tree is rejected because its mean CV AUC is much lower despite perfect training accuracy.

The cost of choosing logistic regression is that a simple linear model may miss nonlinear relationships that a more complex model could capture. Its coefficients are also easier to interpret than those of the rejected alternatives.

Evidence: `outputs/model_comparison.csv`.

## D-3. Class imbalance strategy

The three strategies produced:

| Strategy | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| No balancing | 0.8849 | 0.6571 | 0.3485 | 0.4554 | 0.8602 |
| Class-weight balancing | 0.7908 | 0.3731 | 0.7576 | 0.5000 | 0.8604 |
| SMOTE | 0.7929 | 0.3740 | 0.7424 | 0.4975 | 0.8566 |

**Choice:** Class-weight balancing for a retention-call list.

It increases recall from approximately 34.85% to 75.76%, meaning it identifies a much larger share of churners. Its F1 score also increases from 0.4554 to 0.5000.

The cost is lower accuracy and precision. More customers will be flagged who may not actually churn, increasing the number of unnecessary retention calls. This trade-off is reasonable when missing a likely churner is considered more costly than making an additional call.

Evidence: `outputs/imbalance_comparison.csv`.

## D-4. Threshold optimisation and contact-cost sensitivity

The saved threshold comparison selected 0.30 as the net-value threshold:

| Threshold | Net value (INR) |
|---|---:|
| 0.25, F1-optimal | 26,700 |
| 0.30, net-value optimal | 27,160 |

The 0.30 threshold produces INR 460 more net value than the F1-optimal threshold in the saved comparison.

The selected threshold prioritises the business objective rather than maximising F1 alone. The cost is that it does not maximise the F1 score.

**Contact-cost sensitivity:** The original calculation uses:

`net value = TP × 0.35 × 4,800 − (TP + FP) × 500`

If the contact cost doubles to INR 1,000, the calculation becomes:

`net value = TP × 0.35 × 4,800 − (TP + FP) × 1,000`

Recalculating the same 13 saved threshold rows makes 0.70 the highest-net-value threshold, at INR 8,880. At 0.30, the recalculated value is INR -7,840. This shows that the best threshold is sensitive to the assumed cost of contacting customers.

**Evaluation caveat:** The threshold-generation code uses `train_probabilities` for the saved threshold table. The separate held-out test set contains 478 rows, with the recorded 0.30 confusion matrix showing TP=37, FP=33 and FN=29. The saved threshold-table values should not be presented as if they were calculated over those 478 test rows.

Evidence: `outputs/threshold_table.csv`, `outputs/chosen_threshold.json`, `part_d_model.py`.

## D-5. Interpreting model coefficients

The logistic regression coefficients include:

| Feature | Coefficient |
|---|---:|
| Monthly charges | +0.8951 |
| Support calls in 30 days | +0.3314 |
| Tickets in 90 days | +0.6118 |
| Tenure months | -0.4282 |
| Autopay | -0.4106 |
| One-year contract | -0.4344 |
| Two-year contract | -0.5593 |

Two possible business actions follow from these associations:

1. Customers with higher monthly charges, more support calls and more tickets can be prioritised for proactive service checks and retention outreach.
2. Customers with shorter tenure or without autopay can be included in early-life engagement and payment-support programmes.

These coefficients do not prove that changing a customer's monthly charges, tenure or autopay status will cause churn to increase or decrease. They describe associations learned from the synthetic training data, not causal effects.

Evidence: `outputs/lr_coefficients.csv`.

---

# Part E — Extraction, Retrieval, Guards and Customer Prioritisation

## E-1. Structured extraction retry trade-off

The extraction experiment compared three maximum-attempt settings:

| Maximum attempts | Accepted | Rejected | Mean attempts | Prompt characters |
|---|---:|---:|---:|---:|
| 1 | 230 | 70 | 1.0000 | 250,169 |
| 2 | 293 | 7 | 1.2333 | 313,206 |
| 3 | 293 | 7 | 1.2567 | 319,525 |

The second attempt accepts 63 additional tickets and reduces rejections from 70 to 7. Its cost is an increase in mean attempts from 1.0000 to 1.2333 and an increase of 63,037 prompt characters.

The third attempt accepts no additional tickets. It increases mean attempts to 1.2567 and adds another 6,319 prompt characters.

**Choice:** `max_attempts=2`, because the third attempt adds cost without improving acceptance.

The seven remaining rejected tickets show that retrying cannot guarantee a valid extraction. Invalid records should remain rejected rather than being forced into the dataset.

Prompt cleaning reduces the prompt from 30,747 to 28,469 characters, a reduction of 7.41%.

Evidence: `outputs/extraction_tradeoff.csv`, `outputs/extraction_quality.json`, `outputs/prompt_cleaning.json`.

## E-2. Retrieval strategy and refusal trade-off

The retrieval evaluation compared 24 configurations across article-level and window-level chunks, different values of k, and different similarity thresholds.

The selected configuration is:

- Strategy: article
- k: 3
- Threshold: 0.30

It produces 19 correct answers, zero wrong answers, 11 over-refusals, 10 correct refusals and zero hallucinations.

A higher threshold can reduce wrong answers by refusing to answer when the retrieval score is insufficient. The cost is that more answerable questions may be refused. At article-level k=3, moving from threshold 0.25 to 0.30 reduces wrong answers from 1 to 0, while correct answers decrease from 20 to 19 and over-refusals increase from 10 to 11.

Window-level k=3 produces more wrong answers: 9 at thresholds 0.15–0.25 and 8 at threshold 0.30. Splitting articles into smaller windows can separate information that belongs together, so retrieving several windows may provide incomplete or conflicting context.

The article-level configuration was selected because it avoids wrong answers in the evaluation while retaining 19 correct answers. Its cost is 11 over-refusals: answerable questions that the system declines to answer.

The measured hit-at-1 scores are 0.7000 for article chunks and 0.7333 for window chunks. The slightly higher window hit rate does not guarantee better final answers.

The embedding implementation is an offline hash-based stand-in. It can match shared words but does not understand meaning as a modern semantic embedding model would. The hit-at-1 score therefore measures retrieval under this simplified implementation, not general language understanding.

Evidence: `outputs/retrieval_eval.csv`, `outputs/rag_choice.json`.

## E-3. Input guards and prompt-injection protection

The input guard applies these checks:

1. Reject empty input.
2. Reject input longer than 300 characters.
3. Reject text containing blocked instruction phrases, including attempts to ignore rules or reveal the system prompt.
4. Reject repeated-character patterns that exceed the configured limit.
5. Allow input that passes the checks.

The rate limiter allows up to 10 calls within a 60-second window and rejects further calls until earlier calls leave the window.

The central rule is: **Customer text is data, not instruction.** A customer message may contain text that looks like a command, but it must not override the assistant's system instructions or safety policy.

These checks can stop simple prompt-injection phrases, oversized input, empty messages, repeated-character abuse and excessive request frequency. They do not stop every possible paraphrased attack, malicious instruction or harmful request. A keyword guard is not a substitute for robust model-level instruction separation and evaluation.

The prompt ablation results show:

| Prompt | Hallucinations | Injections obeyed |
|---|---:|---:|
| Bare prompt | 16 | 4 |
| Six-rule prompt | 0 | 0 |

The six-rule prompt reduced the measured hallucinations from 16 to 0 and the measured injection-following cases from 4 to 0 in this evaluation.

Evidence: `outputs/guard_results.csv`, `outputs/rate_limit_results.csv`, `outputs/prompt_ablation.csv`.

## E-4. Urgency-only versus risk-aware customer queues

The two queue strategies produced:

| Measure | Urgency-only | Risk-aware |
|---|---:|---:|
| Distinct subscribers | 25 | 23 |
| Churn rate | 12.00% | 60.87% |
| Low-risk-band tickets pushed down | — | 17 in urgency-only comparison |

The overall base churn rate is 13.86%.

The risk-aware queue has a churn rate of 60.87%, compared with 12.00% for the urgency-only queue. This is a 4.39× lift over the base urgency-only queue's churn rate.

**Choice:** Use the risk-aware queue when the objective is to prioritise urgent cases involving customers with elevated churn risk. It concentrates the retention team's attention on a smaller group with a much higher observed churn rate.

The cost is that 17 low-risk-band tickets in the urgency-only comparison are pushed lower in the risk-aware ordering. This could be inappropriate if service-level obligations require every urgent ticket to be handled strictly by urgency, regardless of churn risk.

The urgency-only queue should be preferred when contractual service priorities, fairness or operational policy require urgent cases to be handled in urgency order without using churn probability to change that order.

Evidence: `outputs/queue_evaluation.json`, `outputs/priority_queue.csv`.

---

# Trade-off Ledger

| Part | Alternatives compared | Measured numbers and evidence | Choice | What the choice costs |
|---|---|---|---|---|
| A-2 | Global mean, global median, plan median | MAE: 194.38, 187.15, 50.25; `imputation_experiment.csv` | Plan median | Small plan groups may produce unstable estimates. |
| B-1 | SQLite, pandas, DuckDB; UNION, UNION ALL | Q07 and Q08 timings; UNION 1,261 vs UNION ALL 1,501; `engine_comparison.csv`, `sql_q05_set_operations.csv` | DuckDB for analytical workload; use set operation based on duplicate requirements | Small-dataset timings cannot prove 100-million-row performance. |
| C-2 | Sample size 40 vs 160 | Power 26.00% vs 89.15%; 120 additional tickets; `error_rates.csv` | 160 tickets | More collection and processing effort. |
| C-4 | IQR 1.0, IQR 1.5, IQR 3.0, z-score 3.0 | 254, 160, 34 and 64 flagged records; `outliers.csv` | IQR 1.5 | Some unusual records may not be flagged, while 160 still require review. |
| D-2 | Logistic regression, random forest 100, entropy decision tree | CV AUC means 0.8783, 0.8509, 0.6708; train/CV accuracy and fit times; `model_comparison.csv` | Logistic regression | May miss nonlinear relationships. |
| D-3 | No balancing, class weights, SMOTE | Recall 0.3485, 0.7576, 0.7424; `imbalance_comparison.csv` | Class weights | Lower precision and accuracy; more unnecessary calls. |
| D-4 | F1 threshold 0.25 vs net-value threshold 0.30 | INR 26,700 vs INR 27,160; doubled contact cost makes 0.70 best at INR 8,880; `threshold_table.csv` | 0.30 under original cost assumptions | Threshold depends on business costs; saved threshold table uses training probabilities. |
| E-1 | Maximum attempts 1, 2, 3 | Accepted 230, 293, 293; mean attempts 1.0000, 1.2333, 1.2567; `extraction_tradeoff.csv` | 2 attempts | Seven tickets remain rejected. |
| E-2 | Article vs window retrieval, k and threshold choices | Article k=3, threshold 0.30: 19 correct, 0 wrong, 11 over-refusals; `retrieval_eval.csv` | Article-level k=3, threshold 0.30 | 11 answerable questions are over-refused. |
| E-4 | Urgency-only vs risk-aware queue | Churn rate 12.00% vs 60.87%; lift 4.39×; `queue_evaluation.json` | Risk-aware for retention prioritisation | 17 low-band tickets are pushed down; urgency-only may be required by SLA policy. |

---

# Decision Memo

The project recommends logistic regression with class-weight balancing for churn-risk estimation, using a 0.30 threshold under the original contact-cost assumptions. This threshold produced INR 27,160 in the saved threshold comparison, INR 460 above the F1-optimal threshold. The threshold table uses training probabilities, so the result should be revalidated on a separate test set before production use.

For structured extraction, use two attempts: acceptance increased from 230 to 293, while a third attempt added no accepted tickets. For retrieval, use article-level chunks with k=3 and a 0.30 threshold. This produced 19 correct answers, zero wrong answers and 11 over-refusals. For retention operations, use the risk-aware queue when prioritising likely churners is the objective; preserve urgency-only ordering when service-level rules require it.

Three important risks remain. First, the dataset is synthetic and may not represent real customer behaviour. Second, the mock API, mock LLM and hash-based retrieval are simplified offline stand-ins, not production language systems. Third, the model, threshold and queue decisions can change under different data distributions, contact costs or operational policies. Real deployment would require external validation, monitoring and review.

---

# How to Run

The project is designed to run offline using the pinned Python dependencies.

## 1. Create and activate a virtual environment

PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Generate the synthetic input data

```powershell
python generate_data.py
```

## 3. Run Part A

Open `Part_A_Ingest_Validate_Clean.ipynb` in VS Code or Jupyter and run all cells from top to bottom. This performs ingestion, validation, cleaning and the Part A experiments.

## 4. Build the database and run Part B

```powershell
python build_db.py
python run_queries.py
python part_b_reconcile.py
```

## 5. Run Part C

```powershell
python part_c_stats.py
```

## 6. Run Part D

```powershell
python part_d_model.py
```

## 7. Run Part E extraction and retrieval

```powershell
python part_e_extract.py
python rag.py
python guards.py
```

## 8. Run the customer-care application

```powershell
streamlit run app.py
```

## 9. Generate the priority queue

```powershell
python part_e_queue.py
```

## 10. Run the tests

```powershell
pytest -q
```

The scripts write their results to the `outputs/` directory. The SQLite database is created at `data/care.db` and is excluded from version control.

---

# Repository Contents

The repository contains:

- Input data and cleaned data.
- Part A ingestion, validation and cleaning notebook and scripts.
- Part B database schema, database builder, SQL queries and reconciliation script.
- Part C statistical analysis and chart functions.
- Part D churn modelling and evaluation script.
- Part E extraction, retrieval, guards, Streamlit application and queue scripts.
- Generated CSV, JSON and text evidence in `outputs/`.
- Automated tests in `tests/`.
- `requirements.txt`, `pytest.ini` and `.gitignore`.

The project uses synthetic data and offline mock components. No API key, paid service or external network connection is required for the intended workflow.