# Feature Dictionary — FictiPay / bKash Churn Model

> **Competition:** bKash presents — NSUCEC Datathon  
> **Target:** `CHURN = 1` when a customer makes **no transaction in April 2024**, using only behaviour from **Jan 1 – Mar 31, 2024**.  
> **Reference date (`REF`):** `2024-04-01`  
> **Feature set:** `feat_move` — **45 engineered, account-level features**; one row per `ACCOUNT_ID`.  
> **Final performance:** OOF ROC-AUC **0.98535** through seed averaging; public leaderboard **0.98552**.

---

## 0. How to Read This Document

This file serves two purposes:

1. **Feature dictionary** — documents every feature needed to reproduce the model pipeline and score.
2. **Decision log** — explains why each feature family was kept, tested, or dropped.

| Section | What it explains |
|---|---|
| §1 | The single behavioural mechanism behind the model. |
| §2 | All **45 features**, grouped into **5 families**, with short definitions and rationale. |
| §3 | Which features carry most of the predictive signal. |
| §4 | Coverage, skew, imbalance, and sentinel-handling notes. |
| §5 | Hypotheses tested and rejected/subsumed. |
| §6 | Temporal integrity and leakage-control statement. |
| §7 | Exact reproduction notes: `REF`, null-fill sentinels, and feature counts. |

All 45 features are **numeric**: counts, durations, amounts, ratios, or one binary flag. Categorical KYC fields were tested and dropped; see §5.

---

## 1. Core Mechanism

Churn in this dataset is **almost entirely explained by recency and wallet liveness**.

In simple terms, the question:

> “Will this customer transact in April?”

is mostly answered by:

> “How recently, how often, and how actively was this wallet used in March?”

Two empirical anchors support this:

- Customers with **zero transactions** in Jan–Mar churn at **99.5%**, compared with the **12.7%** base churn rate.
- `freq_30d` alone captures **most of the model gain**.

Therefore, the feature set is not a random collection of signals. Each feature is a different lens on the same behavioural axis: **recency, cadence, monetary activity, transaction rhythm, and balance movement**.

The engineering goal was to **represent the dominant signal precisely** and then prove that additional signals do not materially improve AUC.

---

## 2. Feature Catalogue — 45 Features in 5 Families

> **Window** = lookback period measured backward from `REF = 2024-04-01`.  
> **Null-fill** = value used when the account has no qualifying activity. These are **signal-preserving sentinels**, not neutral imputations; see §7.

---

### 2.1 Send-Side Activity — `SRC_ACCOUNT` Outbound  
**18 features · Main behavioural activity family**

This family captures the customer’s own outgoing wallet behaviour: **how often they transacted, how recently they transacted, how much they moved, and whether their rhythm was slowing down**.

| Feature | Short definition | Window | Null-fill | Why it matters |
|---|---:|---:|---:|---|
| `freq_30d` | Outbound transaction count | Last 30 d | `0` | **Dominant feature.** Recent activity volume is the clearest habit-strength signal. |
| `freq_7d` | Outbound transaction count | Last 7 d | `0` | Captures whether the wallet was active in the final week. |
| `freq_2ndhalf` | Transactions since Feb 15 | Last ~45 d | `0` | Measures late-window engagement. |
| `freq_total` | Total outbound transactions | Full window | `0` | Measures overall wallet usage intensity. |
| `freq_prev30` | Transactions in previous 30-day band | 30–60 d ago | `0` | Baseline for comparing recent activity against earlier activity. |
| `recency_days` | Days since last transaction | Full window | `90` | Longer silence strongly indicates churn. |
| `recency_hours` | Hours since last transaction | Full window | `2173` | Adds sub-day precision; strongest engineered improvement. |
| `last_gap_hours` | Latest inter-transaction gap in hours | Full window | `2173` | Detects whether the final gap is unusually long. |
| `mean_gap_hours` | Average gap between transactions | Full window | `2173` | Represents the customer’s normal transaction cadence. |
| `end_rhythm_break` | Final gap divided by mean gap | Full window | `1.0` | Values above 1 indicate slowing versus the customer’s own rhythm. |
| `active_span` | Days between first and last transaction | Full window | `0` | Longer span suggests established, habitual usage. |
| `activity_concentration` | Share of activity in final 30 days | Full window | `0` | Low value means activity happened early and then faded. |
| `final_silence_vs_gap` | Final silence divided by typical gap | Full window | `0` | Flags silence that is abnormal for that user’s own cadence. |
| `total_amt` | Total outbound amount | Full window | `0` | Captures monetary engagement level. |
| `dsl_p2p` | Days since last P2P transaction | Full window | `90` | P2P recency reflects social or habitual usage. |
| `dsl_merchant` | Days since last MerchantPay transaction | Full window | `90` | Merchant recency reflects retail/payment engagement. |
| `dsl_cashout` | Days since last CashOut | Full window | `90` | CashOut recency reflects liquidity and withdrawal behaviour. |
| `dsl_cashin` | Days since last CashIn | Full window | `90` | CashIn recency reflects funding behaviour. |

---

### 2.2 Within-Last-Month Trend  
**3 features · Final-month direction and volatility**

This family checks whether the customer’s activity was **stable, increasing, or collapsing inside the final month**.

| Feature | Short definition | Window | Null-fill | Why it matters |
|---|---:|---:|---:|---|
| `lm_half_trend` | Trend from first half to second half of last month | Last 30 d | `0` | Negative trend suggests the customer is ramping down. |
| `lm_h1_std` | Amount standard deviation in first half of last month | Days −30 to −15 | `0` | Captures early final-month volatility. |
| `lm_h2_std` | Amount standard deviation in final 15 days | Days −15 to 0 | `0` | Captures late volatility; historically ranked among top gain features. |

---

### 2.3 Last-5-Transaction Sequence Shape  
**10 features · Most recent behavioural micro-trajectory**

This family compresses the last five transactions into a short “ending pattern”: **recent amount level, volatility, gap behaviour, transaction mix, and counterparty breadth**.

| Feature | Short definition | Window | Null-fill | Why it matters |
|---|---:|---:|---:|---|
| `last5_amt_mean` | Mean amount of last five transactions | Last 5 trx | `0` | Measures recent monetary level. |
| `last5_amt_std` | Amount standard deviation of last five transactions | Last 5 trx | `0` | Captures recent spending volatility. |
| `last5_amt_trend` | Slope of amounts across last five transactions | Last 5 trx | `0` | Falling amounts can indicate disengagement. |
| `last5_gap_mean_h` | Mean gap between last five transactions in hours | Last 5 trx | `2173` | Measures recent cadence. |
| `last5_gap_decel` | Gap deceleration ratio within last five transactions | Last 5 trx | `1.0` | Widening gaps suggest the wallet is slowing down. |
| `last5_billpay` | Count of BillPay transactions among last five | Last 5 trx | `0` | BillPay suggests recurring, sticky usage. |
| `last5_p2p` | Count of P2P transactions among last five | Last 5 trx | `0` | Recent P2P activity signals social usage. |
| `last5_cashout` | Count of CashOut transactions among last five | Last 5 trx | `0` | Recent CashOut may indicate withdrawal or exit behaviour. |
| `last5_merchant` | Count of MerchantPay transactions among last five | Last 5 trx | `0` | Recent merchant activity signals retail/payment engagement. |
| `last5_uniq_dst` | Unique destination accounts among last five | Last 5 trx | `0` | More counterparties imply broader recent wallet use. |

---

### 2.4 Balance Trajectory  
**9 features · Wallet funding state and drawdown**

This family captures whether the wallet still had balance, whether it was changing, and whether it looked like it was being emptied before April.

| Feature | Short definition | Window | Null-fill | Why it matters |
|---|---:|---:|---:|---|
| `bal_last` | Last end-of-day balance on Mar 31 | Day −1 | `0` | Shows whether the wallet entered April funded. |
| `bal_max` | Maximum balance | Full window | `0` | Captures peak funding level. |
| `bal_min_14d` | Minimum balance in last 14 days | Last 14 d | `0` | Measures recent proximity to empty. |
| `bal_mean_30d` | Mean balance in last 30 days | Last 30 d | `0` | Represents typical recent funding level. |
| `bal_std_14d` | Balance standard deviation in last 14 days | Last 14 d | `0` | Movement in balance implies active wallet usage. |
| `bal_changes_14d` | Number of distinct balance changes | Last 14 d | `0` | **Liveness proxy.** A still balance often means dormancy. |
| `bal_delta_14d` | Net balance change | Last 14 d | `0` | Separates draining from accumulation. |
| `bal_drawdown` | Peak-to-trough balance drawdown | Full window | `0` | Large drawdown can indicate the wallet is being emptied. |
| `bal_near_empty` | Flag for near-zero balance | Full window | `1` | Empty wallet is strongly churn-leaning. |

---

### 2.5 Balance Movement / Liveness Axis  
**5 features · Cleanest wallet-alive signal**

This family measures whether the balance moved at all. It also makes a separate inbound-money feature family unnecessary because receiving money changes the balance.

| Feature | Short definition | Window | Null-fill | Why it matters |
|---|---:|---:|---:|---|
| `bal_changes_7d` | Balance change count | Last 7 d | `0` | Very recent wallet liveness. |
| `bal_changes_30d` | Balance change count | Last 30 d | `0` | Monthly wallet liveness. |
| `bal_changes_total` | Total balance change count | Full window | `0` | Overall liveness across the observation window. |
| `days_since_bal_change` | Days since the balance last moved | Full window | `90` | **Dormancy clock.** No movement suggests abandonment. |
| `bal_move_end_share` | Share of balance movements near the end | Full window | `0` | Distinguishes recent liveness from early-only activity. |

---

## 3. Signal Hierarchy

Tree-model gain is highly concentrated.

| Rank | Feature group | Interpretation |
|---:|---|---|
| 1 | **`freq_30d`** | Captures most of the model signal alone. |
| 2 | `freq_2ndhalf`, `lm_h2_std`, `recency_hours`, `days_since_bal_change` | Strong secondary recency/liveness signals. |
| 3 | `freq_7d`, `active_span`, `freq_total` | Useful supporting engagement signals. |
| 4 | Remaining features | Improve robustness and explanation texture, but add little measurable AUC beyond fold noise. |

**Interpretation:** the long tail of features is not wasted. It gives the model stability and provides a richer SHAP narrative. However, the honest finding is that **one dominant recency signal saturates most of the predictable variance**. The remaining features mostly re-express the same underlying behaviour from different angles.

---

## 4. Feature Quality & Coverage Notes

| Topic | Professional note |
|---|---|
| **Coverage** | Balance features have near-universal coverage because the daily balance table exists for nearly every customer. Transaction features are null-filled for the ~1,254 zero-transaction wallets. |
| **Skew** | Amount and balance features are heavily right-skewed. Since the final model is tree-based LightGBM and the metric is rank-based ROC-AUC, monotonic transforms such as `log1p` were not required in the production pipeline. |
| **Class balance** | Churn rate is **12.7%** and was handled using `class_weight="balanced"`. SMOTE/undersampling was not used because, under ROC-AUC, resampling mostly changes thresholds rather than ranking. |
| **Sentinel discipline** | “No activity” is encoded before null-filling, allowing the model to distinguish true inactivity from ordinary zero values. |

---

## 5. Hypotheses Tested and Subsumed — Rigor Log

The model did not stop improving because ideas ran out. It stopped because each additional feature family was tested and shown to add **no meaningful lift above CV fold noise (~0.0007)**.

| # | Hypothesis tested | Measured result | Verdict |
|---|---|---|---|
| Exp 2 | Raw balance level features add signal | No initial lift; later refined into the kept balance-liveness family | Partially kept as liveness |
| Exp 4 | Counterparty/network features (`n_counterparties`, `n_unique_billers`, `top_cp_concentration`, `repeat_cp_ratio`) | No lift | **Subsumed** by recency |
| Exp 5 / **Exp 27** | Inbound / received-side `DST_ACCOUNT` features | OOF **0.98532** (−0.00003); no `in_*` feature entered top 20 | **Subsumed** by `days_since_bal_change` |
| Exp 6 | Shape features: final silence, drift, span | Used but redundant | Kept only cheap survivors: `final_silence_vs_gap`, `active_span` |
| Exp 7 | Prune 44 features to 12 | OOF held around **0.9841** | Confirms signal concentration |
| Exp 8 / **Exp 28** | XGBoost and CatBoost versus LightGBM | Reached similar OOF AUCs to LightGBM, but no learner clearly beat the final LGB run | Similar performance; no useful standalone replacement |
| Exp 10 / **Exp 28** | Rank-blend ensemble: LGB + XGB + CAT | **0.98534** | Slightly below single LGB |
| Exp 12 / **Exp 29** | OOF meta-stacking | Logistic meta-stack reduced to **0.98515** versus single LGB **0.98535** | No lift; forced diversity hurts |
| **Exp 13** | KKBOX-style time delta → `recency_hours` | OOF gain around **+0.0002** | ★ Only clear engineered gain; kept |
| Exp 14–16 | Last-month texture / split-window grid | Some features ranked high but were redundant | Kept cheap survivors; dropped dead branches |
| Exp 17 | Optuna, 40 trials | Flat after trial 19; hand-tuned params matched/exceeded Optuna | Confirms hyperparameter ceiling |
| KYC | Demographics and `tenure_days` | Joined but absent from top-20 importance | Dropped from `feat_move` |
| **Exp 30** | Seed averaging: 10 seeds × 5 folds | Seed spread around **0.00002** | Shipped as variance reduction |
| **Exp 31** | Leak audit: row order, ID encoding, train-test overlap | AUCs around **0.499**; overlap **0** | Data is clean; recency dominance is legitimate |

**Evidence chain:** feature saturation → learner robustness → stacking failure → clean leak audit. This is why **0.98535** is the practical ceiling for this setup.

---

## 6. Temporal Integrity / Leakage Statement

- Every feature is computed strictly **before `REF = 2024-04-01`**.
- The daily balance table is truncated at **Mar 31, 2024**.
- The April label window is absent from every source table.
- Empirical leak audit passed: row-order, ID-number, and `ID % 100` AUCs were all approximately chance; train/test `ACCOUNT_ID` overlap was **0**.
- The dominance of recency and balance-liveness is therefore **legitimate behavioural signal**, not target leakage.

---

## 7. Reproduction Appendix

**Reference date:** `REF = 2024-04-01`  
All windows are measured backward from this date.

### Null-Fill Sentinels

These values must match exactly to reproduce OOF ROC-AUC **0.98535**.

| Sentinel value | Applied to |
|---:|---|
| `0` | Counts, amounts, ratios, standard deviations, trends, and `final_silence_vs_gap` |
| `90` | `recency_days`, all `dsl_*`, and `days_since_bal_change` |
| `2173` | `recency_hours`, `last_gap_hours`, `mean_gap_hours`, and `last5_gap_mean_h` |
| `1.0` | `end_rhythm_break` and `last5_gap_decel` |
| `1` | `bal_near_empty` |

### Feature Count by Family

| Family | Count |
|---|---:|
| Send-side activity | 18 |
| Within-last-month trend | 3 |
| Last-5-transaction sequence shape | 10 |
| Balance trajectory | 9 |
| Balance movement / liveness axis | 5 |
| **Total** | **45** |

**Sentinel rule of thumb:** a wallet with no qualifying activity is pushed toward the churn-leaning extreme: maximally stale recency, zero frequency, and empty balance. This preserves the strongest behavioural signal instead of hiding it with neutral imputation.
