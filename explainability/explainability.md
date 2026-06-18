# Model Explainability — FictiPay Churn Model

**Method** TreeExplainer SHAP on the final seed-averaged LightGBM, computed on a 20,000-account sample.
**Artifacts** `shap_summary_beeswarm.png` · `shap_importance_bar.png` · `shap_drivers_directional.png` · five dependence plots (`dep_*.png`).
**Purpose** make a 0.985-AUC model legible to a non-technical stakeholder, and prove the signal is behavioural, not leaked.

---

## 1 · How to read the beeswarm

Each dot is one account; x-position is that feature's SHAP value (push toward churn = right, away = left); colour is the feature's value (red = high, blue = low). Features are ordered by mean |SHAP| — overall influence. `shap_drivers_directional.png` summarises the same ranking, colour-coded by direction.

## 2 · Top drivers, in plain language

Two independent importance measures — model **gain** and **SHAP** — name the same cast and tell one story (recency, frequency, liveness). They differ in one telling way: under SHAP, **`freq_7d` overtakes `freq_30d` for the top spot**, so the model leans even harder on the *very* recent 7-day window than gain alone suggested.

| Rank | Driver | mean &#124;SHAP&#124; | Direction | What it means for the business |
|---|---|---|---|---|
| 1 | `freq_7d` | 1.496 | **Lowers churn** (protective) | Transacting in the last week is the single strongest "staying" signal — a habit in motion. |
| 2 | `freq_30d` | 1.065 | Lowers churn | Monthly activity volume confirms the habit. |
| 3 | `days_since_bal_change` | 0.459 | **Raises churn** (risk) | The dormancy clock — a balance that hasn't moved (in *or* out) flags an abandoned wallet. |
| 4 | `recency_hours` | 0.319 | Raises churn | Sub-day silence; the sharpest fade signal. |
| 5 | `freq_2ndhalf` | 0.231 | Lowers churn | Sustained second-half activity. |
| 6 | `lm_h2_std` | 0.229 | Lowers churn &mdash; *counter-intuitive* | Late-window amount volatility — see below. |
| 7 | `freq_total` | 0.203 | Lowers churn | Overall wallet usage intensity supports the retention signal. |
| 8 | `last5_gap_mean_h` | 0.197 | Raises churn | Widening gaps between the last few transactions. |
| 9 | `recency_days` | 0.152 | Raises churn | Day-scale silence (r = +0.86 — almost monotonic). |
| 10 | `lm_half_trend` | 0.132 | Lowers churn | Continued/improving final-month activity is protective. |
| 11 | `mean_gap_hours` | 0.118 | Raises churn | Longer average transaction gaps indicate weaker habit. |
| 12 | `final_silence_vs_gap` | 0.114 | Raises churn | Silence longer than the customer's *own* normal rhythm. |
| 13 | `bal_changes_7d` | 0.080 | Lowers churn | Recent balance movement indicates the wallet is still alive. |
| 14 | `activity_concentration` | 0.078 | Lowers churn | More activity concentrated near the end of the window is protective. |
| 15 | `freq_prev30` | 0.063 | Raises churn | Earlier activity without matching recent activity can indicate fading. |

Protective signals are **activity**; risk signals are **silence**. Every driver is something a retention team can see and act on.

**The counter-intuitive feature to call out:** `lm_h2_std` (amount volatility in the final two weeks). Naively this reads as "unstable customer = risk." SHAP shows the **opposite** — it *lowers* predicted churn (r = &minus;0.39) — because in this window non-zero volatility is really a marker of *being active at all*: a churner's value is zero (no late transactions), so any variance means the wallet is still alive. The feature's predictive meaning is not its literal meaning — which is exactly why a model needs explaining.

## 3 · Dependence plots (what each curve shows)

- **`dep_freq_30d`** — SHAP falls steeply as activity rises from zero, then saturates; the churn cliff is at **zero activity**.
- **`dep_days_since_bal_change`** — SHAP climbs with dormancy and jumps at the 90-day sentinel (no-data wallets), confirming dormancy &rarr; churn.
- **`dep_recency_hours`** — monotonic risk: longer since last transaction, higher churn push, visible even within the first day.
- **`dep_bal_changes_14d`** — recent balance movements pull SHAP down (protective); a flat balance is a warning.
- **`dep_lm_h2_std`** — the counter-intuitive curve: SHAP is most churn-leaning at std = 0 (no late activity) and drops once any late-window variance appears.

## 4 · Leakage audit (systematic)

Recency dominating a churn model is the classic false-positive in a leakage review, so the audit is explicit and two-layered.

**By construction (time-split).** Every feature is computed strictly before `REF = 2024-04-01`; the balance table is truncated at Mar 31; the April label window is absent from every source table. Leakage is impossible by design.

**Empirically (measured).** A live check confirms no *structural* leak that construction could miss:

| Probe | AUC vs churn | Reading |
|---|---|---|
| Row order &rarr; churn | 0.49863 | chance — no ordering leak |
| ID number &rarr; churn | 0.49838 | chance — no ID-encoding leak |
| ID % 100 &rarr; churn | 0.49924 | chance — no bucketing leak |
| Train/test ID overlap | 0 accounts | clean split |

All structural probes sit at ~0.499 while the model sits at 0.985 — the signal lives in behaviour, not artifacts. **Recency and balance-liveness dominance is legitimate signal, not leakage.**

## 5 · Takeaway for stakeholders

The model is, in plain terms, a **"going quiet" detector**: it fuses how recently a customer transacted, how often, and whether their wallet balance is still moving, and flags wallets fading toward silence *before* April arrives. Because every top driver is observable and actionable, the model is trustworthy enough to put in front of a retention team.
