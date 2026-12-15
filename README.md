# Simulation Tool for Economic Crisis Prediction  
*A Financial Crisis Early Warning System (EWS) for the United States and the United Kingdom (1870–2020)*

This repository contains a **policy-oriented simulation tool** for estimating the probability of systemic banking crises using long-run macro-financial indicators and market-based behavioural proxies. The project is developed as part of an **MSc Data Science dissertation** and is designed to reflect how Early Warning Systems (EWS) are used in real macroprudential surveillance—to flag periods of elevated systemic risk rather than to predict exact crisis years with certainty.

---

## Project Overview

Financial crises are rare, endogenous, and highly disruptive. This project formulates crisis prediction as a **forward-looking supervised classification problem**, where each year is assigned a probability of a crisis occurring within a fixed forecast horizon.

Rather than maximising raw accuracy, the system emphasises **operational usefulness**:
- timely detection of rising systemic risk,
- constrained alerting under limited supervisory capacity,
- interpretability and robustness suitable for policy environments.

Alerts are generated using an **alert budget** (e.g. flag only the top 20% highest-risk years), reflecting the reality that policymakers cannot respond to every warning signal.

---

## Key Design Principles

The workflow prioritises:

- **Time-consistent validation**  
  No future information is used in preprocessing, scaling, or threshold selection.

- **Leakage-safe feature engineering**  
  All transformations respect the information set available at each point in time.

- **Rare-event evaluation**  
  Performance is assessed using event-level recall, PR-AUC, and calibration metrics rather than accuracy.

- **Interpretability and transparency**  
  Model outputs are explained using SHAP-style feature attribution and structured ablation analysis.

---

## Data

This study uses the **JST Macrohistory Database (Release 6)** and its associated financial crisis chronology.

- **Countries:** United States, United Kingdom  
- **Frequency:** Annual  
- **Period:** 1870–2020 (subject to variable availability)  
- **Target:** Forward-looking systemic banking crisis indicator  

The crisis labels are based on the JST systemic banking crisis chronology, which is widely used in the financial stability literature.

> Data access and documentation:  
> https://www.macrohistory.net/database/

---

## Method Summary

### 1) Target Construction (Forecast Horizon)
The target variable is forward-looking: a year is labelled positive if a crisis occurs within the next *H* years (typically *H = 2*).  
This ensures the model generates **early warnings**, not contemporaneous crisis detection.

### 2) Cleaning and Transformations (Leakage-Safe)
Historical macro-financial data contains substantial missingness, especially in early periods. The pipeline uses:
- forward-fill within country (short, capped window),
- **training-only median imputation** for remaining gaps,
- explicit **missingness indicators** to preserve information in data availability patterns.

Backward filling was explicitly avoided due to look-ahead bias.

### 3) Standardisation
Continuous features are z-score standardised using **training-set statistics only**.  
The same preprocessing logic is applied across models to ensure comparability.

### 4) Modelling
Models explored include:
- **Logistic Regression** (econometric benchmark and final reference model),
- Random Forest,
- Gradient Boosting,
- Support Vector Machine,
- Neural Network (MLP).

Final emphasis is placed on **out-of-sample stability, interpretability, and policy defensibility**, rather than marginal performance gains.

### 5) Class Imbalance Handling
Systemic crises are rare. The framework therefore focuses on:
- class-aware training (where applicable),
- probability thresholding via alert budgets,
- **event-level evaluation** rather than point-wise accuracy.

### 6) Evaluation
Reported metrics include:
- **Event-level recall** (whether each crisis is preceded by at least one alert),
- **PR-AUC** (ranking quality under imbalance),
- **Brier score** (probability calibration),
- realised alert rates under fixed budgets.

### 7) Interpretability and Robustness
- **SHAP explanations** are used to identify global and local drivers of predicted risk.
- An **ablation study** evaluates the contribution of:
  - macro-financial indicators,
  - behavioural / market-based proxies,
  - explicit missingness indicators.

---

---

## Repository Structure

```
.
├── app/
│   ├── streamlit_app.py                  # Interactive EWS dashboard
│   └── 240377687_Nakshatra_aditya(Jupyter).ipynb   # Dissertation notebook
├── src/financial_crisis_ews/
│   ├── io.py                             # Excel loading + column checks
│   ├── features.py                       # Leakage-safe feature engineering
│   ├── evaluation.py                     # Rare-event metrics
│   └── train.py                          # Rolling-origin training CLI
├── tests/
├── pyproject.toml
└── README.md
```

---

## Installation

### Prerequisites
- Python 3.10+
- The JST Macrohistory Database (Release 6), available from
  [macrohistory.net](https://www.macrohistory.net/database/). It is not
  redistributed here.

### Setup

```bash
git clone https://github.com/nakshatraaditya/An-Early-Warning-System-for-Systemic-Banking-Crises-.git
cd An-Early-Warning-System-for-Systemic-Banking-Crises-
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

---

## Running the Model

Train and evaluate across rolling origins:

```bash
ews-train --raw-file path/to/JSTdatasetR6.xlsx
```

The module form is equivalent:

```bash
python -m financial_crisis_ews.train --raw-file path/to/JSTdatasetR6.xlsx
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--raw-file` | required | Path to `JSTdatasetR6.xlsx` |
| `--countries` | `USA UK` | JST country names to include, or `all` |
| `--target-col` | `crisisJST` | Crisis onset column |
| `--budget` | `0.20` | Alert budget (share of training-period years that would be flagged) |
| `--horizon` | `2` | Warning horizon in years |
| `--step-years` | `10` | Rolling window step |
| `--min-train-years` | `30` | Minimum training span |
| `--reports-dir` | `reports` | Output directory |

Outputs in `<reports-dir>/`:

- `rolling_metrics.csv`: one row per fold (cutoff, last training year, PR-AUC,
  Brier, threshold, realised alert rate, crises scored and warned, confusion
  counts).
- `oos_predictions.csv`: every out-of-sample country-year with its probability,
  alert and fold.

The console prints **pooled** out-of-sample metrics. Each fold holds about 20
country-years with one or two positives, so per-fold PR-AUC is very noisy;
quote the pooled numbers.

### Evaluation design

For a cutoff year `c` the model is trained on years `< c - horizon` and tested
on `[c, c + step)`.

- **Embargo.** The label of year `t` asks whether a crisis starts in
  `t+1 .. t+horizon`, so the last `horizon` years before the cutoff are left
  out of training. Otherwise their labels would be built from crises inside the
  test window.
- **Fold-local preprocessing.** Median imputation and standardisation are
  fitted on each fold's training rows only.
- **Frozen threshold.** The alert threshold is the `1 - budget` quantile of the
  model's *training-period* probabilities, so the realised test alert rate is
  reported rather than forced to equal the budget.
- **Labels by calendar year.** The target is looked up by year, not row
  position, so it stays correct across the excluded war years; years whose
  outcome is unknown (the last `horizon` years of the sample) are dropped
  instead of being labelled "no crisis".
- **Event recall.** A crisis counts as warned if any alert falls in the
  `horizon` years before it. A crisis is only scored when part of its warning
  window lies inside the evaluated period.

The dashboard uses the dissertation's fixed split (train < 1970, validation
1970–1989, test ≥ 1990) with the same embargo before each boundary, and freezes
its threshold on the validation period.

---

## Running the Dashboard

```bash
streamlit run app/streamlit_app.py
```

Place `JSTdatasetR6.xlsx` in `app/` (or point `EWS_JST_XLSX` at it) and the
dashboard picks it up automatically; otherwise it prompts you to upload the
file. Feature engineering is imported from `src/financial_crisis_ews`, so the
dashboard and the CLI can no longer drift apart.

---

## Tests

```bash
pytest
```

```bash
ruff check src tests app
```

The suite runs on synthetic data with the JST R6 column names (the real
database is not redistributed). It covers feature engineering, the rare-event
metrics, the rolling evaluation (including tests that perturbing later years
cannot change a fold's predictions and that training stops a full horizon
before each test window), the CLI, and a Streamlit `AppTest` smoke test that
renders the dashboard and runs every on-demand button.
