# Customer Targeting in Marketing

Statistical learning, machine learning, and customer segmentation for deciding which customers should receive marketing attention — balancing expected spending, campaign-response likelihood, and prediction uncertainty.

**Team project — UCLA PIC 16B, Spring 2026**
Meichen Wan · Yushi Qin · Yuanting Xu

📄 Full write-up: [`report/16B_Final_Report.pdf`](report/16B_Final_Report.pdf)

## Overview

Using the Customer Personality Analysis dataset (2,213 customers after cleaning), this project combines four complementary analyses:

1. **Statistical inference** — Which customer characteristics are reliably associated with total spending?
2. **Spending prediction** — How much is each customer expected to spend, and how uncertain is that estimate?
3. **Response prediction** — Who is likely to respond to a campaign?
4. **Segmentation** — How do customers group by historical recency, frequency, and monetary value (RFM)?

The outputs are combined into a targeting strategy that prioritizes customers with high response probability, high expected revenue, and reasonably reliable predictions.

## Key results

### Total-spending prediction (averaged over 20 train–test repetitions)

| Model | Test R² | RMSE | Relative error |
|---|---:|---:|---:|
| **XGBoost** | **0.881** | **206.99** | **18.17%** |
| Neural network | 0.858 | 226.18 | 20.18% |
| Ridge | 0.655 | 352.69 | 32.34% |
| LASSO | 0.538 | 406.88 | 36.09% |
| Linear regression | 0.536 | 407.72 | 36.23% |

The gap between tree/neural models and linear models indicates substantial nonlinear structure in spending behavior.

### Prediction intervals (95% target coverage)

| Method | Coverage | Avg. width | Max subgroup violation |
|---|---:|---:|---:|
| Global conformal | 90.99% | 515 | 14.64% |
| Mondrian conformal | 95.95% | 708 | 4.09% |
| **Conformalized quantile regression (CQR)** | **94.14%** | **590** | **2.27%** |

CQR was selected for the best practical balance of coverage, interval width, and subgroup reliability.

### Campaign-response prediction

The selected model was a class-balanced Random Forest tuned with RandomizedSearchCV. It was chosen over a higher-accuracy Gradient Boosting model because it identified substantially more actual responders — the minority class that matters for targeting.

| Model | Accuracy | Recall (responders) | F1 (responders) | ROC-AUC |
|---|---:|---:|---:|---:|
| **Balanced RandomizedSearchCV Random Forest** | 86.91% | **55.71%** | **57.35%** | 87.69% |
| Default Gradient Boosting | 88.35% | 45.71% | 55.36% | 90.02% |

### RFM + K-Means segmentation (K = 4)

K was selected using the elbow method and silhouette scores (K = 3: 0.3771; K = 4: 0.3770), favoring finer, more actionable segments at effectively no loss in cohesion.

| Segment | Recency (days) | Frequency | Monetary ($) | Customers |
|---|---:|---:|---:|---:|
| Champions | 22.70 | 21.85 | 1,113.53 | 496 (22.4%) |
| At-Risk High Spenders | 72.59 | 21.55 | 1,159.62 | 550 (24.9%) |
| Promising Newcomers | 24.55 | 8.61 | 127.14 | 596 (26.9%) |
| Hibernating | 74.81 | 8.98 | 135.67 | 571 (25.8%) |

### Statistical inference highlights

- The baseline OLS model failed linearity, homoscedasticity, normality, and multicollinearity diagnostics, so final inference used a log-transformed outcome, weighted least squares, HC3 robust standard errors, and bootstrap confidence intervals.
- Catalog, store, and web purchase counts and income were all highly significant predictors of spending (p < 0.001).
- Monthly web visits were not significant once actual purchase behavior was controlled for (p = 0.138; 95% bootstrap CI crossed zero) — browsing frequency alone is not a reliable spending signal.
- Purchase channels, nonlinear terms, and customer controls were each jointly significant in partial Wald tests (all p < 0.001).

## Business takeaway

Historical value alone is not enough for targeting: every future high-value priority customer came from the historical high-value group, but only 15 of those customers (1.4%) remained future high-value priorities. The recommended strategy is therefore forward-looking:

- **High response + premium expected revenue** — prioritize for personalized, higher-investment campaigns.
- **Medium response + premium revenue** — selective promotions or A/B testing first.
- **Low response + high revenue** — retention and win-back efforts rather than costly acquisition-style campaigns.
- **High response + low revenue** — low-cost automated campaigns.
- **Low response + low revenue** — deprioritize to preserve marketing resources.

Prediction-interval width is used alongside expected value so that stable high-value customers can be distinguished from high-upside but higher-risk ones.

## Repository structure

```text
.
├── notebooks/
│   ├── run_basic_data.ipynb            # Data overview and exploratory summaries
│   ├── project_graphs.ipynb            # Report figures: EDA and diagnostics
│   ├── run_assump.ipynb                # Regression assumption checks and inference
│   ├── run_models.ipynb                # Spending-model comparison
│   ├── feature_selection_rf_gb_fnn.ipynb  # Response models: RF / GB / FNN
│   ├── k_means_rfm.ipynb               # RFM construction and K-Means segments
│   └── rfm_matrix_and_csv_only.ipynb   # Historical vs. future value matrices
├── src/
│   ├── data_cleaning.py                # Raw data → marketing_campaign_cleaned.csv
│   ├── eda_feature_selection.py        # EDA, feature and interaction screening
│   ├── assumption_checker.py           # Custom LinearRegressionChecker diagnostics
│   ├── Assump_check.py                 # Baseline OLS diagnostics
│   ├── Assump_check_fix.py             # Refined log-WLS model
│   ├── Inference_test.py               # Coefficient, Wald, bootstrap inference
│   ├── All_spending_models.py          # Spending models incl. XGBoost and NN
│   ├── Models1_Diagnostics.py          # Repeated-run model diagnostics
│   ├── residual_error_analysis.py      # XGBoost residual/error analysis
│   ├── xgb_conformal_intervals.py      # Global / Mondrian / CQR intervals
│   └── business_analysis.py            # Targeting tiers and priority customers
├── data/
│   └── README.md                       # Dataset source and placement
└── report/
    └── 16B_Final_Report.pdf            # Full final report
```

## Data

The dataset is **Customer Personality Analysis** from Kaggle:
https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis

The raw data file is not redistributed in this repository. See [`data/README.md`](data/README.md) for how to obtain and place it. After cleaning (dropping missing-income rows and implausible birth years, and engineering total spending, age, children, and related features), the analysis uses 2,213 customers.

## Reproducing the analysis

```bash
pip install -r requirements.txt
```

1. Download `marketing_campaign.csv` (tab-separated) from Kaggle and place it in the project root.
2. Run `src/data_cleaning.py` from the project root to produce `marketing_campaign_cleaned.csv`.
3. Run the notebooks and scripts in the order implied by the structure above. Most scripts and notebooks expect `marketing_campaign_cleaned.csv` in the current working directory and write intermediate CSVs/figures to local output folders (for example `sl_results/`, `all_model_results/`, `conformal_results_xgb/`, and `business_analysis/`), which later steps read.

Notebooks are committed with their outputs so the results and figures can be reviewed without re-running the full pipeline.

## Methods and tools

Python · pandas · NumPy · scikit-learn · XGBoost · PyTorch · statsmodels · SciPy · matplotlib · seaborn

OLS/WLS regression with HC3 robust standard errors · bootstrap inference · partial Wald tests · Ridge/LASSO · Random Forest · Gradient Boosting · feed-forward neural network · conformal prediction (global, Mondrian, CQR) · RFM analysis · K-Means clustering

## Limitations

- The data are observational and historical, so the inference results are associations, not causal effects of marketing actions.
- Campaign responders are the minority class, so accuracy alone is misleading; model selection therefore emphasized responder recall and F1.
- Spending is concentrated among a small group of high-value customers, making extreme spenders intrinsically harder to predict — one reason interval estimates accompany point predictions.
- Segment labels and targeting tiers are decision aids derived from this dataset, not guarantees of future behavior.
