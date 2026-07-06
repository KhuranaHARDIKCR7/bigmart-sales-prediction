# BigMart Sales Prediction — Stacking Ensemble

A supervised machine learning project that predicts item-level outlet sales for BigMart stores using a two-layer stacking ensemble of **Decision Tree**, **Random Forest**, and **XGBoost** regressors, with a **Ridge Regression** meta-learner.

Built as part of a research internship at the **Design Innovation Centre (DIC), IIT Roorkee**. Extends a reference paper (IJARSCT, 2025) that used a single Decision Tree — achieving approximately **15-20% improvement in MAE** and **~16% improvement in R²**.

---

## Results

| Model | MAE | RMSE | R² | MAPE% |
|---|---|---|---|---|
| **Stacking Ensemble** | **725.17** | **1,037.76** | **0.6038** | 58.94% |
| Random Forest (Tuned) | 723.11 | 1,038.49 | 0.6032 | 56.22% |
| Random Forest (Baseline) | 749.83 | 1,080.16 | 0.5707 | 57.56% |
| XGBoost (Tuned) | 754.90 | 1,082.78 | 0.5686 | 58.35% |
| XGBoost (Baseline) | 776.78 | 1,111.71 | 0.5453 | 60.50% |
| Decision Tree (Tuned) | 801.51 | 1,161.88 | 0.5033 | 60.66% |
| Decision Tree (Baseline) | 1,040.42 | 1,518.89 | 0.1512 | 70.47% |

> Reference paper baseline: Decision Tree only, R² ≈ 0.48–0.52 (estimated)

---

## Project Structure

```
bigmart-sales-prediction/
├── notebook/
│   └── BigMart_Sales_Analysis.ipynb   # Full pipeline: EDA → cleaning → FE → modelling
├── data/
│   ├── Train.csv                       # Training set (8,523 rows × 12 columns)
│   └── Test.csv                        # Test set (5,681 rows × 11 columns)
├── outputs/
│   ├── model_comparison.csv            # Logged metrics for all 7 model runs
│   └── preds.csv                       # Final predictions on test set
├── figures/                            # All EDA and model evaluation plots
│   ├── eda_*.png                       # 10 EDA visualisations
│   ├── model_comparison_chart.png
│   ├── actual_vs_predicted.png
│   ├── residuals_analysis.png
│   ├── feature_importance.png
│   └── ...
├── references/
│   └── Sales_Forecasting_Reference_Paper.pdf
├── .gitignore
└── README.md
```

---

## Methodology

### 1. Exploratory Data Analysis
11 visualisations covering missing value analysis, target distribution, feature distributions, categorical effects on sales, outlet performance, and correlation analysis.

Key findings:
- **Item_MRP** is the dominant predictor (Pearson r ≈ 0.57)
- **Outlet_Type** is the strongest categorical predictor — Supermarket Type 3 generates 3–4× the sales of Grocery Stores
- Item_MRP shows a **4-modal distribution** indicating natural price tiers
- 17.2% of `Item_Weight` and 28.3% of `Outlet_Size` values are missing

### 2. Data Cleaning

| Issue | Solution |
|---|---|
| `Item_Weight` — 17.2% missing | Per-item mean imputation via `Item_Identifier`; remaining → global mean |
| `Outlet_Size` — 28.3% missing | Modal imputation per `Outlet_Type` |
| `Item_Fat_Content` — 5 label variants | Standardised to 2 categories: `Low Fat`, `Regular` |
| `Item_Visibility` — 6.5% zeros | Replaced with per-item mean visibility |

### 3. Feature Engineering

| Feature | Derivation | Rationale |
|---|---|---|
| `Outlet_Age` | `2013 - Outlet_Establishment_Year` | Older stores have established customer bases |
| `Item_Category` | First 2 chars of `Item_Identifier` (FD / DR / NC) | Captures broad category behaviour |
| `Visibility_Mean_Ratio` | `Item_Visibility / per-item mean` | Relative shelf prominence over absolute |
| `MRP_Level` | `Item_MRP` binned into 4 ordinal groups | Captures non-linear price-tier effects |

7 categorical columns label-encoded. Final feature matrix: **14 columns** (vs original 11).

### 4. Stacking Ensemble Architecture

```
LAYER 1 — BASE LEARNERS  (Out-of-fold predictions via 5-fold CV)
─────────────────────────────────────────────────────────────────
  Decision Tree    max_depth=15, min_samples_split=10, max_features=sqrt
  Random Forest    n_estimators=300, max_depth=15, max_features=0.5
  XGBoost          n_estimators=500, lr=0.05, max_depth=6,
                   subsample=0.8, colsample_bytree=0.8, alpha=0.1

LAYER 2 — META-LEARNER
─────────────────────────────────────────────────────────────────
  Ridge Regression (alpha=1.0)  →  Final Item_Outlet_Sales prediction
```

5-fold cross-validation generates out-of-fold predictions for the meta-learner, preventing data leakage.

### 5. Evaluation
Split: 80% train (6,819 rows) / 20% validation (1,705 rows). Metrics: MAE, RMSE, R², MAPE. All runs auto-logged to `outputs/model_comparison.csv`.

---

## Dataset

**Source:** [BigMart Sales Data — Kaggle](https://www.kaggle.com/datasets/brijbhushannanda1979/bigmart-sales-data)

- **Train.csv** — 8,523 rows, 12 columns (includes target: `Item_Outlet_Sales`)
- **Test.csv** — 5,681 rows, 11 columns
- Context: 2013 sales data for 1,559 unique products across 10 BigMart stores

---

## How to Run

```bash
# Clone the repo
git clone https://github.com/KhuranaHARDIKCR7/bigmart-sales-prediction.git
cd bigmart-sales-prediction

# Install dependencies
pip install pandas numpy scikit-learn xgboost matplotlib seaborn

# Open the notebook
jupyter notebook notebook/BigMart_Sales_Analysis.ipynb
```

The notebook runs end-to-end: EDA → cleaning → feature engineering → model training → stacking ensemble → evaluation.

---

## Reference Paper

> *"BigMart Sales Forecasting Using Decision Tree Regression for Smart Inventory Management"*  
> IJARSCT — Vol. 5, Issue 1, August 2025

PDF included in `references/`. This project extends the baseline with ensemble methods, cross-validated feature engineering, and rigorous multi-metric evaluation.

---

## Author

**Hardik Khurana**  
B.Tech Computer Science and Engineering (Mathematics and Computing)  
Netaji Subhas University of Technology (NSUT), New Delhi

*Research Internship — Design Innovation Centre (DIC), IIT Roorkee*  
Supervisor: Prof. Tarun Sharma | Duration: May–July 2026
