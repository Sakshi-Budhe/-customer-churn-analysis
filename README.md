# Customer Churn Analysis & Prediction 📊

A complete end-to-end data analysis project to identify and predict customer churn using Python and Power BI.

---

## Project Overview

This project analyzes a telecom company's customer data to:
- Identify key reasons why customers leave (churn)
- Build a machine learning model to predict churn
- Visualize insights through an interactive Power BI dashboard

**Dataset:** Telco Customer Churn (Kaggle)  
**Records:** 7,032 customers  
**Tools:** Python, SQL, Power BI, Scikit-learn

---

## Key Findings 🔍

| Finding | Insight |
|---|---|
| Overall Churn Rate | 26.7% customers churned |
| Contract Type | Month-to-month customers churn at 42.7% vs 2.8% for two-year contracts |
| Tenure | New customers (0-6 months) have ~50% churn rate |
| Internet Service | Fiber optic users churn at 41.9% — highest among all services |
| Monthly Charges | High-charge customers churn at nearly 2x the rate |

---

## Tech Stack 🛠️

| Tool | Usage |
|---|---|
| Python | Data cleaning, EDA, ML model |
| Pandas | Data manipulation |
| Seaborn & Matplotlib | Data visualization |
| Scikit-learn | Machine learning |
| SQL (SQLite) | Data querying |
| Power BI | Interactive dashboard |
| GitHub | Version control |

---

## Project Structure 📁

```
customer-churn-analysis/
  ├── data/
  │   └── telco_churn.csv
  ├── customer_churn_project.py
  ├── dashboard/
  │   └── Customer_Churn_Dashboard.pbix
  ├── screenshots/
  │   ├── eda_01_churn_distribution.png
  │   ├── eda_02_churn_by_contract.png
  │   ├── eda_03_tenure_vs_churn.png
  │   ├── eda_04_monthly_charges.png
  │   ├── eda_05_internet_service.png
  │   ├── eda_06_correlation_heatmap.png
  │   ├── model_01_confusion_matrices.png
  │   ├── model_02_roc_curve.png
  │   └── model_03_feature_importance.png
  └── README.md
```

---

## EDA Charts 📈

### 1. Churn Distribution
- 5,163 customers retained vs 1,869 churned
- Overall churn rate: 26.7%

### 2. Churn by Contract Type
- Month-to-month: 42.7% churn
- One year: 11.3% churn
- Two year: 2.8% churn

### 3. Tenure vs Churn
- Customers with less than 6 months tenure have ~50% churn rate
- Customers with 60+ months tenure have only ~5% churn rate

### 4. Monthly Charges vs Churn
- High charge customers (₹70+) churn at 2x the rate of low charge customers

### 5. Churn by Internet Service
- Fiber optic: 41.9% churn
- DSL: 19.0% churn
- No internet: 7.4% churn

### 6. Correlation Heatmap
- Tenure has strongest negative correlation with churn (-0.35)
- Monthly charges have positive correlation with churn (+0.19)

---

## Machine Learning Model 🤖

Two models were trained and compared:

| Model | AUC-ROC Score |
|---|---|
| Logistic Regression | 0.84 |
| Random Forest | 0.83 |

### Top Churn Drivers (Random Forest Feature Importance)
1. Tenure
2. Total Charges
3. Monthly Charges
4. Internet Service — Fiber Optic
5. Contract — Two Year

---

## Power BI Dashboard 📊

Interactive dashboard with 4 visuals and 2 slicers:
- KPI Card — Overall Churn Rate
- Bar Chart — Churn by Contract Type
- Donut Chart — Churn by Internet Service
- Line Chart — Churn Rate vs Tenure
- Slicer — Filter by Contract Type
- Slicer — Filter by Internet Service

---

## Business Recommendations 💡

1. **Target month-to-month customers** — offer discounts to convert them to long-term contracts
2. **Focus on new customers (0-6 months)** — improve onboarding experience to reduce early churn
3. **Investigate Fiber Optic service** — high churn suggests quality or pricing issues
4. **Retention offers for high-charge customers** — they are most likely to leave

---

## How to Run 🚀

1. Clone the repository
```bash
git clone https://github.com/Sakshi-Budhe/-customer-churn-analysis.git
```

2. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Run the Python script
```bash
python customer_churn_project.py
```

4. Open Power BI dashboard
```
dashboard/Customer_Churn_Dashboard.pbix
```

---

## Dataset Source 📥

Telco Customer Churn Dataset — Kaggle  
Link: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

---

## Author

**Sakshi Budhe**  
GitHub: https://github.com/Sakshi-Budhe

---


