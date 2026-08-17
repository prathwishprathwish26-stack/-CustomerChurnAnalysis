# 📊 Customer Churn Analysis & Machine Learning Prediction

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-1.0+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-3.0+-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![PowerBI](https://img.shields.io/badge/Power_BI-Dashboard-F2C811?style=for-the-badge&logo=powerbi&logoColor=black)

An end-to-end data analytics, SQL intelligence, and machine learning project focused on predicting customer churn for a banking institution. This project identifies critical churn drivers, evaluates predictive classification models, and provides actionable business strategies to maximize customer retention.

---

## 📌 Executive Summary & Key Business Insights

- **Overall Churn Rate**: **20.38%** (2,038 out of 10,000 customers churned).
- **Geographic Impact**: Customers in **Germany** exhibit a significantly higher churn rate (**32.44%**) compared to **France (16.17%)** and **Spain (16.67%)**.
- **Product Portfolio Vulnerability**: Customers with **3 or 4 products** have alarmingly high churn rates (**82.71%** and **100.00%** respectively), signaling product overload or poor customer fit.
- **Top Machine Learning Model**: The **Random Forest Classifier** achieved an outstanding **85.35% Accuracy** and an **ROC-AUC score of 0.8681**, outperforming Logistic Regression (**81.35% Accuracy, 0.7602 ROC-AUC**).

---

## 📁 Repository Structure

```g
CustomerChurnAnalysis/
├── raw/
│   └── Customer-Churn-Records.csv           # Raw original customer dataset (10,000 records)
├── cleaned dataset/
│   └── customer_churn_cleaned.csv         # Cleaned and feature-engineered dataset
├── Python,Machinelearning,SQL/
│   └── dataanalytics (1).ipynb              # Full exploratory analysis & ML Jupyter notebook
├── powerBI/
│   └── dataanalyticspowerbi.pbix            # Interactive Power BI dashboard file
├── CustomerChurnAnalysis.README/
│   └── Customer_Churn_Analytics_README.docx # Original analysis documentation
├── images/
│   ├── churn_distribution.png              # Churn target distribution chart
│   ├── churn_by_geography.png              # Geographic churn analysis chart
│   ├── correlation_matrix.png              # Correlation heatmap of features
│   ├── roc_curve_comparison.png            # ROC Curves (Logistic Regression vs Random Forest)
│   ├── feature_importance.png              # Top 15 Random Forest feature importances
│   └── confusion_matrix.png                # Final model confusion matrix
├── customer_churn.db                        # SQLite database populated with customer data
├── run_project.py                           # Automated execution pipeline script
├── README.md                                # Comprehensive project documentation
└── .gitignore                               # Standard git ignore file
```

---

## 🔬 Methodology & Pipeline Architecture

```mermaid
flowchart LR
    A[Raw CSV Data] --> B[Data Cleaning & Feature Engineering]
    B --> C[Exploratory Data Analysis]
    C --> D[Machine Learning Models]
    B --> E[SQLite Database Setup]
    E --> F[SQL Analytics & Aggregations]
    D & F --> G[Power BI Dashboard Visualization]
```

### 1. Data Cleaning & Feature Engineering
- Identified and verified 0 missing values and 0 duplicate rows across 10,000 customer records.
- Engineered **EngagementScore** based on active membership (`IsActiveMember`) and credit card ownership (`HasCrCard`).
- Categorized risk tiers (**RiskCategory**) into *High Risk*, *Medium Risk*, *Low Risk*, and *Churned*.

### 2. Exploratory Data Analysis & Visualizations
<p align="center">
  <img src="images/churn_distribution.png" width="45%" title="Churn Distribution" />
  <img src="images/churn_by_geography.png" width="45%" title="Churn by Geography" />
</p>

---

## 🤖 Machine Learning Model Benchmarks

Two primary predictive models were trained on an 80/20 train-test split with stratified sampling:

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 81.35% | 0.5821 | 0.2868 | 0.3842 | 0.7602 |
| **Random Forest (Balanced)** 🏆 | **85.35%** | **0.6471** | **0.6201** | **0.6333** | **0.8681** |

<p align="center">
  <img src="images/roc_curve_comparison.png" width="45%" title="ROC Curve Comparison" />
  <img src="images/feature_importance.png" width="45%" title="Feature Importance" />
</p>

---

## 🗄️ SQL Data Intelligence

The cleaned data is populated into an **SQLite database (`customer_churn.db`)** to run key business intelligence queries:

### Query: Churn Rate by Geography
```sql
SELECT 
    Geography,
    COUNT(*) AS Customers,
    SUM(Exited) AS Churned,
    ROUND(100.0 * SUM(Exited) / COUNT(*), 2) AS Churn_Rate
FROM customers
GROUP BY Geography
ORDER BY Churn_Rate DESC;
```
**Results:**
- **Germany**: 2,509 Customers | 814 Churned | **32.44% Churn Rate**
- **Spain**: 2,477 Customers | 413 Churned | **16.67% Churn Rate**
- **France**: 5,014 Customers | 811 Churned | **16.17% Churn Rate**

---

## 📊 Power BI Dashboard

The repository includes a standalone Power BI report (`powerBI/dataanalyticspowerbi.pbix`) offering interactive drill-down capabilities across customer demographics, credit scores, satisfaction scores, and risk classifications.

---

## 🚀 How to Run the Project Locally

### Prerequisites
- Python 3.10+
- Installed packages: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `sqlite3`, `jupyter`

### Step-by-Step Execution
1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/CustomerChurnAnalysis.git
   cd CustomerChurnAnalysis
   ```
2. Run the end-to-end Python pipeline script:
   ```bash
   python run_project.py
   ```
3. Open the Power BI dashboard:
   - Double-click `powerBI/dataanalyticspowerbi.pbix` in Power BI Desktop.

---

## 📜 License & Author

- **Author**: Data Analytics Team
- **License**: MIT License
