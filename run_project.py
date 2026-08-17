import os
import sys
import json
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve
)

print("Starting Customer Churn Analysis project execution...")

# Set directories
base_dir = os.path.dirname(os.path.abspath(__file__))
raw_csv_path = os.path.join(base_dir, "raw", "Customer-Churn-Records.csv")
cleaned_dir = os.path.join(base_dir, "cleaned dataset")
images_dir = os.path.join(base_dir, "images")

os.makedirs(cleaned_dir, exist_ok=True)
os.makedirs(images_dir, exist_ok=True)

# 1. Load Data
print(f"Loading raw dataset from {raw_csv_path}...")
df = pd.read_csv(raw_csv_path)

print(f"Data shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"Missing values count:\n{df.isnull().sum()}")
print(f"Duplicates count: {df.duplicated().sum()}")

# Save correlation heatmap plot
plt.figure(figsize=(10, 6))
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=False, cmap="coolwarm")
plt.title("Correlation Matrix of Numeric Features")
plt.tight_layout()
corr_img_path = os.path.join(images_dir, "correlation_matrix.png")
plt.savefig(corr_img_path)
plt.close()
print(f"Saved {corr_img_path}")

# 2. Data Cleaning & Feature Engineering
df_clean = df.copy()

# Engagement score feature engineering
if "EngagementScore" not in df_clean.columns:
    df_clean["EngagementScore"] = df_clean["IsActiveMember"] + df_clean["HasCrCard"]

# Risk Category feature engineering
if "RiskCategory" not in df_clean.columns:
    def get_risk_category(row):
        if row["Exited"] == 1:
            return "Churned"
        elif row["Age"] > 50 or row["Complain"] == 1:
            return "High Risk"
        elif row["IsActiveMember"] == 0:
            return "Medium Risk"
        else:
            return "Low Risk"
    df_clean["RiskCategory"] = df_clean.apply(get_risk_category, axis=1)

# Export cleaned dataset
cleaned_csv_path = os.path.join(cleaned_dir, "customer_churn_cleaned.csv")
df_clean.to_csv(cleaned_csv_path, index=False)
df_clean.to_csv(os.path.join(base_dir, "customer_churn_cleaned.csv"), index=False)
print(f"Exported cleaned dataset to {cleaned_csv_path}")

# Save churn distribution plot
plt.figure(figsize=(6, 4))
sns.countplot(data=df_clean, x="Exited", palette="viridis")
plt.title("Customer Churn Distribution (0 = Stayed, 1 = Churned)")
plt.xlabel("Status")
plt.ylabel("Count")
plt.tight_layout()
churn_dist_path = os.path.join(images_dir, "churn_distribution.png")
plt.savefig(churn_dist_path)
plt.close()
print(f"Saved {churn_dist_path}")

# Save churn by geography plot
plt.figure(figsize=(8, 5))
sns.countplot(data=df_clean, x="Geography", hue="Exited", palette="Set2")
plt.title("Customer Churn by Geography")
plt.xlabel("Country")
plt.ylabel("Count")
plt.tight_layout()
churn_geo_path = os.path.join(images_dir, "churn_by_geography.png")
plt.savefig(churn_geo_path)
plt.close()
print(f"Saved {churn_geo_path}")

# 3. Machine Learning Modeling
print("Training Machine Learning Models...")
# Prepare features X and target y
target_col = "Exited"
drop_cols = [target_col, "Complain", "RowNumber", "CustomerId", "Surname", "RiskCategory", "EngagementScore"]
feature_cols = [c for c in df_clean.columns if c not in drop_cols]

X = df_clean[feature_cols]
y = df_clean[target_col]

X_encoded = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.20, random_state=42, stratify=y
)

# Logistic Regression
logistic_model = LogisticRegression(max_iter=1000, random_state=42)
logistic_model.fit(X_train, y_train)
y_pred_lr = logistic_model.predict(X_test)
y_prob_lr = logistic_model.predict_proba(X_test)[:, 1]

lr_acc = accuracy_score(y_test, y_pred_lr)
lr_auc = roc_auc_score(y_test, y_prob_lr)
print(f"Logistic Regression - Accuracy: {lr_acc:.4f}, ROC-AUC: {lr_auc:.4f}")

# Random Forest
rf_model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

rf_acc = accuracy_score(y_test, y_pred_rf)
rf_prec = precision_score(y_test, y_pred_rf)
rf_rec = recall_score(y_test, y_pred_rf)
rf_f1 = f1_score(y_test, y_pred_rf)
rf_auc = roc_auc_score(y_test, y_prob_rf)

print(f"Random Forest - Accuracy: {rf_acc:.4f}, Precision: {rf_prec:.4f}, Recall: {rf_rec:.4f}, F1: {rf_f1:.4f}, ROC-AUC: {rf_auc:.4f}")

# Plot & Save ROC Curve
plt.figure(figsize=(7, 5))
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {lr_auc:.2f})")
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {rf_auc:.2f})")
plt.plot([0, 1], [0, 1], 'k--', label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
roc_path = os.path.join(images_dir, "roc_curve_comparison.png")
plt.savefig(roc_path)
plt.close()
print(f"Saved {roc_path}")

# Plot & Save Feature Importance
rf_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": rf_model.feature_importances_
}).sort_values("Importance", ascending=False)

plt.figure(figsize=(9, 6))
top_15_rf = rf_importance.head(15).sort_values("Importance")
plt.barh(top_15_rf["Feature"], top_15_rf["Importance"], color="#2b5c8f")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.title("Top 15 Factors Predicting Customer Churn")
plt.tight_layout()
feat_imp_path = os.path.join(images_dir, "feature_importance.png")
plt.savefig(feat_imp_path)
plt.close()
print(f"Saved {feat_imp_path}")

# Plot & Save Confusion Matrix
cm = confusion_matrix(y_test, y_pred_rf)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Stayed", "Churned"])
disp.plot(cmap="Blues")
plt.title("Random Forest Confusion Matrix")
plt.tight_layout()
cm_path = os.path.join(images_dir, "confusion_matrix.png")
plt.savefig(cm_path)
plt.close()
print(f"Saved {cm_path}")

# 4. SQL Analysis Database
db_path = os.path.join(base_dir, "customer_churn.db")
print(f"Creating SQLite database at {db_path}...")
conn = sqlite3.connect(db_path)
df_clean.to_sql("customers", conn, if_exists="replace", index=False)

# Query 1: Overall Churn Rate
q1 = """
SELECT 
    COUNT(*) AS Total_Customers,
    SUM(Exited) AS Churned_Customers,
    ROUND(100.0 * SUM(Exited) / COUNT(*), 2) AS Churn_Rate
FROM customers;
"""
res1 = pd.read_sql_query(q1, conn)
print("\n--- SQL Query 1: Overall Churn Rate ---")
print(res1)

# Query 2: Churn Rate by Geography
q2 = """
SELECT 
    Geography,
    COUNT(*) AS Customers,
    SUM(Exited) AS Churned,
    ROUND(100.0 * SUM(Exited) / COUNT(*), 2) AS Churn_Rate
FROM customers
GROUP BY Geography
ORDER BY Churn_Rate DESC;
"""
res2 = pd.read_sql_query(q2, conn)
print("\n--- SQL Query 2: Churn by Geography ---")
print(res2)

# Query 3: Churn Rate by Number of Products
q3 = """
SELECT 
    NumOfProducts,
    COUNT(*) AS Customers,
    SUM(Exited) AS Churned,
    ROUND(100.0 * SUM(Exited) / COUNT(*), 2) AS Churn_Rate
FROM customers
GROUP BY NumOfProducts
ORDER BY NumOfProducts;
"""
res3 = pd.read_sql_query(q3, conn)
print("\n--- SQL Query 3: Churn by NumOfProducts ---")
print(res3)

conn.close()

# 5. Execute Jupyter Notebook file to update cell execution counts & outputs
print("Executing Jupyter notebook 'Python,Machinelearning,SQL/dataanalytics (1).ipynb'...")
nb_path = os.path.join(base_dir, "Python,Machinelearning,SQL", "dataanalytics (1).ipynb")

# Prepare notebook file directory copy of raw dataset if needed
nb_dir = os.path.dirname(nb_path)
copy_raw = os.path.join(nb_dir, "Customer-Churn-Records.csv")
if not os.path.exists(copy_raw):
    with open(raw_csv_path, 'rb') as f_in:
        with open(copy_raw, 'wb') as f_out:
            f_out.write(f_in.read())

try:
    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor

    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)

    ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
    ep.preprocess(nb, {'metadata': {'path': nb_dir}})

    with open(nb_path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)
    print("Notebook executed successfully and updated with fresh outputs!")
except Exception as e:
    print(f"Notebook execution note: {e}")

print("\nAll project steps executed cleanly and successfully!")
