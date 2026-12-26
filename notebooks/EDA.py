
# ============================================================
# CUSTOMER CHURN PREDICTION - EXPLORATORY DATA ANALYSIS (EDA)
# File: 02_eda.py
# ============================================================

# 1. IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (9, 5)

# 2. LOAD DATASET

df = pd.read_csv("../data/cleaned_churn_data.csv")

print("\n========== DATASET OVERVIEW ==========")

print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# 3. CHECK MISSING VALUES

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum().sort_values(ascending=False).head(15))

# 4. CREATE OUTPUT FOLDER

os.makedirs("../outputs/eda", exist_ok=True)

# 5. CHURN DISTRIBUTION

print("\n========== CHURN DISTRIBUTION ==========")

churn_counts = df["Churn Label"].value_counts()
print(churn_counts)

churn_percentage = df["Churn Label"].value_counts(normalize=True) * 100
print("\nChurn Percentage:")
print(churn_percentage.round(2))

plt.figure()
sns.countplot(data=df, x="Churn Label")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn Status")
plt.ylabel("Number of Customers")
plt.savefig("../outputs/eda/01_churn_distribution.png",
            bbox_inches="tight")
plt.show()

# 6. GENDER VS CHURN

plt.figure()
sns.countplot(data=df, x="Gender", hue="Churn Label")
plt.title("Gender vs Customer Churn")
plt.xlabel("Gender")
plt.ylabel("Number of Customers")
plt.savefig("../outputs/eda/02_gender_vs_churn.png",
            bbox_inches="tight")
plt.show()

# 7. CONTRACT VS CHURN

plt.figure()
sns.countplot(data=df, x="Contract", hue="Churn Label")
plt.title("Contract Type vs Customer Churn")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.xticks(rotation=15)
plt.savefig("../outputs/eda/03_contract_vs_churn.png",
            bbox_inches="tight")
plt.show()

# 8. TENURE VS CHURN

plt.figure()
sns.histplot(
    data=df,
    x="Tenure Months",
    hue="Churn Label",
    bins=30,
    kde=True,
    multiple="layer"
)
plt.title("Tenure vs Customer Churn")
plt.xlabel("Tenure (Months)")
plt.savefig("../outputs/eda/04_tenure_vs_churn.png",
            bbox_inches="tight")
plt.show()

# 9. MONTHLY CHARGES VS CHURN

plt.figure()
sns.boxplot(
    data=df,
    x="Churn Label",
    y="Monthly Charges"
)
plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Churn Status")
plt.ylabel("Monthly Charges")
plt.savefig("../outputs/eda/05_monthly_charges_vs_churn.png",
            bbox_inches="tight")
plt.show()

# 10. TOTAL CHARGES VS CHURN

plt.figure()
sns.boxplot(
    data=df,
    x="Churn Label",
    y="Total Charges"
)
plt.title("Total Charges vs Customer Churn")
plt.xlabel("Churn Status")
plt.ylabel("Total Charges")
plt.savefig("../outputs/eda/06_total_charges_vs_churn.png",
            bbox_inches="tight")
plt.show()

# 11. PAYMENT METHOD VS CHURN

plt.figure()
sns.countplot(
    data=df,
    x="Payment Method",
    hue="Churn Label"
)
plt.title("Payment Method vs Customer Churn")
plt.xlabel("Payment Method")
plt.ylabel("Number of Customers")
plt.xticks(rotation=25)
plt.savefig("../outputs/eda/07_payment_method_vs_churn.png",
            bbox_inches="tight")
plt.show()

# 12. INTERNET SERVICE VS CHURN

plt.figure()
sns.countplot(
    data=df,
    x="Internet Service",
    hue="Churn Label"
)
plt.title("Internet Service vs Customer Churn")
plt.xlabel("Internet Service")
plt.ylabel("Number of Customers")
plt.savefig("../outputs/eda/08_internet_service_vs_churn.png",
            bbox_inches="tight")
plt.show()

# 13. CORRELATION HEATMAP

numeric_df = df.select_dtypes(include=np.number)

# Remove identifiers and target-related/leakage columns
exclude_cols = [
    "Count", "Zip Code", "Latitude", "Longitude",
    "Churn Value", "Churn Score", "CLTV"
]

numeric_df = numeric_df.drop(
    columns=exclude_cols,
    errors="ignore"
)

plt.figure(figsize=(12, 8))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.savefig("../outputs/eda/09_correlation_heatmap.png",
            bbox_inches="tight")
plt.show()

# 14. CONTRACT-WISE CHURN RATE

contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn Label"],
    normalize="index"
) * 100

print("\n========== CONTRACT-WISE CHURN RATE ==========")
print(contract_churn.round(2))

# 15. TENURE-WISE CHURN RATE

tenure_churn = df.groupby("Churn Label")["Tenure Months"].median()

print("\n========== MEDIAN TENURE BY CHURN ==========")
print(tenure_churn)

# 16. MONTHLY CHARGES BY CHURN

monthly_charges = df.groupby("Churn Label")["Monthly Charges"].mean()

print("\n========== AVERAGE MONTHLY CHARGES ==========")
print(monthly_charges.round(2))

# 17. PAYMENT METHOD CHURN RATE

payment_churn = pd.crosstab(
    df["Payment Method"],
    df["Churn Label"],
    normalize="index"
) * 100

print("\n========== PAYMENT METHOD CHURN RATE ==========")
print(payment_churn.round(2))

# 18. FINAL EDA SUMMARY

print("\n========== EDA COMPLETED ==========")

print("Total Customers:", len(df))
print("Churned Customers:", (df["Churn Label"] == "Yes").sum())
print("Retained Customers:", (df["Churn Label"] == "No").sum())
print("Overall Churn Rate:",
      round((df["Churn Label"] == "Yes").mean() * 100, 2), "%")

print("\nAll EDA graphs saved in outputs/eda folder.")

contract_rate = pd.crosstab(
    df["Contract"],
    df["Churn Label"],
    normalize="index"
) * 100

contract_rate["Yes"].plot(
    kind="bar",
    figsize=(8, 5),
    title="Contract-wise Churn Rate (%)"
)

plt.ylabel("Churn Rate (%)")
plt.xlabel("Contract Type")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()