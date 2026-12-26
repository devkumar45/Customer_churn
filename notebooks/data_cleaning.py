
import pandas as pd
import numpy as np
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Step 1: Load original dataset
df = pd.read_excel(
    BASE_DIR / "data" / "Telco_customer_churn.xlsx"
)

print("Original Shape:", df.shape)
print(df.head(5))

# Step 2: Convert Total Charges into numeric
df["Total Charges"] = pd.to_numeric(
    df["Total Charges"].astype(str).str.strip(),
    errors="coerce"
)

# Step 3: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 4: Check duplicates
print("\nDuplicate Rows:", df.duplicated().sum())

print(
    "Duplicate Customer IDs:",
    df["CustomerID"].duplicated().sum()
)

# Step 5: Verify target
print("\nChurn Verification:")
print(pd.crosstab(
    df["Churn Label"],
    df["Churn Value"]
))

# Step 6: Remove constant columns
constant_cols = [
    col for col in df.columns
    if df[col].nunique(dropna=False) == 1
]

print("\nRemoving Constant Columns:", constant_cols)

df.drop(columns=constant_cols, inplace=True)

# Step 7: Final validation
print("\nFinal Dataset Shape:", df.shape)

print("\nFinal Missing Values:")
print(df.isnull().sum())

# Step 8: Save cleaned dataset
output_path = BASE_DIR / "data" / "cleaned_churn_data.csv"

df.to_csv(output_path, index=False)

print("\nCleaned dataset saved successfully!")
print("Saved at:", output_path)
