import pandas as pd

# Load Excel dataset
df = pd.read_excel(r"D:\churn prediction\Customer_Churn_Prediction\data\Telco_customer_churn.xlsx")

# Display first five rows
print(df.head())

# Dataset shape
print("Dataset Shape:", df.shape)

# Dataset information
print(df.info())

# Check missing values
print(df.isnull().sum())