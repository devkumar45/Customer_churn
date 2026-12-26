
# ============================================================
# CUSTOMER CHURN PREDICTION - MODEL TRAINING
# File: 03_model_training.py
# ============================================================

# 1. IMPORT LIBRARIES

import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# 2. SET PROJECT PATHS

DATA_PATH = "../data/cleaned_churn_data.csv"
MODEL_DIR = "../models"
OUTPUT_DIR = "../outputs/modeling"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 3. LOAD DATASET

df = pd.read_csv(DATA_PATH)

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# 4. DEFINE TARGET VARIABLE

target = "Churn Label"

y = df[target].map({
    "No": 0,
    "Yes": 1
})

if y.isnull().any():
    raise ValueError("Unexpected values found in Churn Label!")

# 5. REMOVE ID AND LEAKAGE-PRONE COLUMNS

drop_columns = [
    "CustomerID",
    "Churn Label",
    "Churn Value",
    "Churn Score",
    "Churn Reason",
    "CLTV",
    "Zip Code",
    "Lat Long",
    "Latitude",
    "Longitude"
]

X = df.drop(columns=drop_columns, errors="ignore")

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nTarget Distribution:")
print(y.value_counts())

# 6. IDENTIFY NUMERICAL AND CATEGORICAL COLUMNS

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumerical Features:", numeric_features)
print("\nCategorical Features:", categorical_features)

# 7. DATA PREPROCESSING

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 8. TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN TEST SPLIT ==========")
print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# 9. DEFINE MACHINE LEARNING MODELS

models = {
    "Dummy Classifier": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        min_samples_split=10,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=10,
        random_state=42,
        n_jobs=-1
    )
}

# 10. TRAIN AND SAVE MODELS

trained_models = {}

print("\n========== MODEL TRAINING STARTED ==========")

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    trained_models[name] = pipeline

    # Save trained model
    filename = name.lower().replace(" ", "_") + ".pkl"

    model_path = os.path.join(MODEL_DIR, filename)

    joblib.dump(pipeline, model_path)

    print(f"{name} trained successfully!")
    print(f"Model saved at: {model_path}")

# 11. SAVE TEST DATA FOR MODEL EVALUATION

test_data = X_test.copy()
test_data[target] = y_test.values

test_data.to_csv(
    os.path.join(OUTPUT_DIR, "test_data.csv"),
    index=False
)

# 12. SAVE FEATURE INFORMATION

feature_info = {
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "input_features": X.columns.tolist(),
    "target": target
}

joblib.dump(
    feature_info,
    os.path.join(MODEL_DIR, "feature_info.pkl")
)

# 13. FINAL TRAINING SUMMARY

print("\n========== TRAINING COMPLETED ==========")

print("Total Models Trained:", len(trained_models))
print("Models Saved Successfully in:", MODEL_DIR)
print("Test Dataset Saved in:", OUTPUT_DIR)

print("\nNext Step: Run 04_model_evaluation.py")
