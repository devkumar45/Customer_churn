
# ============================================================
# CUSTOMER CHURN PREDICTION - THRESHOLD OPTIMIZATION
# Best Model: Gradient Boosting
# ============================================================

import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# 1. PROJECT PATHS

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "cleaned_churn_data.csv"
MODEL_PATH = BASE_DIR / "models" / "gradient_boosting.pkl"
TEST_PATH = BASE_DIR / "outputs" / "modeling" / "test_data.csv"

OUTPUT_DIR = BASE_DIR / "outputs" / "threshold_optimization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. LOAD DATA

df = pd.read_csv(DATA_PATH)

y = df["Churn Label"].map({"No": 0, "Yes": 1})

drop_columns = [
    "CustomerID", "Churn Label", "Churn Value",
    "Churn Score", "Churn Reason", "CLTV",
    "Zip Code", "Lat Long", "Latitude", "Longitude"
]

X = df.drop(columns=drop_columns, errors="ignore")

# Recreate the original training split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. PREPROCESSING

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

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

# 4. CREATE GRADIENT BOOSTING PIPELINE

gb_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ))
])

# 5. 5-FOLD CROSS-VALIDATION PROBABILITIES
# Threshold selection uses training data only.

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nGenerating cross-validation probabilities...")

oof_probabilities = cross_val_predict(
    gb_pipeline,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

# 6. COMPARE THRESHOLDS

thresholds = np.arange(0.20, 0.66, 0.05)

threshold_results = []

for threshold in thresholds:

    y_pred = (oof_probabilities >= threshold).astype(int)

    threshold_results.append({
        "Threshold": round(float(threshold), 2),
        "Accuracy": accuracy_score(y_train, y_pred),
        "Precision": precision_score(
            y_train, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_train, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_train, y_pred, zero_division=0
        )
    })

threshold_df = pd.DataFrame(threshold_results)

print("\n========== VALIDATION THRESHOLD COMPARISON ==========")
print(threshold_df.round(4).to_string(index=False))

threshold_df.to_csv(
    OUTPUT_DIR / "threshold_comparison.csv",
    index=False
)

# 7. SELECT THRESHOLD WITH HIGHEST VALIDATION F1

best_index = threshold_df["F1 Score"].idxmax()
best_threshold = float(
    threshold_df.loc[best_index, "Threshold"]
)

print("\nSelected Threshold:", best_threshold)

# 8. LOAD PREVIOUSLY TRAINED GRADIENT BOOSTING MODEL

best_model = joblib.load(MODEL_PATH)

# 9. EVALUATE ON UNTOUCHED TEST DATA

test_data = pd.read_csv(TEST_PATH)

X_final_test = test_data.drop(columns=["Churn Label"])
y_final_test = test_data["Churn Label"].astype(int)

test_probabilities = best_model.predict_proba(
    X_final_test
)[:, 1]

# Default threshold
default_predictions = (
    test_probabilities >= 0.50
).astype(int)

# Optimized threshold
optimized_predictions = (
    test_probabilities >= best_threshold
).astype(int)

# 10. FUNCTION TO DISPLAY METRICS

def evaluate_model(name, y_true, predictions):

    print(f"\n========== {name} ==========")

    print("Accuracy:",
          round(accuracy_score(y_true, predictions), 4))

    print("Precision:",
          round(precision_score(
              y_true, predictions, zero_division=0
          ), 4))

    print("Recall:",
          round(recall_score(
              y_true, predictions, zero_division=0
          ), 4))

    print("F1 Score:",
          round(f1_score(
              y_true, predictions, zero_division=0
          ), 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        predictions,
        target_names=["No Churn", "Churn"],
        zero_division=0
    ))

evaluate_model(
    "DEFAULT THRESHOLD (0.50)",
    y_final_test,
    default_predictions
)

evaluate_model(
    f"OPTIMIZED THRESHOLD ({best_threshold:.2f})",
    y_final_test,
    optimized_predictions
)

# 11. SAVE THRESHOLD

threshold_info = {
    "model": "Gradient Boosting",
    "threshold": best_threshold,
    "selection_method": "5-fold cross-validation, maximum F1"
}

with open(
    OUTPUT_DIR / "best_threshold.json",
    "w"
) as file:
    json.dump(threshold_info, file, indent=4)

print("\nThreshold optimization completed!")
print("Selected Threshold:", best_threshold)
print("Results saved in:", OUTPUT_DIR)
