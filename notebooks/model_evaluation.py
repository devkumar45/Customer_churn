
# ============================================================
# CUSTOMER CHURN PREDICTION - MODEL EVALUATION
# Total Models: 7
# ============================================================

# 1. IMPORT LIBRARIES

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

sns.set_style("whitegrid")


# 2. PROJECT PATHS

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
TEST_PATH = BASE_DIR / "outputs" / "modeling" / "test_data.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 3. LOAD TEST DATA

test_data = pd.read_csv(TEST_PATH)

target = "Churn Label"

X_test = test_data.drop(columns=[target])
y_test = test_data[target].astype(int)

print("\n========== TEST DATA LOADED ==========")
print("Testing Records:", len(X_test))


# 4. LOAD ALL SEVEN MODELS

model_files = {
    "Dummy Classifier": "dummy_classifier.pkl",
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
    "Gradient Boosting": "gradient_boosting.pkl",
    "Extra Trees": "extra_trees.pkl",
    "XGBoost": "xgboost.pkl"
}


# 5. EVALUATE MODELS

results = []
loaded_models = {}

print("\n========== MODEL EVALUATION STARTED ==========")

for model_name, filename in model_files.items():

    print(f"\nEvaluating {model_name}...")

    model_path = MODEL_DIR / filename

    model = joblib.load(model_path)

    loaded_models[model_name] = model

    # Predictions
    y_pred = model.predict(X_test)

    # Churn probability
    y_prob = model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, y_prob)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    })

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    # Classification Report
    print("\nClassification Report:")

    print(classification_report(
        y_test,
        y_pred,
        target_names=["No Churn", "Churn"],
        zero_division=0
    ))

    # 6. INDIVIDUAL CONFUSION MATRIX

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"]
    )

    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    safe_name = model_name.lower().replace(" ", "_")

    plt.savefig(
        OUTPUT_DIR / f"{safe_name}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# 7. CREATE COMPARISON DATAFRAME

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n========== ALL MODELS COMPARISON ==========")

print(results_df.round(4).to_string(index=False))


# 8. SAVE COMPARISON CSV

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)


# 9. COMPARISON GRAPH - ALL SEVEN MODELS

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

comparison_df = results_df.set_index("Model")[metrics]

ax = comparison_df.plot(
    kind="bar",
    figsize=(15, 7),
    width=0.8
)

plt.title(
    "Performance Comparison of Seven Machine Learning Models",
    fontsize=15
)

plt.xlabel("Machine Learning Models")
plt.ylabel("Performance Score")

plt.ylim(0, 1.05)

plt.xticks(rotation=20, ha="right")

plt.legend(
    title="Evaluation Metrics",
    loc="lower right"
)

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "all_models_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# 10. F1 SCORE COMPARISON GRAPH

plt.figure(figsize=(12, 6))

sns.barplot(
    data=results_df,
    x="Model",
    y="F1 Score"
)

plt.title("F1 Score Comparison - Seven Models")
plt.xlabel("Machine Learning Models")
plt.ylabel("F1 Score")

plt.xticks(rotation=20, ha="right")
plt.ylim(0, 1)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "f1_score_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# 11. ROC CURVE COMPARISON

plt.figure(figsize=(10, 7))

for model_name, model in loaded_models.items():

    y_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_prob
    )

    auc_score = roc_auc_score(
        y_test,
        y_prob
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC={auc_score:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("ROC Curve Comparison - Seven Models")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "all_models_roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# 12. BEST MODEL BASED ON F1 SCORE

best_model = results_df.iloc[0]

print("\n========== BEST MODEL ==========")

print("Best Model:", best_model["Model"])

print("Accuracy:", round(best_model["Accuracy"], 4))
print("Precision:", round(best_model["Precision"], 4))
print("Recall:", round(best_model["Recall"], 4))
print("F1 Score:", round(best_model["F1 Score"], 4))
print("ROC-AUC:", round(best_model["ROC-AUC"], 4))


# 13. FINAL SUMMARY

print("\n========== EVALUATION COMPLETED ==========")

print("Total Models Evaluated:", len(results_df))

print("\nAll comparison files saved in:")
print(OUTPUT_DIR)
