"""
Student Performance Prediction — training pipeline
Implements Sections 4-7 of the project documentation:
  - Load OULAD tables
  - Aggregate VLE + assessment data
  - Merge into a per-student feature table
  - Simplify target to binary Pass/Fail
  - Encode + scale features
  - Train/test split (stratified)
  - Train Random Forest (primary) + Logistic Regression (baseline)
  - Evaluate with accuracy, precision/recall/F1, confusion matrix, feature importance
  - Save the trained Random Forest model with pickle
"""

import pickle
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA_DIR = "data"
MODEL_DIR = "model"

# ---------------------------------------------------------------------------
# Step 1 — Load
# ---------------------------------------------------------------------------
print("Step 1: Loading raw CSVs...")
student_info = pd.read_csv(f"{DATA_DIR}/studentInfo.csv")
student_assessment = pd.read_csv(f"{DATA_DIR}/studentAssessment.csv")
assessments = pd.read_csv(f"{DATA_DIR}/assessments.csv")
student_vle = pd.read_csv(f"{DATA_DIR}/studentVle.csv")

print(f"  studentInfo:       {student_info.shape}")
print(f"  studentAssessment: {student_assessment.shape}")
print(f"  assessments:       {assessments.shape}")
print(f"  studentVle:        {student_vle.shape}  <-- raw row-count driver (10M+)")

# ---------------------------------------------------------------------------
# Step 2 — Aggregate VLE data (per student, across all modules/presentations)
# ---------------------------------------------------------------------------
print("\nStep 2: Aggregating studentVle.csv by student...")
vle_agg = (
    student_vle.groupby("id_student")
    .agg(
        total_clicks=("sum_click", "sum"),
        active_days=("date", "nunique"),
    )
    .reset_index()
)
vle_agg["avg_clicks_per_active_day"] = (
    vle_agg["total_clicks"] / vle_agg["active_days"].replace(0, np.nan)
)
print(f"  vle_agg: {vle_agg.shape}")

# ---------------------------------------------------------------------------
# Step 3 — Aggregate assessment data
# ---------------------------------------------------------------------------
print("\nStep 3: Aggregating studentAssessment.csv (merged with assessments.csv)...")
sa = student_assessment.merge(assessments, on="id_assessment", how="left")
sa["score"] = pd.to_numeric(sa["score"], errors="coerce")
sa["weight"] = pd.to_numeric(sa["weight"], errors="coerce")
sa["weighted_score"] = sa["score"] * sa["weight"] / 100.0

assess_agg = (
    sa.groupby("id_student")
    .agg(
        avg_assessment_score=("score", "mean"),
        num_assessments_submitted=("id_assessment", "count"),
        weight_sum=("weight", "sum"),
        weighted_score_sum=("weighted_score", "sum"),
    )
    .reset_index()
)
assess_agg["weighted_avg_score"] = (
    assess_agg["weighted_score_sum"] / assess_agg["weight_sum"].replace(0, np.nan) * 100
)
assess_agg = assess_agg.drop(columns=["weight_sum", "weighted_score_sum"])
print(f"  assess_agg: {assess_agg.shape}")

# ---------------------------------------------------------------------------
# Step 4 — Merge onto studentInfo using id_student as key
# ---------------------------------------------------------------------------
print("\nStep 4: Merging aggregated tables onto studentInfo...")
df = student_info.merge(vle_agg, on="id_student", how="left")
df = df.merge(assess_agg, on="id_student", how="left")
print(f"  merged: {df.shape}")

# ---------------------------------------------------------------------------
# Step 5 — Target simplification: 4-class -> binary Pass/Fail
# ---------------------------------------------------------------------------
print("\nStep 5: Simplifying final_result to binary Pass/Fail...")
print("  Value counts before:\n", df["final_result"].value_counts())
# Per documentation: Pass = Pass + Distinction, Fail = Fail + Withdrawn
df["target"] = df["final_result"].map(
    {"Pass": 1, "Distinction": 1, "Fail": 0, "Withdrawn": 0}
)
print("  Binary target counts:\n", df["target"].value_counts())

# ---------------------------------------------------------------------------
# Step 6 — Handle missing values
# ---------------------------------------------------------------------------
print("\nStep 6: Handling missing values...")
numeric_fill_cols = [
    "total_clicks",
    "active_days",
    "avg_clicks_per_active_day",
    "avg_assessment_score",
    "num_assessments_submitted",
    "weighted_avg_score",
]
for col in numeric_fill_cols:
    df[col] = df[col].fillna(0)

# imd_band has some missing/"?" values -> treat as its own category
df["imd_band"] = df["imd_band"].fillna("Unknown").replace("?", "Unknown")

print(f"  Remaining nulls:\n{df[numeric_fill_cols + ['imd_band']].isna().sum()}")

# ---------------------------------------------------------------------------
# Step 7 — Encode categorical features
# ---------------------------------------------------------------------------
print("\nStep 7: One-hot encoding categorical features...")
categorical_cols = ["gender", "region", "highest_education", "age_band", "disability", "imd_band"]
numeric_cols = [
    "num_of_prev_attempts",
    "studied_credits",
    "total_clicks",
    "active_days",
    "avg_clicks_per_active_day",
    "avg_assessment_score",
    "num_assessments_submitted",
    "weighted_avg_score",
]

df_model = df[categorical_cols + numeric_cols + ["target"]].copy()
df_model = pd.get_dummies(df_model, columns=categorical_cols, drop_first=False)

feature_cols = [c for c in df_model.columns if c != "target"]
X = df_model[feature_cols]
y = df_model["target"]

print(f"  Final feature table: {X.shape}")

# ---------------------------------------------------------------------------
# Step 8 — Scale numeric features
# ---------------------------------------------------------------------------
print("\nStep 8: Scaling numeric features (for Logistic Regression comparison)...")
scaler = StandardScaler()
X_scaled = X.copy()
X_scaled[numeric_cols] = scaler.fit_transform(X[numeric_cols])

# ---------------------------------------------------------------------------
# Step 9 — Train/test split (stratified, 80/20)
# ---------------------------------------------------------------------------
print("\nStep 9: Splitting train/test (80/20, stratified)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

# ---------------------------------------------------------------------------
# Step 10 — Train models (Section 6)
# ---------------------------------------------------------------------------
print("\nTraining Random Forest (primary model)...")
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
rf.fit(X_train, y_train)

print("Training Logistic Regression (baseline model)...")
lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
lr.fit(X_train_s, y_train_s)

# ---------------------------------------------------------------------------
# Step 11 — Evaluate (Section 7)
# ---------------------------------------------------------------------------
def evaluate(name, model, X_te, y_te):
    preds = model.predict(X_te)
    acc = accuracy_score(y_te, preds)
    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_te, preds, target_names=["Fail", "Pass"]))
    cm = confusion_matrix(y_te, preds)
    print("Confusion Matrix:\n", cm)
    return acc, cm, preds


rf_acc, rf_cm, rf_preds = evaluate("Random Forest", rf, X_test, y_test)
lr_acc, lr_cm, lr_preds = evaluate("Logistic Regression (baseline)", lr, X_test_s, y_test_s)

# Confusion matrix plot for the primary model
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(confusion_matrix=rf_cm, display_labels=["Fail", "Pass"]).plot(
    ax=ax, cmap="Blues", colorbar=False
)
ax.set_title("Random Forest — Confusion Matrix")
plt.tight_layout()
plt.savefig(f"{MODEL_DIR}/confusion_matrix.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# Step 12 — Feature importance (Random Forest)
# ---------------------------------------------------------------------------
print("\nExtracting feature importances from Random Forest...")
importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(
    ascending=False
)
print(importances.head(15))

fig, ax = plt.subplots(figsize=(7, 6))
importances.head(15)[::-1].plot(kind="barh", ax=ax, color="#4C72B0")
ax.set_title("Top 15 Feature Importances (Random Forest)")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{MODEL_DIR}/feature_importance.png", dpi=150)
plt.close()

importances.to_csv(f"{MODEL_DIR}/feature_importance.csv", header=["importance"])

# ---------------------------------------------------------------------------
# Step 13 — Persist model + metadata (Section 9/10)
# ---------------------------------------------------------------------------
print("\nSaving trained Random Forest model with pickle...")
with open(f"{MODEL_DIR}/random_forest_model.pkl", "wb") as f:
    pickle.dump(rf, f)

# Save the exact feature column order + scaler + numeric/categorical metadata,
# needed by the Streamlit app to build a matching feature vector at inference time.
metadata = {
    "feature_cols": feature_cols,
    "numeric_cols": numeric_cols,
    "categorical_cols": categorical_cols,
    "categorical_values": {
        col: sorted(df[col].dropna().unique().tolist()) for col in categorical_cols
    },
    "scaler": scaler,
    "rf_test_accuracy": rf_acc,
    "lr_test_accuracy": lr_acc,
}
with open(f"{MODEL_DIR}/model_metadata.pkl", "wb") as f:
    pickle.dump(metadata, f)

# Save the merged per-student table too (Section 3 folder structure)
df.to_csv(f"{DATA_DIR}/student_merged.csv", index=False)

print("\nDone. Model, metadata, plots, and merged dataset saved to model/ and data/.")
print(f"Random Forest test accuracy: {rf_acc:.4f}")
print(f"Logistic Regression test accuracy: {lr_acc:.4f}")
