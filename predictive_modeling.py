"""
Predictive Modeling Using Machine Learning
--------------------------------------------
Predicts customer churn using Logistic Regression, Decision Tree, and
Random Forest. Trains/tests each model and visualizes performance with
confusion matrices and ROC curves.

Author: (your name here)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)

sns.set_theme(style="whitegrid")

DATA_PATH = "data/customer_churn.csv"

# ---------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
print("Dataset shape:", df.shape)
print(df["Churn"].value_counts())

# ---------------------------------------------------------------
# 2. PREPROCESSING
# ---------------------------------------------------------------
df = df.drop(columns=["CustomerID"])

categorical_cols = ["Contract", "InternetService", "TechSupport", "PaymentMethod"]
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Scale features (helps Logistic Regression converge well)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------
# 3. TRAIN MODELS
# ---------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
}

results = {}
predictions = {}
probabilities = {}

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        probs = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

    predictions[name] = preds
    probabilities[name] = probs
    results[name] = {
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1-Score": f1_score(y_test, preds),
    }
    print(f"\n--- {name} ---")
    print(classification_report(y_test, preds, target_names=["No Churn", "Churn"]))

results_df = pd.DataFrame(results).T.round(3)
print("\n=== Model Comparison ===")
print(results_df)
results_df.to_csv("outputs/model_comparison.csv")

# ---------------------------------------------------------------
# 4. FEATURE IMPORTANCE (Random Forest)
# ---------------------------------------------------------------
rf_model = models["Random Forest"]
feature_importance = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)

# ---------------------------------------------------------------
# 5. VISUALIZATIONS / DASHBOARD
# ---------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(20, 11))
fig.suptitle("Predictive Modeling Dashboard - Customer Churn", fontsize=18, fontweight="bold")

# 5.1 Model accuracy comparison
axes[0, 0].bar(results_df.index, results_df["Accuracy"], color=["#4C72B0", "#DD8452", "#55A868"])
axes[0, 0].set_title("Model Accuracy Comparison")
axes[0, 0].set_ylim(0, 1)
axes[0, 0].tick_params(axis='x', rotation=15)

# 5.2 - 5.4 Confusion matrices for each model
for i, (name, preds) in enumerate(predictions.items()):
    cm = confusion_matrix(y_test, preds)
    ax = axes[0, 1] if i == 0 else (axes[0, 2] if i == 1 else axes[1, 0])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
    ax.set_title(f"Confusion Matrix - {name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

# 5.5 ROC curves
for name, probs in probabilities.items():
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)
    axes[1, 1].plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.2f})")
axes[1, 1].plot([0, 1], [0, 1], linestyle="--", color="gray")
axes[1, 1].set_title("ROC Curves")
axes[1, 1].set_xlabel("False Positive Rate")
axes[1, 1].set_ylabel("True Positive Rate")
axes[1, 1].legend(fontsize=8)

# 5.6 Feature importance
sns.barplot(x=feature_importance.values, y=feature_importance.index, ax=axes[1, 2], palette="crest")
axes[1, 2].set_title("Feature Importance (Random Forest)")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("outputs/dashboard.png", dpi=150)
print("\nSaved dashboard -> outputs/dashboard.png")
plt.close()

# ---------------------------------------------------------------
# 6. TEXT SUMMARY REPORT
# ---------------------------------------------------------------
best_model = results_df["Accuracy"].idxmax()
with open("outputs/summary_report.txt", "w") as f:
    f.write("PREDICTIVE MODELING - SUMMARY REPORT\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Dataset size: {df.shape[0]} customers, {df.shape[1]-1} features\n")
    f.write(f"Train/Test split: 75% / 25%\n\n")
    f.write("Model Comparison:\n")
    f.write(results_df.to_string())
    f.write(f"\n\nBest performing model: {best_model} (Accuracy: {results_df.loc[best_model, 'Accuracy']})\n")
    f.write(f"\nTop 3 important features (Random Forest):\n")
    for feat, score in feature_importance.head(3).items():
        f.write(f"  - {feat}: {score:.3f}\n")

print("Saved summary -> outputs/summary_report.txt")
