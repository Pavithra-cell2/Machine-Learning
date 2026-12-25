import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    recall_score,
    precision_score,
    f1_score
)

from xgboost import XGBClassifier


# Create imbalanced dataset

X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=4,
    n_redundant=2,
    n_clusters_per_class=1,
    weights=[0.95, 0.05],
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


# Requirement 1: Train three models and get probabilities

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42
    )
}

probabilities = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    probabilities[name] = model.predict_proba(X_test)[:, 1]


# Requirement 2: Plot ROC curves and print AUC

print("AUC Scores")

for name, proba in probabilities.items():
    auc = roc_auc_score(y_test, proba)
    print(name, ":", round(auc, 3))

plt.figure(figsize=(8, 6))

for name, proba in probabilities.items():
    fpr, tpr, thresholds = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)

    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Random Model")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid()
plt.show()


# Requirement 3: Find threshold with at least 80% recall

print("\nThreshold with at least 80% Recall")

for name, proba in probabilities.items():

    thresholds = np.unique(proba)
    candidates = []

    for threshold in thresholds:
        pred = (proba >= threshold).astype(int)

        recall = recall_score(
            y_test, pred, zero_division=0
        )
        precision = precision_score(
            y_test, pred, zero_division=0
        )

        if recall >= 0.80:
            candidates.append(
                (precision, threshold, recall)
            )

    if candidates:
        precision, threshold, recall = max(
            candidates, key=lambda x: x[0]
        )

        print(name)
        print("Threshold:", round(threshold, 3))
        print("Recall:", round(recall, 3))
        print("Precision:", round(precision, 3))


# Requirement 4: Explain F1 and AUC

print("\nRequirement 4: F1 vs AUC")
print("1. F1 score balances precision and recall.")
print("2. F1 is useful when false positives and false negatives matter.")
print("3. AUC measures how well a model separates two classes.")
print("4. AUC is useful for comparing models across thresholds.")


# Requirement 5: Plot Precision-Recall curve

plt.figure(figsize=(8, 6))

for name, proba in probabilities.items():

    precision, recall, thresholds = precision_recall_curve(
        y_test, proba
    )

    plt.plot(recall, precision, label=name)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.grid()
plt.show()

print("\nPrecision-Recall curve is better for imbalanced data.")

