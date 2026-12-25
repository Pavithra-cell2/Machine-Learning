import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Requirement 1: Create an imbalanced dataset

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
    X, y, test_size=0.30,
    random_state=42, stratify=y
)

print("Requirement 1: Imbalanced Dataset")
print("Class distribution:", np.bincount(y))


# Requirement 2: Majority class model

majority_model = DummyClassifier(strategy="most_frequent")
majority_model.fit(X_train, y_train)

y_pred = majority_model.predict(X_test)

print("\nRequirement 2: Majority Class Model")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))


# Requirement 3: Logistic Regression

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred_lr = model.predict(X_test)

print("\nRequirement 3: Logistic Regression")
print(classification_report(y_test, y_pred_lr, zero_division=0))

cm = confusion_matrix(y_test, y_pred_lr)
print("Confusion Matrix:")
print(cm)


# Requirement 4: Explain TP, FP, FN, TN using fraud example

tn, fp, fn, tp = cm.ravel()

print("\nRequirement 4: Confusion Matrix Explanation")
print("TP (True Positive):", tp, "- Correctly detected fraud")
print("FP (False Positive):", fp, "- Normal transaction predicted as fraud")
print("FN (False Negative):", fn, "- Fraud predicted as normal")
print("TN (True Negative):", tn, "- Correctly detected normal transaction")


# Requirement 5: Class weight balanced

balanced_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)

balanced_model.fit(X_train, y_train)

y_pred_balanced = balanced_model.predict(X_test)

print("\nRequirement 5: Class Weight Balanced")
print("Accuracy:", accuracy_score(y_test, y_pred_balanced))
print("Precision:", precision_score(y_test, y_pred_balanced, zero_division=0))
print("Recall:", recall_score(y_test, y_pred_balanced, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred_balanced, zero_division=0))

