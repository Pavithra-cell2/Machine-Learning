import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_recall_curve

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train Logistic Regression
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000, random_state=42)
)
model.fit(X_train, y_train)

# Predict probabilities
proba = model.predict_proba(X_test)[:, 1]

# Bonus Challenge Function
def best_threshold(y_true, proba, min_recall):

    precision, recall, thresholds = precision_recall_curve(
        y_true, proba
    )

    # Find thresholds satisfying minimum recall
    valid = recall[:-1] >= min_recall

    if not valid.any():
        raise ValueError("No threshold meets minimum recall")

    # Select highest precision
    valid_indices = np.where(valid)[0]
    best_idx = valid_indices[
        np.argmax(precision[:-1][valid])
    ]

    return thresholds[best_idx]

# Find best threshold
threshold = best_threshold(y_test, proba, 0.80)

# Print results
predictions = (proba >= threshold).astype(int)

from sklearn.metrics import precision_score, recall_score

print("BONUS CHALLENGE RESULTS")
print("Minimum Recall: 0.80")
print("Best Threshold:", round(threshold, 4))
print("Precision:", round(
    precision_score(y_test, predictions), 4
))
print("Recall:", round(
    recall_score(y_test, predictions), 4
))

