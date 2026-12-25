import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# REQUIREMENT 1:
# Binary Logistic Regression on Breast Cancer Dataset

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = LogisticRegression(max_iter=5000)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("REQUIREMENT 1: BINARY LOGISTIC REGRESSION")
print("------------------------------------------")

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)
print("Accuracy:", round(accuracy, 4))


# REQUIREMENT 2:
# Predict Probability for First 5 Test Rows

print("\nREQUIREMENT 2: PREDICT PROBABILITIES")
print("------------------------------------------")

probabilities = model.predict_proba(X_test)

first_five = pd.DataFrame({
    "Actual": y_test[:5],
    "Predicted": predictions[:5],
    "Malignant Probability": probabilities[:5, 0],
    "Benign Probability": probabilities[:5, 1]
})

print(first_five.round(4).to_string(index=False))


# REQUIREMENT 3:
# Change Decision Threshold from 0.5 to 0.3

print("\nREQUIREMENT 3: DECISION THRESHOLD")
print("------------------------------------------")

threshold = 0.3

custom_predictions = (
    probabilities[:, 1] >= threshold
).astype(int)

print("Default Threshold: 0.5")
print("Default Predictions:", predictions[:10])

print("\nNew Threshold:", threshold)
print("New Predictions:", custom_predictions[:10])

print(
    "Changed Predictions:",
    np.sum(predictions != custom_predictions)
)


# REQUIREMENT 4:
# Multi-class Logistic Regression using Iris Dataset

print("\nREQUIREMENT 4: MULTI-CLASS LOGISTIC REGRESSION")
print("------------------------------------------")

iris = load_iris()

X_iris = iris.data
y_iris = iris.target

X_train_iris, X_test_iris, y_train_iris, y_test_iris = train_test_split(
    X_iris,
    y_iris,
    test_size=0.2,
    random_state=42,
    stratify=y_iris
)

multi_model = LogisticRegression(max_iter=5000)

multi_model.fit(X_train_iris, y_train_iris)

iris_probabilities = multi_model.predict_proba(
    X_test_iris[:3]
)

iris_predictions = multi_model.predict(
    X_test_iris[:3]
)

probability_table = pd.DataFrame(
    iris_probabilities,
    columns=iris.target_names
)

probability_table.insert(
    0, "Predicted Flower",
    iris.target_names[iris_predictions]
)

print("Probability Table for 3 Flowers:")
print(probability_table.round(4).to_string(index=False))


# REQUIREMENT 5:
# Why Probabilities are More Useful than Class Labels

print("\nREQUIREMENT 5: IMPORTANCE OF PROBABILITIES")
print("------------------------------------------")

print("1. Probabilities show how confident the model is.")
print("2. They help compare the chances of different classes.")
print("3. We can change the decision threshold based on the problem.")


# BONUS CHALLENGE:
# Plot Positive Predictions for Thresholds 0.1 to 0.9

print("\nBONUS CHALLENGE: THRESHOLD COMPARISON")
print("------------------------------------------")

thresholds = np.arange(0.1, 1.0, 0.1)

positive_counts = []

for t in thresholds:

    threshold_predictions = (
        probabilities[:, 1] >= t
    ).astype(int)

    count = np.sum(threshold_predictions == 1)

    positive_counts.append(count)

    print(
        "Threshold:", round(t, 1),
        "| Positive Predictions:", count
    )

plt.figure(figsize=(8, 5))

plt.plot(
    thresholds,
    positive_counts,
    marker="o"
)

plt.xlabel("Decision Threshold")
plt.ylabel("Number of Positive Predictions")

plt.title("Threshold vs Positive Predictions")

plt.xticks(thresholds)
plt.grid(True)

plt.savefig("task2_threshold_graph.png")

plt.show()

print("\nGraph saved successfully!")

