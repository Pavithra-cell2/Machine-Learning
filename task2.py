# Import libraries
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


# Load Dataset
data = load_breast_cancer()

X = data.data
y = data.target


# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# REQUIREMENT 1: Cross Validation

print("REQUIREMENT 1: CROSS VALIDATION")
print("--------------------------------")

# Pipeline prevents data leakage during cross-validation
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=5000))
])

scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=5
)

print("Cross Validation Scores:", np.round(scores, 4))
print("Mean Accuracy:", round(scores.mean(), 4))
print("Standard Deviation:", round(scores.std(), 4))


# REQUIREMENT 2: Demonstrate Data Leakage

print("\nREQUIREMENT 2: DATA LEAKAGE")
print("--------------------------------")

# Incorrect method: Scale the whole dataset before splitting

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_train_leak, X_test_leak, y_train_leak, y_test_leak = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

leak_model = LogisticRegression(max_iter=5000)

leak_model.fit(X_train_leak, y_train_leak)

leak_prediction = leak_model.predict(X_test_leak)

leak_accuracy = accuracy_score(
    y_test_leak,
    leak_prediction
)

print("Accuracy with Data Leakage:", round(leak_accuracy, 4))


# Correct method: Split first, then scale training data only

X_train_correct, X_test_correct, y_train_correct, y_test_correct = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

correct_scaler = StandardScaler()

X_train_scaled = correct_scaler.fit_transform(X_train_correct)

X_test_scaled = correct_scaler.transform(X_test_correct)

correct_model = LogisticRegression(max_iter=5000)

correct_model.fit(X_train_scaled, y_train_correct)

correct_prediction = correct_model.predict(X_test_scaled)

correct_accuracy = accuracy_score(
    y_test_correct,
    correct_prediction
)

print("Accuracy with Correct Scaling:", round(correct_accuracy, 4))


# REQUIREMENT 3: Supervised vs Unsupervised Learning

print("\nREQUIREMENT 3: CLASSIFICATION")
print("--------------------------------")

tasks = {
    "Spam Detection": "Supervised Learning",
    "Customer Segmentation": "Unsupervised Learning",
    "House Price Prediction": "Supervised Learning",
    "Anomaly Detection": "Unsupervised Learning"
}

for task, learning_type in tasks.items():
    print(task, ":", learning_type)


# REQUIREMENT 4: Machine Learning Workflow

print("\nREQUIREMENT 4: ML WORKFLOW")
print("--------------------------------")

print("1. Collect - Gather the required data.")
print("2. Clean - Remove errors and missing values.")
print("3. Split - Divide data into training and testing sets.")
print("4. Train - Train the machine learning model.")
print("5. Evaluate - Check the model performance.")
print("6. Improve - Tune the model to get better results.")
print("7. Deploy - Make the model available for real use.")

