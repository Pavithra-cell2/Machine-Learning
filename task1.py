# Import libraries
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


# REQUIREMENT 1: Load Dataset and Print Shape and Class Balance

data = load_breast_cancer()

X = data.data
y = data.target

print("REQUIREMENT 1: DATASET INFORMATION")
print("-----------------------------------")

print("Dataset Shape:", X.shape)

unique, counts = np.unique(y, return_counts=True)

print("Class Balance:")
for class_label, count in zip(unique, counts):
    print(data.target_names[class_label], ":", count)


# REQUIREMENT 2: Split Dataset into Train, Validation and Test

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

print("\nREQUIREMENT 2: DATASET SPLITTING")
print("-----------------------------------")

print("Training Data:", X_train.shape)
print("Validation Data:", X_val.shape)
print("Testing Data:", X_test.shape)


# REQUIREMENT 3: Train Decision Tree with Different Depths

depths = [1, 3, 5, 10, None]

train_scores = []
val_scores = []

print("\nREQUIREMENT 3: MODEL ACCURACY")
print("-----------------------------------")

print("Depth | Train Accuracy | Validation Accuracy")

for depth in depths:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_prediction = model.predict(X_train)
    val_prediction = model.predict(X_val)

    train_accuracy = accuracy_score(
        y_train, train_prediction
    )

    val_accuracy = accuracy_score(
        y_val, val_prediction
    )

    train_scores.append(train_accuracy)
    val_scores.append(val_accuracy)

    print(depth, "|",
          round(train_accuracy, 4), "|",
          round(val_accuracy, 4))


# REQUIREMENT 4: Plot Depth vs Accuracy

depth_labels = ["1", "3", "5", "10", "None"]

plt.figure(figsize=(9, 5))

plt.plot(
    depth_labels,
    train_scores,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    depth_labels,
    val_scores,
    marker="s",
    label="Validation Accuracy"
)

plt.xlabel("Decision Tree Depth")
plt.ylabel("Accuracy")
plt.title("Depth vs Accuracy - Overfitting Experiment")

plt.legend()
plt.grid(True)

# Mark where overfitting starts
plt.annotate(
    "Overfitting starts around depth 5",
    xy=("5", train_scores[2]),
    xytext=("3", 0.85),
    arrowprops=dict(arrowstyle="->")
)

plt.savefig("task1_overfitting_graph.png")

plt.show()

print("\nGraph saved successfully!")


# REQUIREMENT 5: Why Separate Test Set is Needed

print("\nREQUIREMENT 5: WHY TEST SET IS NEEDED")
print("-----------------------------------")

print("1. Training data is used to teach the model.")
print("2. Validation data is used to tune the model.")
print("3. Test data checks final performance on unseen data.")

