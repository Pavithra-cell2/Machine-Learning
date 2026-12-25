import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# LOAD WINE DATASET

wine = load_wine()

X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target

# SPLIT DATASET

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# REQUIREMENT 1: TRAIN RANDOM FOREST WITH 200 TREES

rf_model = RandomForestClassifier(
    n_estimators=200,
    oob_score=True,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_accuracy = rf_model.score(X_test, y_test)

print("\n--- RANDOM FOREST RESULTS ---")
print("Random Forest Test Accuracy:", rf_accuracy)
print("OOB Score:", rf_model.oob_score_)

# REQUIREMENT 2: COMPARE WITH SINGLE DECISION TREE

tree_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    min_samples_leaf=2,
    random_state=42
)

tree_model.fit(X_train, y_train)

tree_accuracy = tree_model.score(X_test, y_test)

print("\n--- SINGLE TREE VS RANDOM FOREST ---")
print("Single Tree Test Accuracy:", tree_accuracy)
print("Random Forest Test Accuracy:", rf_accuracy)
print("Random Forest OOB Score:", rf_model.oob_score_)

# REQUIREMENT 3: TEST DIFFERENT NUMBER OF TREES

estimators = [10, 50, 100, 300]
accuracies = []

print("\n--- ACCURACY FOR DIFFERENT TREES ---")

for n in estimators:

    model = RandomForestClassifier(
        n_estimators=n,
        random_state=42
    )

    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    accuracies.append(accuracy)

    print("Trees:", n, "| Accuracy:", accuracy)

# PLOT ACCURACY GRAPH

plt.figure(figsize=(8, 5))

plt.plot(
    estimators,
    accuracies,
    marker="o"
)

plt.title("Random Forest Accuracy vs Number of Trees")
plt.xlabel("Number of Trees")
plt.ylabel("Test Accuracy")
plt.grid(True)

plt.savefig("random_forest_accuracy.png")
 
# REQUIREMENT 4: FEATURE IMPORTANCE BAR CHART

importance = pd.DataFrame({
    "Feature": wine.feature_names,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n--- FEATURE IMPORTANCE ---")
print(importance.to_string(index=False))

plt.figure(figsize=(10, 6))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig("random_forest_feature_importance.png")

# REQUIREMENT 5: EXPLAIN BAGGING

print("\n--- BAGGING EXPLANATION ---")

print("1. Bagging means Bootstrap Aggregation.")
print("2. It trains multiple decision trees using different random samples.")
print("3. Random Forest combines their predictions to improve stability.")

print("\n--- WHY RANDOM FOREST OVERFITS LESS ---")

print("1. A single tree can learn noise from training data.")
print("2. Random Forest uses multiple trees and random features.")
print("3. Combining trees reduces variance and helps prevent overfitting.")

print("\nTASK 2 COMPLETED SUCCESSFULLY!")

# DISPLAY BOTH GRAPHS
plt.show()

