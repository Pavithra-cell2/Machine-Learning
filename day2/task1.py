

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

# Load Wine dataset
wine = load_wine()
X = wine.data
y = wine.target

feature_names = wine.feature_names

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train Decision Tree using Gini
gini_model = DecisionTreeClassifier(
    criterion='gini', random_state=42
)
gini_model.fit(X_train, y_train)

gini_pred = gini_model.predict(X_test)
gini_accuracy = accuracy_score(y_test, gini_pred)

# Train Decision Tree using Entropy
entropy_model = DecisionTreeClassifier(
    criterion='entropy', random_state=42
)
entropy_model.fit(X_train, y_train)

entropy_pred = entropy_model.predict(X_test)
entropy_accuracy = accuracy_score(y_test, entropy_pred)

print("Requirement 1: Accuracy Comparison")
print("Gini Accuracy:", round(gini_accuracy, 4))
print("Entropy Accuracy:", round(entropy_accuracy, 4))


# Requirement 2: Tune max_depth and min_samples_leaf

param_grid = {
    'max_depth': [2, 3, 4, 5, 6, None],
    'min_samples_leaf': [1, 2, 3, 4, 5]
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(criterion='gini', random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy'
)

grid_search.fit(X_train, y_train)

print("\nRequirement 2: Best Parameters")
print("Best Combination:", grid_search.best_params_)
print("Best Cross Validation Accuracy:",
      round(grid_search.best_score_, 4))

best_model = grid_search.best_estimator_

print("Best Model Test Accuracy:",
      round(best_model.score(X_test, y_test), 4))


# Requirement 3: Plot Decision Tree (max_depth=3)

plt.figure(figsize=(18, 10))

plot_tree(
    best_model,
    feature_names=feature_names,
    class_names=wine.target_names,
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=8
)

plt.title("Decision Tree Visualization (Max Depth = 3)")
plt.savefig("decision_tree.png", dpi=300, bbox_inches='tight')
plt.show()

# Print first two split conditions
tree = best_model.tree_

print("\nRequirement 3: First Two Splits")

for node in range(min(3, tree.node_count)):
    if tree.feature[node] != -2:
        feature = feature_names[tree.feature[node]]
        threshold = tree.threshold[node]

        print(f"Node {node}: {feature} <= {threshold:.2f}")


# Requirement 4: Top 5 Important Features

importance = best_model.feature_importances_

feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance
})

feature_importance = feature_importance.sort_values(
    by='Importance', ascending=False
)

print("\nRequirement 4: Top 5 Important Features")
print(feature_importance.head(5).to_string(index=False))

# Plot top 5 feature importances
top5 = feature_importance.head(5)

plt.figure(figsize=(9, 5))

plt.barh(top5['Feature'], top5['Importance'])
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Top 5 Important Features")
plt.gca().invert_yaxis()

plt.savefig("feature_importance.png", dpi=300, bbox_inches='tight')
plt.show()


# Requirement 5: Explain Gini Impurity

print("\nRequirement 5: Gini Impurity Explanation")

print("1. Gini impurity measures how mixed the classes are in a node.")
print("2. A lower Gini value means the node is more pure.")
print("3. Decision Tree selects splits that reduce Gini impurity.")

