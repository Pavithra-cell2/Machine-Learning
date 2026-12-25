import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

print("TASK 2 - SCALING")
print("=" * 50)

# Requirement 1: StandardScaler on Age and Income

data = pd.DataFrame({
    'Age': [22, 25, 30, 35, 40, 45, 50, 55, 60, 65],
    'Income': [20000, 25000, 30000, 35000, 40000,
               45000, 50000, 55000, 60000, 65000]
})

scaler = StandardScaler()
standard_data = scaler.fit_transform(data)

print("\n1. STANDARD SCALER")
print(pd.DataFrame(standard_data, columns=['Age', 'Income']))

print("Mean:", standard_data.mean(axis=0))
print("Standard Deviation:", standard_data.std(axis=0))


# Requirement 2: MinMaxScaler

minmax = MinMaxScaler()
minmax_data = minmax.fit_transform(data)

print("\n2. MIN MAX SCALER")
print(pd.DataFrame(minmax_data, columns=['Age', 'Income']))

print("Minimum:", minmax_data.min(axis=0))
print("Maximum:", minmax_data.max(axis=0))


# Load Breast Cancer Dataset

cancer = load_breast_cancer()

X = cancer.data
y = cancer.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Requirement 3: KNN Without and With Scaling

knn_without = KNeighborsClassifier(n_neighbors=5)
knn_without.fit(X_train, y_train)

pred_without = knn_without.predict(X_test)
accuracy_without = accuracy_score(y_test, pred_without)

# Fit scaler only on training data
knn_scaler = StandardScaler()
X_train_scaled = knn_scaler.fit_transform(X_train)
X_test_scaled = knn_scaler.transform(X_test)

knn_with = KNeighborsClassifier(n_neighbors=5)
knn_with.fit(X_train_scaled, y_train)

pred_with = knn_with.predict(X_test_scaled)
accuracy_with = accuracy_score(y_test, pred_with)

print("\n3. KNN ACCURACY COMPARISON")
print("KNN without scaling:", round(accuracy_without, 4))
print("KNN with scaling:", round(accuracy_with, 4))


# Requirement 4: Decision Tree With and Without Scaling

tree_without = DecisionTreeClassifier(random_state=42)
tree_without.fit(X_train, y_train)

tree_pred_without = tree_without.predict(X_test)
tree_acc_without = accuracy_score(y_test, tree_pred_without)

tree_scaler = StandardScaler()
X_train_tree_scaled = tree_scaler.fit_transform(X_train)
X_test_tree_scaled = tree_scaler.transform(X_test)

tree_with = DecisionTreeClassifier(random_state=42)
tree_with.fit(X_train_tree_scaled, y_train)

tree_pred_with = tree_with.predict(X_test_tree_scaled)
tree_acc_with = accuracy_score(y_test, tree_pred_with)

print("\n4. DECISION TREE ACCURACY")
print("Without scaling:", round(tree_acc_without, 4))
print("With scaling:", round(tree_acc_with, 4))

print("\nExplanation:")
print("Decision Tree does not depend on feature scale.")
print("Therefore, scaling usually does not change its accuracy.")


# Requirement 5: Correct Scaling Method

print("\n5. DATA LEAKAGE PREVENTION")
print("Scaler is fitted only on training data.")
print("Test data is transformed using the same scaler.")
print("This prevents data leakage.")


# Bonus Challenge: RobustScaler

outlier_data = np.array([
    [10], [20], [30], [40], [50], [1000]
])

robust = RobustScaler()
robust_data = robust.fit_transform(outlier_data)

print("\nBONUS: ROBUST SCALER")
print("Original data:", outlier_data.flatten())
print("Robust scaled data:", robust_data.flatten())

print("\n" + "=" * 50)
print("TASK 2 COMPLETED SUCCESSFULLY!")
