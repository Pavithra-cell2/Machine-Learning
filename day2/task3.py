import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

# REQUIREMENT 1: LOAD BREAST CANCER DATASET

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Split into training, validation and testing data

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full,
    test_size=0.20, random_state=42, stratify=y_train_full
)

print("\n--- BREAST CANCER DATASET ---")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

# REQUIREMENT 2 AND 3:
# COMPARE DIFFERENT LEARNING RATES WITH EARLY STOPPING

learning_rates = [0.3, 0.1, 0.03]

results = []
models = {}

for rate in learning_rates:

    model = XGBClassifier(
        n_estimators=1000,
        learning_rate=rate,
        max_depth=3,
        eval_metric="logloss",
        early_stopping_rounds=20,
        random_state=42
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    predictions = model.predict(X_test)

    test_accuracy = accuracy_score(y_test, predictions)

    best_iteration = model.best_iteration + 1

    results.append({
        "learning_rate": rate,
        "best_iteration": best_iteration,
        "test_accuracy": test_accuracy
    })

    models[rate] = model

    print("\nLearning Rate:", rate)
    print("Best Iteration:", best_iteration)
    print("Test Accuracy:", test_accuracy)

# DISPLAY COMPARISON TABLE

results_df = pd.DataFrame(results)

print("\n--- LEARNING RATE COMPARISON ---")
print(results_df.to_string(index=False))

results_df.to_csv("xgboost_comparison.csv", index=False)

# SELECT MODEL USING VALIDATION PERFORMANCE

best_rate = max(
    learning_rates,
    key=lambda r: models[r].best_score
)

best_model = models[best_rate]

print("\nBest Learning Rate:", best_rate)

# REQUIREMENT 4: FEATURE IMPORTANCE

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance", ascending=False
)

print("\n--- TOP 10 FEATURE IMPORTANCE ---")
print(importance.head(10).to_string(index=False))

importance.to_csv("xgboost_feature_importance.csv", index=False)

# PLOT FEATURE IMPORTANCE

plt.figure(figsize=(10, 6))

top_features = importance.head(15).sort_values(
    by="Importance"
)

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("XGBoost Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig("xgboost_feature_importance.png", dpi=300)

# REQUIREMENT 5: GRADIENT BOOSTING VS RANDOM FOREST

print("\n--- GRADIENT BOOSTING VS RANDOM FOREST ---")

print("1. Gradient Boosting builds trees sequentially.")
print("2. Each new tree tries to correct previous errors.")
print("3. Random Forest builds multiple trees independently.")
print("4. Random Forest combines predictions using voting.")

print("\nTASK 1 XGBOOST COMPLETED SUCCESSFULLY!")

# DISPLAY GRAPH
plt.show()
