import pandas as pd

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import accuracy_score

# 1. LOAD WINE DATASET

wine = load_wine()

X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target

# 2. SPLIT DATASET

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. RANDOM FOREST MODEL

rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    oob_score=True
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

rf_oob = rf_model.oob_score_

# 4. EXTRA TREES MODEL

et_model = ExtraTreesClassifier(
    n_estimators=200,
    random_state=42,
    bootstrap=True,
    oob_score=True
)

et_model.fit(X_train, y_train)

et_pred = et_model.predict(X_test)

et_accuracy = accuracy_score(y_test, et_pred)

et_oob = et_model.oob_score_

# 5. PRINT RESULTS

print("\n--- RANDOM FOREST VS EXTRA TREES ---")

print("\nRandom Forest Results")
print("Test Accuracy:", round(rf_accuracy, 4))
print("OOB Score:", round(rf_oob, 4))

print("\nExtra Trees Results")
print("Test Accuracy:", round(et_accuracy, 4))
print("OOB Score:", round(et_oob, 4))

# 6. COMPARE BOTH MODELS

print("\n--- MODEL COMPARISON ---")

if rf_accuracy > et_accuracy:
    print("Random Forest performs better.")
elif et_accuracy > rf_accuracy:
    print("Extra Trees performs better.")
else:
    print("Both models have equal accuracy.")

# 7. FEATURE IMPORTANCE COMPARISON

importance = pd.DataFrame({
    'Feature': wine.feature_names,
    'Random Forest': rf_model.feature_importances_,
    'Extra Trees': et_model.feature_importances_
})

print("\n--- TOP 5 IMPORTANT FEATURES ---")

print(
    importance.sort_values(
        by='Random Forest',
        ascending=False
    ).head(5).to_string(index=False)
)

print("\nBONUS CHALLENGE COMPLETED SUCCESSFULLY!")
