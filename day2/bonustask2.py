import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

# 1. Load Breast Cancer Dataset

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# 2. Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Create XGBoost Model

model = XGBClassifier(
    eval_metric='logloss',
    random_state=42
)

# 4. Define Parameters

param_grid = {
    'max_depth': [2, 3, 4],
    'n_estimators': [100, 200, 300]
}

# 5. Apply GridSearchCV

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

# 6. Print Best Parameters

print("\n--- BEST PARAMETERS ---")

print("Best Parameters:", grid_search.best_params_)

print("Best CV Accuracy:", grid_search.best_score_)

# 7. Test Best Model

best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n--- TEST RESULTS ---")

print("Test Accuracy:", accuracy)

print("\nBONUS CHALLENGE COMPLETED SUCCESSFULLY!")


