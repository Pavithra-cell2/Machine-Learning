import time
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from scipy.stats import randint

# Load dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Split dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Random Forest model
rf = RandomForestClassifier(random_state=42)

# REQUIREMENT 1: GridSearchCV
param_grid = {
    'n_estimators': [100, 150, 200],
    'max_depth': [None, 10, 20],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(
    rf,
    param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1
)

start = time.time()
grid_search.fit(X_train, y_train)
grid_time = time.time() - start

print("\nGRID SEARCH RESULTS")
print("Best Parameters:", grid_search.best_params_)
print("Best F1 Score:", grid_search.best_score_)
print("Time Taken:", round(grid_time, 2), "seconds")


# REQUIREMENT 2: RandomizedSearchCV
param_dist = {
    'n_estimators': randint(50, 301),
    'max_depth': [None, 10, 20, 30, 40],
    'min_samples_leaf': randint(1, 6),
    'min_samples_split': randint(2, 11),
    'max_features': ['sqrt', 'log2', None]
}

random_search = RandomizedSearchCV(
    rf,
    param_distributions=param_dist,
    n_iter=20,
    cv=5,
    scoring='f1',
    random_state=42,
    n_jobs=-1
)

start = time.time()
random_search.fit(X_train, y_train)
random_time = time.time() - start

print("\nRANDOMIZED SEARCH RESULTS")
print("Best Parameters:", random_search.best_params_)
print("Best F1 Score:", random_search.best_score_)
print("Time Taken:", round(random_time, 2), "seconds")


# REQUIREMENT 3: Cross-validation results as DataFrame
print("\nCROSS VALIDATION RESULTS")

cv_results = pd.DataFrame(grid_search.cv_results_)

print(cv_results[
    ['params', 'mean_test_score', 'std_test_score', 'rank_test_score']
].head(10).to_string(index=False))


# REQUIREMENT 4: Evaluate the best model ONCE on test set
if grid_search.best_score_ >= random_search.best_score_:
    best_model = grid_search.best_estimator_
    model_name = "Grid Search"
else:
    best_model = random_search.best_estimator_
    model_name = "Randomized Search"

y_pred = best_model.predict(X_test)

test_f1 = f1_score(y_test, y_pred)

print("\nFINAL TEST SET EVALUATION")
print("Best Model:", model_name)
print("Test F1 Score:", round(test_f1, 4))


# Compare both searches
print("\nSEARCH COMPARISON")
print("Grid Search F1:", round(grid_search.best_score_, 4))
print("Randomized Search F1:", round(random_search.best_score_, 4))
print("Grid Search Time:", round(grid_time, 2), "seconds")
print("Randomized Search Time:", round(random_time, 2), "seconds")


# REQUIREMENT 5: Why not tune on test set?
print("\nWHY WE MUST NOT TUNE ON THE TEST SET")
print("1. The test set must be kept separate for final evaluation.")
print("2. Tuning on test data can cause overfitting and data leakage.")
print("3. Cross-validation on training data provides fair model selection.")

