import time
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor
from scipy.stats import randint

# 1. Load dataset
data = fetch_california_housing()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# 2. Split dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train Random Forest model
rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

start = time.time()
rf.fit(X_train, y_train)
rf_time = time.time() - start

rf_pred = rf.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = mean_squared_error(y_test, rf_pred) ** 0.5
rf_r2 = r2_score(y_test, rf_pred)

# 4. Tune XGBoost using RandomizedSearchCV
xgb = XGBRegressor(
    objective='reg:squarederror',
    random_state=42,
    n_jobs=1
)

param_dist = {
    'n_estimators': randint(100, 301),
    'max_depth': randint(3, 10),
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.7, 0.8, 0.9, 1.0]
}

random_search = RandomizedSearchCV(
    estimator=xgb,
    param_distributions=param_dist,
    n_iter=20,
    cv=5,
    scoring='neg_mean_squared_error',
    random_state=42,
    n_jobs=-1,
    verbose=1
)

start = time.time()
random_search.fit(X_train, y_train)
xgb_time = time.time() - start

# 5. Best parameters and best score
print("\nXGBOOST RANDOMIZED SEARCH RESULTS")
print("Best Parameters:", random_search.best_params_)
print("Best CV RMSE:", round((-random_search.best_score_) ** 0.5, 4))
print("Time Taken:", round(xgb_time, 2), "seconds")

# Cross-validation results
cv_results = pd.DataFrame(random_search.cv_results_)


print("\nCROSS VALIDATION RESULTS")
print(cv_results[
    ['params', 'mean_test_score', 'rank_test_score']
].head(10).to_string(index=False))

# 6. Evaluate XGBoost on test set
best_xgb = random_search.best_estimator_
xgb_pred = best_xgb.predict(X_test)

xgb_mae = mean_absolute_error(y_test, xgb_pred)
xgb_rmse = mean_squared_error(y_test, xgb_pred) ** 0.5
xgb_r2 = r2_score(y_test, xgb_pred)

# 7. Compare Random Forest and XGBoost
print("\nMODEL COMPARISON")
results = pd.DataFrame({
    'Model': ['Random Forest', 'XGBoost'],
    'MAE': [rf_mae, xgb_mae],
    'RMSE': [rf_rmse, xgb_rmse],
    'R2': [rf_r2, xgb_r2],
    'Time (seconds)': [rf_time, xgb_time]
})

print(results.to_string(index=False))

print("\nBONUS CHALLENGE COMPLETED!")
