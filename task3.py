import pandas as pd
import numpy as np

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error

# Requirement 1: Load dataset and split 80/20
diabetes = load_diabetes()

X = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
y = diabetes.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Dataset loaded successfully")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# Requirement 2: Linear Regression
linear = LinearRegression()
linear.fit(X_train, y_train)

linear_pred = linear.predict(X_test)

print("\nTop 5 Linear Regression Coefficients:")
top5 = pd.Series(linear.coef_, index=X.columns)
print(top5.abs().sort_values(ascending=False).head(5))

# Requirement 3: Ridge and Lasso
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
ridge_pred = ridge.predict(X_test)

lasso = Lasso(alpha=0.1)
lasso.fit(X_train, y_train)
lasso_pred = lasso.predict(X_test)

# Test RMSE
linear_rmse = np.sqrt(mean_squared_error(y_test, linear_pred))
ridge_rmse = np.sqrt(mean_squared_error(y_test, ridge_pred))
lasso_rmse = np.sqrt(mean_squared_error(y_test, lasso_pred))

# Requirement 4: Count zero coefficients
linear_zero = np.sum(linear.coef_ == 0)
ridge_zero = np.sum(ridge.coef_ == 0)
lasso_zero = np.sum(lasso.coef_ == 0)

# Submission Table
results = pd.DataFrame({
    "Model": ["Linear Regression", "Ridge", "Lasso"],
    "Test RMSE": [linear_rmse, ridge_rmse, lasso_rmse],
    "Zero Coefficients": [
        linear_zero, ridge_zero, lasso_zero
    ]
})

print("\nModel Comparison Table:")
print(results.to_string(index=False))

print("\nLasso Zero Coefficients:", lasso_zero)

# Requirement 5: Interpret a coefficient
print("\nCoefficient Interpretation:")
print("1. A coefficient shows how a feature affects the target.")
print("2. A positive coefficient increases the predicted target.")
print("3. A negative coefficient decreases the predicted target.")



