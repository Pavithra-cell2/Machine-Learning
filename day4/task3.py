import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Requirement 1: Load dataset and split 80:20

housing = fetch_california_housing()

X = housing.data
y = housing.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print("Requirement 1: Dataset Loaded")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# Requirement 2: Train three models

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42
    ),
    "Mean Baseline": DummyRegressor(strategy="mean")
}

predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions[name] = model.predict(X_test)


# Requirement 3: Print MAE, RMSE and R2

print("\nRequirement 3: Regression Metrics")

for name, y_pred in predictions.items():

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    r2 = r2_score(y_test, y_pred)

    print("\nModel:", name)
    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 3))


# Requirement 4: Plot predicted vs actual and residuals

for name in ["Linear Regression", "Random Forest"]:

    y_pred = predictions[name]

    residuals = y_test - y_pred

    plt.figure(figsize=(12, 4))

    # Predicted vs Actual
    plt.subplot(1, 2, 1)

    plt.scatter(y_test, y_pred, alpha=0.3)

    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title(name + " - Actual vs Predicted")

    # Residual plot
    plt.subplot(1, 2, 2)

    plt.scatter(y_pred, residuals, alpha=0.3)

    plt.axhline(y=0, color="red", linestyle="--")

    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals")
    plt.title(name + " - Residual Plot")

    plt.tight_layout()
    plt.show()


# Requirement 5: Explain regression metrics

print("\nRequirement 5: Explanation")

print("1. MAE measures the average absolute prediction error.")
print("2. RMSE gives more penalty to large prediction errors.")
print("3. R2 measures how much variation is explained by the model.")
print("4. Lower MAE and RMSE are better; higher R2 is better.")

print("\nMean Baseline predicts the training target mean.")

