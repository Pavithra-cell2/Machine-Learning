
import os
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "customer_churn_model.joblib"
)

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
threshold = bundle["threshold"]
feature_columns = bundle["feature_columns"]

def create_features(data):

    data = data.copy()

    if "customerID" in data.columns:
        data = data.drop(columns=["customerID"])

    if "Churn" in data.columns:
        data = data.drop(columns=["Churn"])

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    )

    data["tenure_group"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["New", "Medium", "Long", "Very Long"]
    )

    data["spend_per_month"] = (
        data["TotalCharges"] /
        data["tenure"].replace(0, np.nan)
    )

    data["spend_per_month"] = (
        data["spend_per_month"].fillna(
            data["MonthlyCharges"]
        )
    )

    service_columns = [
        "PhoneService", "InternetService",
        "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies"
    ]

    available = [
        c for c in service_columns if c in data.columns
    ]

    service_data = pd.DataFrame(index=data.index)

    for col in available:
        if col == "InternetService":
            service_data[col] = (
                data[col].notna() & (data[col] != "No")
            ).astype(int)
        else:
            service_data[col] = (
                data[col] == "Yes"
            ).astype(int)

    data["total_services"] = service_data.sum(axis=1)

    data["has_internet"] = (
        data["InternetService"] != "No"
    ).map({True: "Yes", False: "No"})

    data["contract_month_to_month"] = (
        data["Contract"] == "Month-to-month"
    ).map({True: "Yes", False: "No"})

    return data

input_file = os.path.join(
    os.path.dirname(__file__),
    "new_customers.csv"
)

if not os.path.exists(input_file):
    raise FileNotFoundError(
        "Please place new_customers.csv in the day5 folder."
    )

new_data = pd.read_csv(input_file)

customer_ids = (
    new_data["customerID"].copy()
    if "customerID" in new_data.columns
    else pd.Series(
        range(1, len(new_data) + 1),
        name="customerID"
    )
)

X_new = create_features(new_data)

X_new = X_new.reindex(
    columns=feature_columns
)

probabilities = model.predict_proba(X_new)[:, 1]

predictions = (probabilities >= threshold).astype(int)

output = pd.DataFrame({
    "customerID": customer_ids,
    "Churn_Probability": probabilities,
    "Predicted_Churn": predictions,
    "Prediction_Label": [
        "Churn" if p == 1 else "No Churn"
        for p in predictions
    ]
})

output.to_csv(
    os.path.join(
        os.path.dirname(__file__),
        "predictions.csv"
    ),
    index=False
)

print("New Customer Predictions Completed!")
print(output.to_string(index=False))
print("Saved: predictions.csv")
