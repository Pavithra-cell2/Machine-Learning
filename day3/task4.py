import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score

# ==================================
# REQUIREMENT 1: LOAD DATASET
# ==================================

file_path = Path(__file__).resolve().parent / "customer.csv"

df = pd.read_csv(file_path)

print("1. DATASET LOADED SUCCESSFULLY")
print(df.head())
print("\nDataset Shape:", df.shape)

# Remove rows without target values
target_column = df.columns[-1]
df = df.dropna(subset=[target_column])

X = df.drop(columns=[target_column])
y = df[target_column]

# Remove ID columns if they are unique identifiers
id_columns = [
    col for col in X.columns
    if X[col].nunique() == len(X)
    and X[col].dtype == "object"
]

X = X.drop(columns=id_columns)

print("\nTarget Column:", target_column)
print("Features:", list(X.columns))

# ==================================
# REQUIREMENT 2: COLUMN TRANSFORMER
# ==================================

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

transformer = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

print("\n2. COLUMN TRANSFORMER CREATED SUCCESSFULLY")

# ==================================
# REQUIREMENT 3: PIPELINE + 5 FOLD CV
# ==================================

pipeline = Pipeline(steps=[
    ("preprocessor", transformer),
    ("model", LogisticRegression(max_iter=2000))
])

if len(X) < 5:
    raise ValueError("Dataset must contain at least 5 rows for 5-fold CV.")

cv = KFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_val_score(
    pipeline,
    X,
    y,
    cv=cv,
    scoring="accuracy",
    error_score="raise"
)

print("\n3. FIVE FOLD CROSS VALIDATION")
print("Accuracy Scores:", scores)
print("Pipeline CV Accuracy: {:.2f} +/- {:.2f}".format(
    scores.mean(), scores.std()
))

# ==================================
# REQUIREMENT 4: FIT AND PREDICT
# ==================================

pipeline.fit(X, y)

new_rows = X.head(3).copy()

predictions = pipeline.predict(new_rows)

print("\n4. PREDICTIONS FOR 3 RAW ROWS")
print(predictions)

# ==================================
# REQUIREMENT 5: SAVE AND LOAD
# ==================================

save_path = Path(__file__).resolve().parent / "customer_pipeline.pkl"

joblib.dump(pipeline, save_path)

print("\n5. PIPELINE SAVED SUCCESSFULLY")

loaded_pipeline = joblib.load(save_path)

loaded_predictions = loaded_pipeline.predict(new_rows)

print("Pipeline Loaded Successfully")
print("Loaded Predictions:", loaded_predictions)

print("\n================================")
print("ALL 5 REQUIREMENTS COMPLETED")
print("================================")



