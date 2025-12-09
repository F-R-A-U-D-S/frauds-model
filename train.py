import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.utils import shuffle
import joblib
import numpy as np

# Load + shuffle
df = pd.read_csv("single_person_transactions.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = shuffle(df, random_state=42)

# Feature Engineering
df = df.sort_values("timestamp").reset_index(drop=True)

# Basic time features
df["hour"] = df["timestamp"].dt.hour
df["weekday"] = df["timestamp"].dt.weekday
df["month"] = df["timestamp"].dt.month

# Merchant frequency (used in novelty)
df["merchant_freq"] = df.groupby("merchant")["merchant"].transform("count")

# MCC frequency
df["mcc_freq"] = df.groupby("mcc")["mcc"].transform("count")

# Merchant avg amount
merchant_avg = df.groupby("merchant")["amount"].transform("mean")
df["merchant_avg"] = merchant_avg

# Amount deviation from merchant avg
df["amount_dev"] = df["amount"] - merchant_avg

# Days since last merchant use
df["last_seen"] = df.groupby("merchant")["timestamp"].shift()
df["days_since_merchant"] = (df["timestamp"] - df["last_seen"]).dt.days
df["days_since_merchant"] = df["days_since_merchant"].fillna(-1)

# is_online flag
df["is_online"] = (df["channel"] == "ONLINE").astype(int)

# Merchant Novelty
# new merchant is a higher novelty
# common merchant is a lower novelty
df["merchant_novelty"] = 1 / (df["merchant_freq"] + 1)

# Hour deviation
merchant_hour_avg = df.groupby("merchant")["hour"].transform("mean")
df["hour_dev"] = abs(df["hour"] - merchant_hour_avg)

# Per-merchant amount Z-score
merchant_mean = df.groupby("merchant")["amount"].transform("mean")
merchant_std = df.groupby("merchant")["amount"].transform("std").replace(0, 1)
df["z_amount_merchant"] = (df["amount"] - merchant_mean) / merchant_std

# Feature sets
numeric_cols = [
    "amount",
    "hour",
    "weekday",
    "month",
    "merchant_freq",
    "mcc_freq",
    "merchant_avg",
    "amount_dev",
    "z_amount_merchant",
    "days_since_merchant",
    "is_online",
    "merchant_novelty",
    "hour_dev",
]

categorical_cols = ["merchant", "mcc", "city", "country"]

X = df[numeric_cols + categorical_cols]
y = df["is_fraud"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocess = ColumnTransformer([
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, categorical_cols)
])

# Model
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=16,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42,
)

pipeline = ImbPipeline([
    ("preprocess", preprocess),
    ("smote", SMOTE(k_neighbors=1, random_state=42)),
    ("model", rf),
])

# Train
pipeline.fit(X_train, y_train)

# Evaluate
preds = pipeline.predict(X_test)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, preds))
print("\nClassification Report:")
print(classification_report(y_test, preds))

# Save
joblib.dump(pipeline, "fraud_model.pkl")
print("\nSaved fraud_model.pkl with merchant novelty included.")
