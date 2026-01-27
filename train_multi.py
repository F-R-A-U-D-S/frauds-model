import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier


# Load multi-customer training data
# =========================
# Expect columns like:
# account_id, timestamp, merchant, amount, mcc, city, country, channel, is_fraud
df = pd.read_csv("synthetic_multi_customer.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

# IMPORTANT: sort by account then time BEFORE shift-based features
df = df.sort_values(["account_id", "timestamp"]).reset_index(drop=True)


# Feature Engineering (GROUPED PER ACCOUNT)
# =========================
# Basic time features
df["hour"] = df["timestamp"].dt.hour
df["weekday"] = df["timestamp"].dt.weekday
df["month"] = df["timestamp"].dt.month

# Merchant + MCC frequency per account
df["merchant_freq"] = df.groupby(["account_id", "merchant"])["merchant"].transform("count")
df["mcc_freq"] = df.groupby(["account_id", "mcc"])["mcc"].transform("count")

# Merchant avg amount per account
merchant_avg = df.groupby(["account_id", "merchant"])["amount"].transform("mean")
df["merchant_avg"] = merchant_avg
df["amount_dev"] = df["amount"] - merchant_avg

# Days since last merchant use per account
df["last_seen"] = df.groupby(["account_id", "merchant"])["timestamp"].shift()
df["days_since_merchant"] = (df["timestamp"] - df["last_seen"]).dt.days.fillna(-1)

# is_online flag
df["is_online"] = (df["channel"] == "ONLINE").astype(int)

# Merchant novelty (rare merchant for this account => higher novelty)
df["merchant_novelty"] = 1 / (df["merchant_freq"] + 1)

# Hour deviation per account + merchant
merchant_hour_avg = df.groupby(["account_id", "merchant"])["hour"].transform("mean")
df["hour_dev"] = (df["hour"] - merchant_hour_avg).abs()

# Per-merchant amount Z-score per account
merchant_std = df.groupby(["account_id", "merchant"])["amount"].transform("std")
merchant_std = merchant_std.fillna(0).replace(0, 1)
df["z_amount_merchant"] = (df["amount"] - merchant_avg) / merchant_std
df["z_amount_merchant"] = df["z_amount_merchant"].replace([np.inf, -np.inf], 0).fillna(0)


# Feature sets
# * account_id is NOT a feature! *
# =========================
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

X = df[numeric_cols + categorical_cols].copy()
y = df["is_fraud"].astype(int).copy()
groups = df["account_id"].copy()


# Train/test split by account
# Test size 20%
# =========================
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]


# Preprocessing
# =========================
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocess = ColumnTransformer([
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, categorical_cols),
])

# =========================
# Model
# No more SMOTE, uses class weight "balanced" instead
# =========================
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=16,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42,
    class_weight="balanced",  # no more SMOTE
)

pipeline = Pipeline([
    ("preprocess", preprocess),
    ("model", rf),
])

# Train + Evaluate
# =========================
pipeline.fit(X_train, y_train)
preds = pipeline.predict(X_test)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, preds))
print("\nClassification Report:")
print(classification_report(y_test, preds))

# Save
# =========================
joblib.dump(pipeline, "model/fraud_model.pkl")
print("\nSaved model/fraud_model.pkl")
