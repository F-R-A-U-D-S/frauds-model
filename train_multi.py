import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Helper: Recall @ top K% review
# =========================
def recall_at_review_rate(y_true, scores, review_rate: float) -> float:
    """
    y_true: array-like of 0/1
    scores: array-like of model scores/probabilities (higher = more fraud)
    review_rate: fraction of transactions reviewed (e.g. 0.01 for top 1%)
    Returns recall among frauds captured in the reviewed set.
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)

    n = len(scores)
    if n == 0:
        return float("nan")

    # number to review
    k = int(np.ceil(n * review_rate))
    k = max(k, 1)

    # top-k indices by score
    top_idx = np.argsort(scores)[::-1][:k]

    fraud_total = int((y_true == 1).sum())
    if fraud_total == 0:
        return float("nan")

    fraud_caught = int((y_true[top_idx] == 1).sum())
    return fraud_caught / fraud_total


# Load data
# Expect: account_id, timestamp, merchant, amount, mcc, city, country, channel, is_fraud
# =========================
df = pd.read_csv("csv/synthetic_multi_customer.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

# IMPORTANT: sort by account then time BEFORE shift-based features
df = df.sort_values(["account_id", "timestamp"]).reset_index(drop=True)


# Feature Engineering (GROUPED PER ACCOUNT)
# =========================
df["hour"] = df["timestamp"].dt.hour.fillna(0).astype(int)
df["weekday"] = df["timestamp"].dt.weekday.fillna(0).astype(int)
df["month"] = df["timestamp"].dt.month.fillna(1).astype(int)

df["merchant_freq"] = df.groupby(["account_id", "merchant"])["merchant"].transform("count")
df["mcc_freq"] = df.groupby(["account_id", "mcc"])["mcc"].transform("count")

merchant_avg = df.groupby(["account_id", "merchant"])["amount"].transform("mean")
df["merchant_avg"] = merchant_avg
df["amount_dev"] = df["amount"] - merchant_avg

df["last_seen"] = df.groupby(["account_id", "merchant"])["timestamp"].shift()
df["days_since_merchant"] = (df["timestamp"] - df["last_seen"]).dt.days.fillna(-1)

df["is_online"] = (df["channel"] == "ONLINE").astype(int)

df["merchant_novelty"] = 1 / (df["merchant_freq"] + 1)

merchant_hour_avg = df.groupby(["account_id", "merchant"])["hour"].transform("mean")
df["hour_dev"] = (df["hour"] - merchant_hour_avg).abs()

merchant_std = df.groupby(["account_id", "merchant"])["amount"].transform("std")
merchant_std = merchant_std.fillna(0).replace(0, 1)
df["z_amount_merchant"] = (df["amount"] - merchant_avg) / merchant_std
df["z_amount_merchant"] = df["z_amount_merchant"].replace([np.inf, -np.inf], 0).fillna(0)


# Feature sets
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


# Model 1: RandomForest
# =========================
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=16,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42,
    class_weight="balanced",
)

rf_pipeline = Pipeline([
    ("preprocess", preprocess),
    ("model", rf),
])


# Model 2: XGBoost (separate)
# =========================
pos = int((y_train == 1).sum())
neg = int((y_train == 0).sum())
scale_pos_weight = neg / max(pos, 1)

xgb = XGBClassifier(
    n_estimators=600,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=scale_pos_weight,
)

xgb_pipeline = Pipeline([
    ("preprocess", preprocess),
    ("model", xgb),
])


# Train + Evaluate RF
# =========================
rf_pipeline.fit(X_train, y_train)
rf_preds = rf_pipeline.predict(X_test)

rf_proba = rf_pipeline.predict_proba(X_test)[:, 1]
rf_roc_auc = roc_auc_score(y_test, rf_proba)

rf_recall_1 = recall_at_review_rate(y_test, rf_proba, 0.01)
rf_recall_5 = recall_at_review_rate(y_test, rf_proba, 0.05)

print("\n=== RandomForest ===")
print("Confusion Matrix:")
print(confusion_matrix(y_test, rf_preds))
print("\nClassification Report:")
print(classification_report(y_test, rf_preds))
print(f"\nROC-AUC: {rf_roc_auc:.4f}")
print(f"Recall@1% review: {rf_recall_1:.4f}")
print(f"Recall@5% review: {rf_recall_5:.4f}")


# Train + Evaluate XGB
# =========================
xgb_pipeline.fit(X_train, y_train)
xgb_preds = xgb_pipeline.predict(X_test)

xgb_proba = xgb_pipeline.predict_proba(X_test)[:, 1]
xgb_roc_auc = roc_auc_score(y_test, xgb_proba)

xgb_recall_1 = recall_at_review_rate(y_test, xgb_proba, 0.01)
xgb_recall_5 = recall_at_review_rate(y_test, xgb_proba, 0.05)

print("\n=== XGBoost ===")
print("Confusion Matrix:")
print(confusion_matrix(y_test, xgb_preds))
print("\nClassification Report:")
print(classification_report(y_test, xgb_preds))
print(f"\nROC-AUC: {xgb_roc_auc:.4f}")
print(f"Recall@1% review: {xgb_recall_1:.4f}")
print(f"Recall@5% review: {xgb_recall_5:.4f}")

# Save both models
# =========================
joblib.dump(rf_pipeline, "model/fraud_model_rf.pkl")
joblib.dump(xgb_pipeline, "model/fraud_model_xgb.pkl")
print("\nSaved:")
print(" - model/fraud_model_rf.pkl")
print(" - model/fraud_model_xgb.pkl")