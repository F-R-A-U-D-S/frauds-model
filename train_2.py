import pandas as pd
import numpy as np
import joblib
import shap

from sklearn.ensemble import IsolationForest, RandomForestRegressor

# Load trained pipeline
pipeline = joblib.load("model/fraud_model.pkl")
pre = pipeline.named_steps["preprocess"]
model = pipeline.named_steps["model"]

# Load uploaded CSV (SINGLE ACCOUNT)
df = pd.read_csv("csv/single_user_upload.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

# Feature Engineering (per uploaded account)
# =========================
# Time features
df["hour"] = df["timestamp"].dt.hour
df["weekday"] = df["timestamp"].dt.weekday
df["month"] = df["timestamp"].dt.month

# Merchant + MCC frequency (within this file = this user)
df["merchant_freq"] = df.groupby("merchant")["merchant"].transform("count")
df["mcc_freq"] = df.groupby("mcc")["mcc"].transform("count")

# Merchant amount profile
merchant_avg = df.groupby("merchant")["amount"].transform("mean")
df["merchant_avg"] = merchant_avg
df["amount_dev"] = df["amount"] - merchant_avg

# Per-merchant Z-score
merchant_std = (
    df.groupby("merchant")["amount"]
    .transform("std")
    .fillna(0)
    .replace(0, 1)
)
df["z_amount_merchant"] = (df["amount"] - merchant_avg) / merchant_std
df["z_amount_merchant"] = (
    df["z_amount_merchant"]
    .replace([np.inf, -np.inf], 0)
    .fillna(0)
)

# Recency
df["last_seen"] = df.groupby("merchant")["timestamp"].shift()
df["days_since_merchant"] = (df["timestamp"] - df["last_seen"]).dt.days.fillna(-1)

# Channel
df["is_online"] = (df["channel"] == "ONLINE").astype(int)

# Merchant novelty
df["merchant_novelty"] = 1 / (df["merchant_freq"] + 1)

# Hour deviation
merchant_hour_avg = df.groupby("merchant")["hour"].transform("mean")
df["hour_dev"] = (df["hour"] - merchant_hour_avg).abs()

# Model input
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

X_raw = df[numeric_cols + categorical_cols].copy()

# Transform
# =========================
X_transformed = pre.transform(X_raw)
if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()
X_transformed = X_transformed.astype(float)

feature_names = pre.get_feature_names_out()
print("X_transformed shape:", X_transformed.shape)


# RandomForest fraud prediction
# =========================
probs = pipeline.predict_proba(X_raw)[:, 1]
THRESHOLD = 0.65
preds = (probs >= THRESHOLD).astype(int)

df["fraud_confidence"] = probs.round(3)
df["is_fraud"] = preds

print("Fraud predictions:", int(preds.sum()))

# Anomaly detection (for per-upload baseline)
# =========================
# anomaly_score is "higher = more anomalous"
iso = IsolationForest(
    n_estimators=300,
    contamination=0.02,   # expected anomaly fraction; TODO: tune later
    random_state=42
)
iso.fit(X_transformed)

normality = iso.score_samples(X_transformed)     # higher = more normal
df["anomaly_score"] = (-normality).astype(float) # higher = more anomalous

# TODO: also add a flag (top 2% anomalies) for UI filtering
pct = 0.98
anom_threshold = df["anomaly_score"].quantile(pct)
df["anomaly_flag"] = (df["anomaly_score"] >= anom_threshold).astype(int)

print("Anomalies flagged:", int(df["anomaly_flag"].sum()))

# Optional: review priority score (sort queue)
anom = df["anomaly_score"].values
anom_norm = (anom - anom.min()) / (anom.max() - anom.min() + 1e-9)
df["review_priority"] = 0.7 * anom_norm + 0.3 * probs

# SHAP explanations (fraud)
# =========================
explainer = shap.Explainer(model, X_transformed, algorithm="tree")
shap_output = explainer(X_transformed)
shap_vals_fraud = shap_output.values[:, :, 1]  # class 1

# SHAP explanations for anomalies via surrogate
# =========================
# May not be used
surrogate = RandomForestRegressor(
    n_estimators=400,
    random_state=42,
    n_jobs=-1
)
surrogate.fit(X_transformed, df["anomaly_score"].values)

sur_explainer = shap.Explainer(surrogate, X_transformed, algorithm="tree")
sur_shap = sur_explainer(X_transformed)
shap_vals_anom = sur_shap.values  # (rows, features)

# =========================
# Human-readable explanations
# =========================
translation_map = {
    "num__amount": "Unusual transaction amount",
    "num__amount_dev": "Amount far from typical for this merchant",
    "num__z_amount_merchant": "Amount unusually high for this merchant",
    "num__hour": "Unusual transaction time",
    "num__weekday": "Unusual day of week for spending",
    "num__month": "Out-of-pattern month",
    "num__merchant_freq": "Merchant rarely used",
    "num__mcc_freq": "Merchant category rarely used",
    "num__merchant_avg": "Amount inconsistent with typical spending at this merchant",
    "num__days_since_merchant": "Merchant not used recently",
    "num__is_online": "Unusual purchase channel",
    "num__merchant_novelty": "New or uncommon merchant",
    "num__hour_dev": "Transaction time deviates from usual pattern",
}

def translate_feature(name: str) -> str:
    if name in translation_map:
        return translation_map[name]

    if name.startswith("cat__merchant_"):
        return f"Unusual merchant ({name.replace('cat__merchant_', '')})"

    if name.startswith("cat__mcc_"):
        return f"Unusual merchant category (MCC {name.replace('cat__mcc_', '')})"

    if name.startswith("cat__city_"):
        return f"Unfamiliar city ({name.replace('cat__city_', '')})"

    if name.startswith("cat__country_"):
        return f"Unfamiliar country ({name.replace('cat__country_', '')})"

    return name


def build_reason_text(shap_row, feature_names, x_row, top_n=3):
    idx_sorted = np.argsort(shap_row)[::-1]
    reasons = []

    for i in idx_sorted:
        if shap_row[i] <= 0:
            break

        fname = feature_names[i]

        # Only show active categorical features
        if fname.startswith("cat__") and x_row[i] < 0.5:
            continue

        reasons.append(translate_feature(fname))

        if len(reasons) >= top_n:
            break

    return "; ".join(reasons)


# =========================
# Attach explanations
# =========================
fraud_reasoning = [""] * len(df)
anom_reasoning = [""] * len(df)

for i in range(len(df)):
    # Fraud reasoning: only when flagged as fraud
    if preds[i] == 1:
        reason_text = build_reason_text(
            shap_vals_fraud[i],
            feature_names,
            X_transformed[i],
            top_n=3
        )
        fraud_reasoning[i] = f"{reason_text} (confidence={df.loc[i, 'fraud_confidence']:.2f})"

    # Anomaly reasoning: only when anomaly_flag is checked
    if df.loc[i, "anomaly_flag"] == 1:
        reason_text = build_reason_text(
            shap_vals_anom[i],
            feature_names,
            X_transformed[i],
            top_n=3
        )
        anom_reasoning[i] = f"{reason_text} (anomaly_score={df.loc[i, 'anomaly_score']:.3f})"

df["reasoning"] = fraud_reasoning
df["anomaly_reasoning"] = anom_reasoning

# Sort output for review (highest priority first)
df = df.sort_values("review_priority", ascending=False).reset_index(drop=True)

# Save
out_path = "predictions_with_reasons.csv"
df.to_csv(out_path, index=False)
print(f"Saved {out_path}")