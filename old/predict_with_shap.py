import pandas as pd
import numpy as np
import joblib
import shap

# Load model + data
pipeline = joblib.load("fraud_model.pkl")
df = pd.read_csv("single_person_transactions.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

pre = pipeline.named_steps["preprocess"]
model = pipeline.named_steps["model"]

# Engineered features
# basic time features
df["hour"] = df["timestamp"].dt.hour
df["weekday"] = df["timestamp"].dt.weekday
df["month"] = df["timestamp"].dt.month

# merchant + mcc frequency
df["merchant_freq"] = df.groupby("merchant")["merchant"].transform("count")
df["mcc_freq"] = df.groupby("mcc")["mcc"].transform("count")

# merchant novelty
df["merchant_novelty"] = 1 / (df["merchant_freq"] + 1)

# merchant amount profile
merchant_avg = df.groupby("merchant")["amount"].transform("mean")
df["merchant_avg"] = merchant_avg
df["amount_dev"] = df["amount"] - merchant_avg

# per-merchant Z-score
merchant_std = df.groupby("merchant")["amount"].transform("std").replace(0, 1)
df["z_amount_merchant"] = (df["amount"] - merchant_avg) / merchant_std

# recency
df["last_seen"] = df.groupby("merchant")["timestamp"].shift()
df["days_since_merchant"] = (df["timestamp"] - df["last_seen"]).dt.days.fillna(-1)

# channel
df["is_online"] = (df["channel"] == "ONLINE").astype(int)

# location risk
city_risk_map = {
    "Toronto": 0.0,
    "Mississauga": 0.5,
    "Ottawa": 0.8,
    "Montreal": 0.8,
    "Vancouver": 1.0,
    "Calgary": 1.0,
}
# add some noise to avoid overfitting to exact city risk
df["location_risk"] = df["city"].map(city_risk_map).fillna(1.0)
df["location_risk"] += np.random.normal(0, 0.05, df.shape[0])

# odd-hour
df["odd_hour"] = df["hour"].apply(lambda h: 1 if (h < 8 or h > 21) else 0)

# hour deviation
merchant_hour_avg = df.groupby("merchant")["hour"].transform("mean")
df["hour_dev"] = abs(df["hour"] - merchant_hour_avg)

# Featureset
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
    "merchant_novelty",
    "days_since_merchant",
    "is_online",
    "location_risk",
    "odd_hour",
    "hour_dev",
]

categorical_cols = ["merchant", "mcc", "city", "country"]

X_raw = df[numeric_cols + categorical_cols].copy()

# Transform into model feature space
X_transformed = pre.transform(X_raw)
if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

X_transformed = X_transformed.astype(float)

feature_names = pre.get_feature_names_out()

print("X_transformed shape:", X_transformed.shape)

# SHAP
explainer = shap.Explainer(model, X_transformed, algorithm="tree")
shap_output = explainer(X_transformed)
# SHAP values for fraud class
shap_vals_fraud = shap_output.values[:, :, 1]

print("SHAP rows:", shap_vals_fraud.shape[0])

# Predictions + CONFIDENCE SCORES
preds = pipeline.predict(X_raw)
probs = pipeline.predict_proba(X_raw)[:, 1]  # fraud probability

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)

# Ensure ground truth exists
if "is_fraud" not in df.columns:
    raise ValueError("Ground truth column 'is_fraud' not found in dataset.")

y_true = df["is_fraud"]
y_pred = preds
y_prob = probs

# Metrics
acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, zero_division=0)
rec = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
auc = roc_auc_score(y_true, y_prob)
cm = confusion_matrix(y_true, y_pred)

print("\n========== MODEL METRICS ==========")
print("Accuracy:        ", round(acc, 3))
print("Precision:       ", round(prec, 3))
print("Recall:          ", round(rec, 3))
print("F1 Score:        ", round(f1, 3))
print("ROC-AUC:         ", round(auc, 3))
print("\nConfusion Matrix:")
print(cm)
print("===================================\n")


df["prediction"] = preds
df["fraud_confidence"] = probs.round(3)  # round for readability

print("Fraud predictions:", preds.sum())

# Translation map for features
translation_map = {
    "num__amount": "Unusual transaction amount",
    "num__amount_dev": "Amount far from typical for this merchant",
    "num__z_amount_merchant": "Amount unusually high for this merchant",
    "num__hour": "Unusual transaction time",
    "num__weekday": "Unusual day of week for spending",
    "num__month": "Out-of-pattern month",
    "num__merchant_freq": "Merchant rarely used",
    "num__mcc_freq": "Merchant category rarely used",
    "num__merchant_avg": "Amount inconsistent with user’s average at this merchant",
    "num__days_since_merchant": "Merchant not used recently",
    "num__is_online": "Unusual channel (online vs in-person)",
    "num__location_risk": "Transaction occurred in a higher-risk location",
    "num__odd_hour": "Transaction occurred outside normal active hours",
    "num__hour_dev": "Transaction time inconsistent with user’s typical pattern",
}

# Feature translation
def translate_feature(name):
    if name in translation_map:
        return translation_map[name]

    if name.startswith("cat__merchant_"):
        m = name.replace("cat__merchant_", "")
        return f"Unusual merchant ({m})"

    if name.startswith("cat__mcc_"):
        mcc = name.replace("cat__mcc_", "")
        return f"Unusual merchant category (MCC {mcc})"

    if name.startswith("cat__city_"):
        c = name.replace("cat__city_", "")
        return f"Unfamiliar city ({c})"

    if name.startswith("cat__country_"):
        c = name.replace("cat__country_", "")
        return f"Unfamiliar country ({c})"

    return name

# Natural-language reasoning
def build_reason_text(shap_row, feature_names, x_row, top_n=3):
    idx_sorted = np.argsort(shap_row)[::-1]
    reasons = []

    for i in idx_sorted:
        if shap_row[i] <= 0:
            break

        fname = feature_names[i]
        if fname.startswith("cat__") and x_row[i] < 0.5:
            continue

        reasons.append(translate_feature(fname))

        if len(reasons) >= top_n:
            break

    return "; ".join(reasons)

# Build final reasoning column (with confidence scores)
reasons = [""] * len(df)

for i in range(len(df)):
    if preds[i] == 1:
        reason_text = build_reason_text(
            shap_vals_fraud[i],
            feature_names,
            X_transformed[i]
        )
        conf = df.loc[i, "fraud_confidence"]
        reasons[i] = f"{reason_text} (confidence={conf:.2f})"

df["reasoning"] = reasons

df.to_csv("predictions_with_reasons.csv", index=False)
print("Saved predictions_with_reasons.csv")