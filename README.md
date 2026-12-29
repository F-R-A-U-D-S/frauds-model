# frauds-model

Synthetic data generation and model training for [F.R.A.U.D.S](https://github.com/F-R-A-U-D-S), an explainable fraud detection platform.

This repository produces the two trained models that [frauds-backend](https://github.com/F-R-A-U-D-S/frauds-backend) uses to score uploaded transactions.

## Approach

**Data.** `multi_customer_synthesize.py` simulates a year of transactions for 200 accounts. Each account has its own home city, usual merchants, spending level and active hours. Five kinds of fraud are injected: unusual location, time, merchant, amount and channel. Legitimate late-night, travel and foreign purchases are added too, so unusual does not always mean fraudulent.

**Features.** 13 numeric features compare each transaction with the account's own habits, such as deviation from the usual amount at that merchant or days since the last visit. Merchant, category code (MCC), city and country are one-hot encoded.

**Models.** A Random Forest and an XGBoost classifier, both weighted for class imbalance.

**Evaluation.** The train/test split is by account, so the models are tested on customers they have never seen. Alongside ROC-AUC, the training script reports the share of fraud caught when only the top 1% or 5% of transactions are reviewed.

## Getting started

Requires Python 3.11.

```bash
git clone https://github.com/F-R-A-U-D-S/frauds-model.git
cd frauds-model
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install pandas==2.3.3 numpy==2.2.6 scikit-learn==1.7.0 xgboost==3.2.0 shap==0.50.0 faker
```

Train both models and print their metrics:

```bash
python train_multi.py
```

Score the example file with the full pipeline:

```bash
python pipeline.py
```

To use newly trained models in the API, copy `model/fraud_model_xgb.pkl` and `model/fraud_model_rf.pkl` into `app/ml/models/` in frauds-backend.

## Files

| Path | Purpose |
| --- | --- |
| `multi_customer_synthesize.py` | Generates the training data |
| `single_user_synthesize.py` | Generates one account's history |
| `single_user_demo.py` | One account's history, with transactions crafted to trigger specific rules |
| `train_multi.py` | Feature engineering, training and evaluation |
| `pipeline.py` | Full scoring run: models, anomaly detection, rules and explanations |
| `csv/` | Synthetic datasets |
| `model/` | Trained models |
| `old/` | Earlier experiments |

## Limitations

The training data is synthetic, so results here do not predict performance on real bank data.
