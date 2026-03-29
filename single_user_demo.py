"""
single_user_synthesize.py

Generates ONE user's transaction history using the SAME methodology as your multi-user synth,
PLUS an optional DEMO_MODE that injects crafted transactions to trigger specific rule flags.

Outputs:
- csv/single_user_upload.csv   (NO is_fraud column; what the app would receive)
- csv/single_user_labeled.csv  (WITH is_fraud column; for offline evaluation in this repo)
"""

import numpy as np
import pandas as pd
from faker import Faker
import random
from datetime import timedelta
import os

# =========================
# DEMO controls
# =========================
DEMO_MODE = True

# Make runs repeatable (so the demo is stable)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
Faker.seed(SEED)

fake = Faker()

# Base merchant + MCC pools
# =========================
BASE_CORE_MERCHANTS = ["Metro", "Starbucks", "Shell", "Tim Hortons", "Loblaws"]
BASE_OCCASIONAL_MERCHANTS = ["H&M", "Uniqlo", "Uber", "Indigo", "Best Buy"]
BASE_SUBSCRIPTION_MERCHANTS = ["Spotify", "Netflix", "iCloud Storage"]

FOREIGN_COUNTRIES = ["US", "MX", "FR", "GB", "DE"]
TRAVEL_CITIES = ["Ottawa", "Montreal", "Calgary", "Vancouver", "Edmonton"]

MCC = {
    "Metro": 5411,
    "Starbucks": 5814,
    "Shell": 5541,
    "Tim Hortons": 5814,
    "Loblaws": 5411,
    "H&M": 5651,
    "Uniqlo": 5651,
    "Uber": 4121,
    "Indigo": 5942,
    "Best Buy": 5732,
    "Spotify": 5815,
    "Netflix": 5815,
    "iCloud Storage": 4816,
}

FAKE_MCC_POOL = [5411, 5814, 5732, 5942, 5651, 4121, 5999]


def merchant_mcc(merchant: str) -> int:
    return MCC.get(merchant, random.choice(FAKE_MCC_POOL))


def normal_amount(avg: float) -> float:
    return round(np.random.lognormal(np.log(max(avg, 1e-3)), 0.5), 2)


def timestamp_for_day(day: pd.Timestamp, active_hours) -> pd.Timestamp:
    h = random.randint(*active_hours)
    return day.replace(hour=h, minute=random.randint(0, 59), second=0, microsecond=0)


def make_customer_profile() -> dict:
    """
    Same as multi-user: creates a slightly different profile.
    """
    home_city = random.choice(["Toronto", "Mississauga", "Ottawa", "Montreal", "Vancouver", "Calgary"])
    home_country = "CA"

    avg_amount = random.uniform(15, 60)
    start_h = random.randint(6, 10)
    end_h = random.randint(18, 23)
    active_hours = (start_h, end_h)

    core = random.sample(BASE_CORE_MERCHANTS, k=random.randint(3, 5))
    occasional = random.sample(BASE_OCCASIONAL_MERCHANTS, k=random.randint(2, 5))
    subs = random.sample(BASE_SUBSCRIPTION_MERCHANTS, k=random.randint(1, 3))

    online_bias = random.uniform(0.2, 0.7)
    travel_bias = random.uniform(0.0, 0.15)

    return {
        "home_city": home_city,
        "home_country": home_country,
        "core_merchants": core,
        "occasional_merchants": occasional,
        "subscription_merchants": subs,
        "avg_amount": avg_amount,
        "active_hours": active_hours,
        "online_bias": online_bias,
        "travel_bias": travel_bias,
    }


def random_merchant(profile: dict) -> str:
    """
    Important for your rule thresholds:
    - In DEMO_MODE we do NOT generate tons of one-off fake companies,
      because that makes merchant_freq quantiles weird and makes "rare merchant" unreliable.
    """
    if DEMO_MODE:
        pool = (
            profile["core_merchants"]
            + profile["occasional_merchants"]
            + profile["subscription_merchants"]
        )
    else:
        pool = (
            profile["core_merchants"]
            + profile["occasional_merchants"]
            + [fake.company() for _ in range(3)]
        )
    return random.choice(pool)


# =========================
# Fraud engines (same as multi-user)
# =========================
def fraud_location(day, profile, account_id):
    if random.random() < 0.7:
        city = random.choice(TRAVEL_CITIES)
        country = "CA"
    else:
        city = fake.city()
        country = random.choice(FOREIGN_COUNTRIES)

    merchant = random_merchant(profile)
    return dict(
        account_id=account_id,
        timestamp=timestamp_for_day(day, profile["active_hours"]),
        merchant=merchant,
        amount=normal_amount(profile["avg_amount"] * random.uniform(1.0, 2.0)),
        mcc=merchant_mcc(merchant),
        city=city,
        country=country,
        channel="ONLINE",
        is_fraud=1,
    )


def fraud_time(day, profile, account_id):
    merchant = random_merchant(profile)
    if random.random() < 0.8:
        ts = timestamp_for_day(day, (0, 5))
    else:
        ts = timestamp_for_day(day, profile["active_hours"])

    return dict(
        account_id=account_id,
        timestamp=ts,
        merchant=merchant,
        amount=normal_amount(profile["avg_amount"]),
        mcc=merchant_mcc(merchant),
        city=profile["home_city"],
        country=profile["home_country"],
        channel="ONLINE",
        is_fraud=1,
    )


def fraud_merchant(day, profile, account_id):
    # keep this stable in DEMO_MODE too
    merchant = fake.company() if not DEMO_MODE else "Demo Fraud Merchant"
    return dict(
        account_id=account_id,
        timestamp=timestamp_for_day(day, profile["active_hours"]),
        merchant=merchant,
        amount=normal_amount(profile["avg_amount"] * random.uniform(0.5, 3.0)),
        mcc=merchant_mcc(merchant),
        city=profile["home_city"],
        country=profile["home_country"],
        channel=random.choice(["ONLINE", "POS"]),
        is_fraud=1,
    )


def fraud_amount(day, profile, account_id):
    merchant = random.choice(profile["core_merchants"])
    amount = round(profile["avg_amount"] * random.uniform(3, 6), 2)
    return dict(
        account_id=account_id,
        timestamp=timestamp_for_day(day, profile["active_hours"]),
        merchant=merchant,
        amount=amount,
        mcc=merchant_mcc(merchant),
        city=profile["home_city"],
        country=profile["home_country"],
        channel="POS",
        is_fraud=1,
    )


def fraud_channel(day, profile, account_id):
    merchant = random.choice(profile["occasional_merchants"])
    amount = normal_amount(profile["avg_amount"] * random.uniform(1.5, 3.0))
    return dict(
        account_id=account_id,
        timestamp=timestamp_for_day(day, profile["active_hours"]),
        merchant=merchant,
        amount=amount,
        mcc=merchant_mcc(merchant),
        city=profile["home_city"],
        country=profile["home_country"],
        channel="ONLINE",
        is_fraud=1,
    )


FRAUD_TYPES = [fraud_location, fraud_time, fraud_merchant, fraud_amount, fraud_channel]


def legit_noise(day, rows, profile, account_id):
    # unusual time legit
    if random.random() < 0.02:
        merchant = random.choice(profile["core_merchants"])
        rows.append(dict(
            account_id=account_id,
            timestamp=timestamp_for_day(day, (0, 5)),
            merchant=merchant,
            amount=normal_amount(profile["avg_amount"]),
            mcc=merchant_mcc(merchant),
            city=profile["home_city"],
            country=profile["home_country"],
            channel="ONLINE",
            is_fraud=0,
        ))

    # foreign legit
    if random.random() < 0.01:
        merchant = random_merchant(profile)
        rows.append(dict(
            account_id=account_id,
            timestamp=timestamp_for_day(day, profile["active_hours"]),
            merchant=merchant,
            amount=normal_amount(profile["avg_amount"] * 1.5),
            mcc=merchant_mcc(merchant),
            city=fake.city(),
            country=random.choice(FOREIGN_COUNTRIES),
            channel="ONLINE",
            is_fraud=0,
        ))

    # travel legit (CA city)
    if random.random() < (0.03 + profile["travel_bias"]):
        city = random.choice(TRAVEL_CITIES)
        merchant = random.choice(profile["occasional_merchants"])
        rows.append(dict(
            account_id=account_id,
            timestamp=timestamp_for_day(day, profile["active_hours"]),
            merchant=merchant,
            amount=normal_amount(profile["avg_amount"] * 1.2),
            mcc=merchant_mcc(merchant),
            city=city,
            country=profile["home_country"],
            channel="POS",
            is_fraud=0,
        ))


# =========================
# DEMO injection helpers (forces rule triggers)
# =========================
def ts_at(day: pd.Timestamp, hour: int, minute: int) -> pd.Timestamp:
    return day.replace(hour=hour, minute=minute, second=0, microsecond=0)


def add_row(rows, **kwargs):
    rows.append(kwargs)


def inject_demo_events(rows, profile, account_id, start_day: pd.Timestamp):
    """
    Crafted transactions designed to trigger your pipeline rule flags:
    - rule_high_velocity
    - rule_geo_jump
    - rule_new_country_high_amt
    - rule_dormant_spike
    - rule_online_rare_spike (best-effort; depends on quantiles)
    - rule_rare_mcc
    """

    # Put demos late in the year
    demo_day = start_day + timedelta(days=330)

    # 1) High velocity: 3+ txns within 10 minutes
    base_t = ts_at(demo_day, 14, 0)
    for k, amt in enumerate([12.50, 9.99, 18.25, 7.40]):  # 4 txns in 6 minutes
        add_row(
            rows,
            account_id=account_id,
            timestamp=base_t + timedelta(minutes=2 * k),
            merchant=random.choice(profile["core_merchants"]),
            amount=amt,
            mcc=5411,
            city=profile["home_city"],
            country=profile["home_country"],
            channel="POS",
            is_fraud=0,
        )

    # 2) Geo jump: country change within 60 minutes (consecutive rows)
    t1 = ts_at(demo_day, 16, 0)
    t2 = t1 + timedelta(minutes=30)

    add_row(
        rows,
        account_id=account_id,
        timestamp=t1,
        merchant=random.choice(profile["core_merchants"]),
        amount=normal_amount(profile["avg_amount"]),
        mcc=5411,
        city=profile["home_city"],
        country="CA",
        channel="POS",
        is_fraud=0,
    )
    add_row(
        rows,
        account_id=account_id,
        timestamp=t2,
        merchant="Demo Geo Jump Merchant",
        amount=normal_amount(profile["avg_amount"] * 1.2),
        mcc=merchant_mcc("Demo Geo Jump Merchant"),
        city="New York",
        country="US",
        channel="ONLINE",
        is_fraud=1,
    )

    # 3) New country + very high amount (use a country that never appears elsewhere)
    add_row(
        rows,
        account_id=account_id,
        timestamp=ts_at(demo_day, 18, 15),
        merchant="Demo New Country High Amt",
        amount=round(profile["avg_amount"] * 40, 2),
        mcc=merchant_mcc("Demo New Country High Amt"),
        city="Tokyo",
        country="JP",
        channel="ONLINE",
        is_fraud=1,
    )

    # 4) Dormant merchant + amount spike
    dormant_merchant = "Demo Dormant Merchant"
    early_day = start_day + timedelta(days=10)
    for i in range(12):
        add_row(
            rows,
            account_id=account_id,
            timestamp=ts_at(early_day + timedelta(days=i), 10, 0),
            merchant=dormant_merchant,
            amount=20.00,
            mcc=merchant_mcc(dormant_merchant),
            city=profile["home_city"],
            country=profile["home_country"],
            channel="POS",
            is_fraud=0,
        )

    spike_day = start_day + timedelta(days=300)  # big gap
    add_row(
        rows,
        account_id=account_id,
        timestamp=ts_at(spike_day, 11, 30),
        merchant=dormant_merchant,
        amount=900.00,
        mcc=merchant_mcc(dormant_merchant),
        city=profile["home_city"],
        country=profile["home_country"],
        channel="POS",
        is_fraud=1,
    )

    # 5) Online + rare merchant + spike (best-effort)
    # - build a normal baseline for this merchant, then a big spike.
    # - with DEMO_MODE reducing one-off merchants, "rare" quantiles behave better.
    rare_online_merchant = "Demo Rare Online Merchant"
    base_day2 = start_day + timedelta(days=50)
    for i in range(20):
        add_row(
            rows,
            account_id=account_id,
            timestamp=ts_at(base_day2 + timedelta(days=i * 3), 13, 0),
            merchant=rare_online_merchant,
            amount=20.00,
            mcc=merchant_mcc(rare_online_merchant),
            city=profile["home_city"],
            country=profile["home_country"],
            channel="ONLINE",
            is_fraud=0,
        )

    add_row(
        rows,
        account_id=account_id,
        timestamp=ts_at(start_day + timedelta(days=320), 13, 5),
        merchant=rare_online_merchant,
        amount=1000.00,
        mcc=merchant_mcc(rare_online_merchant),
        city=profile["home_city"],
        country=profile["home_country"],
        channel="ONLINE",
        is_fraud=1,
    )

    # 6) Rare MCC (use an MCC that appears rarely in your dataset)
    add_row(
        rows,
        account_id=account_id,
        timestamp=ts_at(demo_day, 19, 30),
        merchant="Demo Rare MCC Merchant",
        amount=normal_amount(profile["avg_amount"]),
        mcc=5999,
        city=profile["home_city"],
        country=profile["home_country"],
        channel="POS",
        is_fraud=1,
    )


# =========================
# Main simulation (SINGLE ACCOUNT)
# =========================
ACCOUNT_ID = "A_SINGLE_00001"
DAYS_PER_ACCOUNT = 365
FRAUD_RATE = 0.15

rows = []

profile = make_customer_profile()

# Start date at a stable point in the past (still random-looking, but repeatable)
# Your original used between -365d and -364d; keep that shape.
start = fake.date_time_between(start_date="-365d", end_date="-364d")

for i in range(DAYS_PER_ACCOUNT):
    day = start + timedelta(days=i)

    # Core legitimate spending behavior
    if random.random() < 0.7:
        merchant = random.choice(profile["core_merchants"])
        rows.append(dict(
            account_id=ACCOUNT_ID,
            timestamp=timestamp_for_day(day, profile["active_hours"]),
            merchant=merchant,
            amount=normal_amount(profile["avg_amount"]),
            mcc=merchant_mcc(merchant),
            city=profile["home_city"],
            country=profile["home_country"],
            channel="ONLINE" if random.random() < profile["online_bias"] else "POS",
            is_fraud=0,
        ))

    # Occasional spending
    if random.random() < 0.25:
        merchant = random.choice(profile["occasional_merchants"])
        rows.append(dict(
            account_id=ACCOUNT_ID,
            timestamp=timestamp_for_day(day, profile["active_hours"]),
            merchant=merchant,
            amount=normal_amount(profile["avg_amount"] * 1.7),
            mcc=merchant_mcc(merchant),
            city=profile["home_city"],
            country=profile["home_country"],
            channel="ONLINE" if random.random() < profile["online_bias"] else "POS",
            is_fraud=0,
        ))

    # Subscription payments
    if day.day in [1, 5, 10, 15, 20, 25]:
        rows.append(dict(
            account_id=ACCOUNT_ID,
            timestamp=timestamp_for_day(day, profile["active_hours"]),
            merchant=random.choice(profile["subscription_merchants"]),
            amount=random.choice([5.99, 9.99, 14.99]),
            mcc=5815,
            city=profile["home_city"],
            country=profile["home_country"],
            channel="ONLINE",
            is_fraud=0,
        ))

    legit_noise(day, rows, profile, ACCOUNT_ID)

    # Fraud injection (random)
    if random.random() < FRAUD_RATE:
        fn = random.choice(FRAUD_TYPES)
        rows.append(fn(day, profile, ACCOUNT_ID))

# Inject deterministic demo rows to force rule flags
if DEMO_MODE:
    inject_demo_events(rows, profile, ACCOUNT_ID, start)

# Build dataframe
df = pd.DataFrame(rows)
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = df.sort_values(["account_id", "timestamp"]).reset_index(drop=True)

# Write outputs
os.makedirs("csv", exist_ok=True)

labeled_path = "csv/single_user_labeled2.csv"
upload_path = "csv/single_user_upload2.csv"

df.to_csv(labeled_path, index=False)

upload_df = df.drop(columns=["is_fraud"])
upload_df.to_csv(upload_path, index=False)

print(f"Wrote labeled evaluation file: {labeled_path} (rows={len(df)})")
print(f"Wrote upload file (no labels): {upload_path} (rows={len(upload_df)})")
print("Profile used:", profile)
print("DEMO_MODE:", DEMO_MODE)