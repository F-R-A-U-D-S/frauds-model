import numpy as np
import pandas as pd
from faker import Faker
import random
from datetime import timedelta

fake = Faker()

# =========================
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


def timestamp_for_day(day, active_hours) -> pd.Timestamp:
    h = random.randint(*active_hours)
    return day.replace(hour=h, minute=random.randint(0, 59), second=0, microsecond=0)


def make_customer_profile() -> dict:
    """
    Create a slightly different profile per account to simulate multiple users.
    """
    home_city = random.choice(["Toronto", "Mississauga", "Ottawa", "Montreal", "Vancouver", "Calgary"])
    home_country = "CA"

    avg_amount = random.uniform(15, 60)
    start_h = random.randint(6, 10)
    end_h = random.randint(18, 23)
    active_hours = (start_h, end_h)

    # Pick each customer's merchant mix (with overlap + variation)
    core = random.sample(BASE_CORE_MERCHANTS, k=random.randint(3, 5))
    occasional = random.sample(BASE_OCCASIONAL_MERCHANTS, k=random.randint(2, 5))
    subs = random.sample(BASE_SUBSCRIPTION_MERCHANTS, k=random.randint(1, 3))

    # Some users are more online / travel-prone
    online_bias = random.uniform(0.2, 0.7)   # chance a legit txn is ONLINE
    travel_bias = random.uniform(0.0, 0.15)  # affects legit_noise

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
    pool = profile["core_merchants"] + profile["occasional_merchants"] + [fake.company() for _ in range(3)]
    return random.choice(pool)


# =========================
# Fraud engines (now accept profile + account_id)
# =========================
def fraud_location(day, profile, account_id):
    # 70% chance travel (Canada), 30% foreign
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
    # Late-night pattern for fraud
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
    merchant = fake.company()  # unseen merchant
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
    # Rare late-night legit purchase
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

    # Rare legit foreign purchase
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

    # Legit travel purchase (scale by travel_bias)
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


# Main simulation (MULTI-ACCOUNT)
# =========================
NUM_ACCOUNTS = 200          # adjust as needed
DAYS_PER_ACCOUNT = 365
FRAUD_RATE = 0.15           # per-day chance of injecting 1 fraud txn per account

rows = []

for a in range(NUM_ACCOUNTS):
    account_id = f"A{a:05d}"
    profile = make_customer_profile()

    # Give each account its own start date window
    start = fake.date_time_between(start_date="-365d", end_date="-364d")

    for i in range(DAYS_PER_ACCOUNT):
        day = start + timedelta(days=i)

        # Core legitimate spending behavior
        if random.random() < 0.7:
            merchant = random.choice(profile["core_merchants"])
            rows.append(dict(
                account_id=account_id,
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
                account_id=account_id,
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
                account_id=account_id,
                timestamp=timestamp_for_day(day, profile["active_hours"]),
                merchant=random.choice(profile["subscription_merchants"]),
                amount=random.choice([5.99, 9.99, 14.99]),
                mcc=5815,
                city=profile["home_city"],
                country=profile["home_country"],
                channel="ONLINE",
                is_fraud=0,
            ))

        # Legit noise injection
        legit_noise(day, rows, profile, account_id)

        # Fraud injection
        if random.random() < FRAUD_RATE:
            fn = random.choice(FRAUD_TYPES)
            rows.append(fn(day, profile, account_id))

df = pd.DataFrame(rows)

# Sort for readability (training will re-sort per account anyway)
df = df.sort_values(["account_id", "timestamp"]).reset_index(drop=True)

out_path = "csv/synthetic_multi_customer.csv"
df.to_csv(out_path, index=False)
print(f"Generated multi-customer synthetic dataset: {out_path} (rows={len(df)})")