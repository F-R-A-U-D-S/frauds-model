import numpy as np
import pandas as pd
from faker import Faker
import random
from datetime import timedelta

fake = Faker()

# Customer profile
profile = {
    "home_city": "Toronto",
    "home_country": "CA",
    "core_merchants": ["Metro", "Starbucks", "Shell", "Tim Hortons", "Loblaws"],
    "occasional_merchants": ["H&M", "Uniqlo", "Uber", "Indigo", "Best Buy"],
    "subscription_merchants": ["Spotify", "Netflix", "iCloud Storage"],
    "avg_amount": 25,
    "active_hours": (8, 21),  
    "payday_weekday": 4,  
}

HOME = profile["home_city"]
FOREIGN_COUNTRIES = ["US", "MX", "FR", "GB", "DE"]
TRAVEL_CITIES = ["Ottawa", "Montreal", "Calgary", "Vancouver", "Edmonton"]

# MCC definitions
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

def merchant_mcc(merchant):
    return MCC.get(merchant, random.choice(FAKE_MCC_POOL))

def random_merchant():
    pool = (
        profile["core_merchants"]
        + profile["occasional_merchants"]
        + [fake.company() for _ in range(3)]
    )
    return random.choice(pool)

def normal_amount(avg):
    return round(np.random.lognormal(np.log(avg), 0.5), 2)

def timestamp_for_day(day, hour_range=None):
    if hour_range is None:
        hour_range = profile["active_hours"]
    h = random.randint(*hour_range)
    return day.replace(hour=h, minute=random.randint(0, 59))

# Fraud Behaviour Engines
# 1. LOCATION ANOMALY (new city / foreign)
def fraud_location(day):
    # 70% chance travel, 30% foreign
    if random.random() < 0.7:
        city = random.choice(TRAVEL_CITIES)
        country = "CA"
    else:
        city = fake.city()
        country = random.choice(FOREIGN_COUNTRIES)

    merchant = random_merchant()
    return dict(
        timestamp=timestamp_for_day(day),
        merchant=merchant,
        amount=normal_amount(profile["avg_amount"] * random.uniform(1.0, 2.0)),
        mcc=merchant_mcc(merchant),
        city=city,
        country=country,
        channel="ONLINE",
        is_fraud=1,
    )


# 2. TIME-OF-DAY ANOMALY (late-night spending)
def fraud_time(day):
    merchant = random_merchant()

    if random.random() < 0.8:
        ts = timestamp_for_day(day, (0, 5))
    else:
        ts = timestamp_for_day(day)

    return dict(
        timestamp=ts,
        merchant=merchant,
        amount=normal_amount(profile["avg_amount"]),
        mcc=merchant_mcc(merchant),
        city=HOME,
        country="CA",
        channel="ONLINE",
        is_fraud=1,
    )


# 3. Merchant anomaly (rare or unseen merchant)
def fraud_merchant(day):
    # uncommon merchant, fake name
    merchant = fake.company()
    return dict(
        timestamp=timestamp_for_day(day),
        merchant=merchant,
        amount=normal_amount(profile["avg_amount"] * random.uniform(0.5, 3.0)),
        mcc=merchant_mcc(merchant),
        city=HOME,
        country="CA",
        channel=random.choice(["ONLINE", "POS"]),
        is_fraud=1,
    )


# 4. Amount anomaly (sudden large spike)
def fraud_amount(day):
    merchant = random.choice(profile["core_merchants"])
    base = profile["avg_amount"]
    amount = round(base * random.uniform(3, 6), 2)

    return dict(
        timestamp=timestamp_for_day(day),
        merchant=merchant,
        amount=amount,
        mcc=merchant_mcc(merchant),
        city=HOME,
        country="CA",
        channel="POS",
        is_fraud=1,
    )


# 5. Channel anomaly (unexpected online pattern)
def fraud_channel(day):
    merchant = random.choice(profile["occasional_merchants"])
    amount = normal_amount(profile["avg_amount"] * random.uniform(1.5, 3.0))

    return dict(
        timestamp=timestamp_for_day(day),
        merchant=merchant,
        amount=amount,
        mcc=merchant_mcc(merchant),
        city=HOME,
        country="CA",
        channel="ONLINE",  # pattern here is a surge of online spending
        is_fraud=1,
    )

# Combine fraud types
FRAUD_TYPES = [
    fraud_location,
    fraud_time,
    fraud_merchant,
    fraud_amount,
    fraud_channel,
]

# Legitimate behavioral noise injection
def legit_noise(day, rows):
    # Rare late-night legit purchase
    if random.random() < 0.02:
        merchant = random.choice(profile["core_merchants"])
        rows.append(dict(
            timestamp=timestamp_for_day(day, (0, 5)),
            merchant=merchant,
            amount=normal_amount(profile["avg_amount"]),
            mcc=merchant_mcc(merchant),
            city=HOME,
            country="CA",
            channel="ONLINE",
            is_fraud=0,
        ))

    # Rare legit foreign purchase
    if random.random() < 0.01:
        merchant = random_merchant()
        rows.append(dict(
            timestamp=timestamp_for_day(day),
            merchant=merchant,
            amount=normal_amount(profile["avg_amount"] * 1.5),
            mcc=merchant_mcc(merchant),
            city=fake.city(),
            country=random.choice(FOREIGN_COUNTRIES),
            channel="ONLINE",
            is_fraud=0,
        ))

    # Rare legit travel purchase
    if random.random() < 0.03:
        city = random.choice(TRAVEL_CITIES)
        merchant = random.choice(profile["occasional_merchants"])
        rows.append(dict(
            timestamp=timestamp_for_day(day),
            merchant=merchant,
            amount=normal_amount(profile["avg_amount"] * 1.2),
            mcc=merchant_mcc(merchant),
            city=city,
            country="CA",
            channel="POS",
            is_fraud=0,
        ))


# -----------------------------------
# Main Simulation
# -----------------------------------

# Training signal
# Randomly inject frauds based on FRAUD_RATE
FRAUD_RATE = 0.15
rows = []

# Simulation start date - one year of data
start = fake.date_time_between(start_date="-365d", end_date="-364d")
# Generate daily transactions
for i in range(365):
    day = start + timedelta(days=i)
    weekday = day.weekday()

    # Core legitimate spending behavior
    if random.random() < 0.7:
        merchant = random.choice(profile["core_merchants"])
        rows.append(dict(
            timestamp=timestamp_for_day(day),
            merchant=merchant,
            amount=normal_amount(profile["avg_amount"]),
            mcc=merchant_mcc(merchant),
            city=HOME,
            country="CA",
            channel=random.choice(["POS", "ONLINE"]),
            is_fraud=0,
        ))

    # Occasional spending
    if random.random() < 0.25:
        merchant = random.choice(profile["occasional_merchants"])
        rows.append(dict(
            timestamp=timestamp_for_day(day),
            merchant=merchant,
            amount=normal_amount(profile["avg_amount"] * 1.7),
            mcc=merchant_mcc(merchant),
            city=HOME,
            country="CA",
            channel=random.choice(["POS", "ONLINE"]),
            is_fraud=0,
        ))

    # Subscription payments
    if day.day in [1, 5, 10, 15, 20, 25]:
        rows.append(dict(
            timestamp=timestamp_for_day(day),
            merchant=random.choice(profile["subscription_merchants"]),
            amount=random.choice([5.99, 9.99, 14.99]),
            mcc=5815,
            city=HOME,
            country="CA",
            channel="ONLINE",
            is_fraud=0,
        ))

    # Legit noise injection
    legit_noise(day, rows)

    # Fraud injection
    if random.random() < FRAUD_RATE:
        fn = random.choice(FRAUD_TYPES)
        rows.append(fn(day))


df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
df.to_csv("single_person_transactions.csv", index=False)
print("Generated behavioral synthetic dataset with overlapping fraud signatures.")