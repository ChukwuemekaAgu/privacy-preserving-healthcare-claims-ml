import numpy as np
import pandas as pd

np.random.seed(42)
n = 2000

df = pd.DataFrame({
    "patient_age": np.random.randint(18, 85, n),
    "gender": np.random.choice(["M", "F"], n),
    "diagnosis_code": np.random.choice(["J45", "E11", "I10", "K21", "M54"], n),
    "procedure_code": np.random.choice(["99213", "99214", "99215", "99232", "99233"], n),
    "hospital_days": np.random.randint(0, 15, n),
    "claim_amount": np.round(np.random.exponential(scale=150000, size=n) + 5000, 2),
    "num_previous_claims": np.random.randint(0, 20, n),
    "provider_type": np.random.choice(["specialist", "general", "hospital"], n),
    "region": np.random.choice(["north", "south", "east", "west"], n),
    "insurance_plan": np.random.choice(["HMO", "PPO", "EPO"], n),
})

df["unnecessary_claim"] = (
    (df["claim_amount"] > df["claim_amount"].quantile(0.75)) &
    (df["hospital_days"] < 3)
).astype(int)

df.to_csv("data/synthetic_claims.csv", index=False)
print(f"Generated {len(df)} rows → data/synthetic_claims.csv")
print(df["unnecessary_claim"].value_counts())

