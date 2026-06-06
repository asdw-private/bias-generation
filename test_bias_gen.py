"""
Quick smoke test for `generate_artificial_bias`.

Builds a small synthetic dataset, injects bias against one sensitive group,
and checks that the synthetic rows look as expected (correct count, sensitive
attributes fixed to the targeted combination, and labels flipped).

Run with: python test_bias_gen.py
"""

import numpy as np
import pandas as pd

from bias_gen import generate_artificial_bias

rng = np.random.default_rng(0)
n = 200

df = pd.DataFrame({
    "age": rng.normal(40, 10, n),
    "hours_per_week": rng.normal(40, 5, n),
    "education": rng.choice(["Bachelors", "Masters", "HS-grad"], n),
    "sex": rng.choice(["Male", "Female"], n),
    "income": rng.choice([0, 1], n, p=[0.7, 0.3]),
})

s = ["sex"]
v = {"sex": ["Female"]}
k = 20

result = generate_artificial_bias(
    df,
    target_col="income",
    s=s,
    v=v,
    k=k,
    t=0.8,
    positive_class=1,
    negative_class=0,
    random_state=0,
)

n_added = len(result) - len(df)
synthetic = result.iloc[len(df):]

print(f"Original rows: {len(df)}\n")
print(f"Rows after injection: {len(result)} (+{n_added})\n")
print(synthetic[["sex", "income"]].head())

assert n_added == k, f"expected {k} synthetic rows, got {n_added}"
assert (synthetic["sex"] == "Female").all(), "sensitive attribute was not fixed to the targeted value"
assert (synthetic["income"] == 0).all(), "synthetic rows should carry the negative class label"

print("\nSynthetic rows have the expected count, sensitive attribute, and flipped label.")
