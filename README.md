# A Bias Generation Framework for Fairness Benchmarking on Real-World Datasets

## Usage

```python
import pandas as pd
from bias_gen import generate_artificial_bias

df = pd.read_csv("data.csv")

biased_df = generate_artificial_bias(
    df,
    target_col="income",        # binary label column
    s=["sex"],                  # sensitive attribute(s) to target
    v={"sex": ["Female"]},      # values defining the targeted group(s)
    k=200,                      # number of synthetic biased rows to add
    t=0.8,                      # 0 = least typical, 1 = most typical rows
    positive_class=1,
    negative_class=0,
    random_state=0,             # for reproducible output
)
```

**Note:** `biased_df` is `df` with `k` additional synthetic rows appended. Synthetic rows are bootstrapped from typical `income == 1` observations of `sex == "Female"`, relabelled as `income == 0`. See the docstring of `generate_artificial_bias` in [bias_gen.py](bias_gen.py) for the full parameter reference, and [test_bias_gen.py](test_bias_gen.py) for a runnable end-to-end example.
