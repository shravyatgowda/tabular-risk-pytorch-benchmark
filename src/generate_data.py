"""Synthetic imbalanced transaction data."""
from pathlib import Path
import numpy as np, pandas as pd
def main(n=12000):
    r = np.random.default_rng(42)
    d = pd.DataFrame({"amount": r.lognormal(8, 1, n), "txns_24h": r.poisson(4, n),
                      "account_age_days": r.integers(10, 3000, n),
                      "cross_border": r.binomial(1, .15, n), "night": r.binomial(1, .2, n)})
    z = (1.6*(np.log(d.amount)-8) + .5*(d.txns_24h-4) - d.account_age_days/900
         + 1.8*d.cross_border + 1.2*d.night - 3.6 + r.normal(0, .8, n))
    d["risky"] = (r.random(n) < 1/(1+np.exp(-z*1.8))).astype(int)
    Path("data").mkdir(exist_ok=True)
    d.to_csv("data/transactions.csv", index=False)
if __name__ == "__main__":
    main()
