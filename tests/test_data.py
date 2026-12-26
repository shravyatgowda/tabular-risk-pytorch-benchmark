import pandas as pd
def test_data_is_imbalanced():
    d = pd.read_csv("data/transactions.csv")
    assert 0 < d.risky.mean() < 0.4
