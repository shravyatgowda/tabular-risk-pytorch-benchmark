"""PyTorch MLP vs Random Forest. Thresholds are chosen on validation, scored on test."""
import json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def score(name, val_p, yv, test_p, yt, train_s, infer_s):
    t = max(np.linspace(.05, .95, 91), key=lambda t: f1_score(yv, val_p > t))
    pred = test_p > t
    return {"model": name, "f1": round(f1_score(yt, pred), 3),
            "precision": round(precision_score(yt, pred), 3), "recall": round(recall_score(yt, pred), 3),
            "train_s": round(train_s, 2), "infer_ms": round(infer_s*1000, 2)}

def main():
    torch.manual_seed(0)
    d = pd.read_csv("data/transactions.csv")
    X, y = d.drop(columns="risky").values, d.risky.values
    Xtr, Xt, ytr, yt = train_test_split(X, y, test_size=.2, stratify=y, random_state=0)
    Xtr, Xv, ytr, yv = train_test_split(Xtr, ytr, test_size=.2, stratify=ytr, random_state=0)
    sc = StandardScaler().fit(Xtr); Xtr, Xv, Xt = (sc.transform(a) for a in (Xtr, Xv, Xt))

    t0 = time.time(); rf = RandomForestClassifier(300, min_samples_leaf=3, random_state=0).fit(Xtr, ytr)
    rf_train = time.time()-t0
    vp = rf.predict_proba(Xv)[:, 1]; t0 = time.time(); tp = rf.predict_proba(Xt)[:, 1]
    results = [score("random_forest", vp, yv, tp, yt, rf_train, time.time()-t0)]

    ten = lambda a: torch.tensor(a, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=.003, weight_decay=1e-4)
    loss = nn.BCEWithLogitsLoss()
    A, B = ten(Xtr), ten(ytr).unsqueeze(1); t0 = time.time()
    for _ in range(40):
        for i in torch.randperm(len(A)).split(256):
            opt.zero_grad(); loss(net(A[i]), B[i]).backward(); opt.step()
    train_s = time.time()-t0
    with torch.no_grad():
        vp = torch.sigmoid(net(ten(Xv))).numpy().ravel()
        t0 = time.time(); tp = torch.sigmoid(net(ten(Xt))).numpy().ravel(); inf = time.time()-t0
    results.append(score("pytorch_mlp", vp, yv, tp, yt, train_s, inf))
    Path("output").mkdir(exist_ok=True)
    torch.save(net.state_dict(), "output/mlp.pt")
    Path("output/metrics.json").write_text(json.dumps(
        {"positive_rate": round(float(y.mean()), 3), "results": results}, indent=2))
    print(results, y.mean())
if __name__ == "__main__":
    main()
