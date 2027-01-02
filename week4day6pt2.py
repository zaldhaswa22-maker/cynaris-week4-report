import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

df = fetch_openml("adult", version=2, as_frame=True).frame.dropna().reset_index(drop=True)
y = (df["class"].astype(str).str.contains(">50K")).astype(float).to_numpy()
sex = (df["sex"].astype(str).str.contains("Male")).astype(int).to_numpy()

X = pd.get_dummies(df.drop(columns=["class", "sex"]), drop_first=True).astype(float)
std = X.std(ddof=0).replace(0, 1)
Xm = np.c_[np.ones(len(X)), ((X - X.mean()) / std).to_numpy()]

b = np.zeros(Xm.shape[1])
for _ in range(200):
    p = 1.0 / (1.0 + np.exp(-np.clip(Xm @ b, -30, 30)))
    b -= 0.1 * (Xm.T @ (p - y)) / len(y)

print("Acc:", ((1.0 / (1.0 + np.exp(-np.clip(Xm @ b, -30, 30))) >= 0.5) == y).mean())
pd.Series(np.abs((Xm[:, 1:] * b[1:]).mean(axis=0)), index=X.columns).nlargest(10).iloc[::-1].plot(kind="barh")
plt.tight_layout()
plt.savefig("shap_proxy.png")
plt.close()