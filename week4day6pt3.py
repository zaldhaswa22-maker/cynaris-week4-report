import numpy as np
from sklearn.datasets import fetch_openml

df = fetch_openml("adult", version=2, as_frame=True).frame.dropna().reset_index(drop=True)
y = (df["class"].astype(str).str.contains(">50K")).astype(float).to_numpy()
sex = (df["sex"].astype(str).str.contains("Male")).astype(int).to_numpy()

rw = np.ones(len(y))
for g in (0, 1):
    for l in (0.0, 1.0):
        m = (sex == g) & (y == l)
        rw[m] = ((sex == g).mean() * (y == l).mean()) / m.mean()

print("Weights ready:", rw.min(), rw.max())