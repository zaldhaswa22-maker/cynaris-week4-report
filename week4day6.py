# Cell 1 — Task 1: Baseline Disparate Impact (UCI Adult, by gender)
import numpy as np, pandas as pd
from sklearn.datasets import fetch_openml

df = fetch_openml("adult", version=2, as_frame=True).frame.dropna()
y = (df["class"] == ">50K").astype(float).to_numpy()
sex = (df["sex"] == "Male").astype(int).to_numpy()
print("Baseline DI:", y[sex == 0].mean() / y[sex == 1].mean())