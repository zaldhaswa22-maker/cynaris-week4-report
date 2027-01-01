import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

try:
    from sklearn.linear_model import LogisticRegression
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

app = FastAPI()

# Prepare dataset with Pandas & NumPy
df = pd.DataFrame({"x": [0.5, 1.0, 4.0, 5.0], "y": [0, 0, 1, 1]})
X, y = df[["x"]].to_numpy(), df["y"].to_numpy()

# Train Scikit-Learn model (falls back to NumPy if Windows blocks DLLs)
model = LogisticRegression().fit(X, y) if SKLEARN_OK else np.linalg.pinv(X) @ y


class Item(BaseModel):
    x: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(item: Item):
    arr = np.array([[item.x]])
    pred = int(model.predict(arr)[0]) if SKLEARN_OK else int((arr @ model)[0] >= 0.5)
    return {"prediction": pred}