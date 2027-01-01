import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures


def make_data(n=120, seed=42):
    rng = np.random.default_rng(seed)
    x = np.linspace(-3, 3, n)
    y = np.sin(x) + rng.normal(0, 0.25, n)
    return pd.DataFrame({"x": x, "y": y})


def run_tradeoff(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df[["x"]], df["y"], test_size=0.25, random_state=42
    )
    rows = []
    for deg in [1, 3, 12]:
        model = make_pipeline(PolynomialFeatures(deg), LinearRegression())
        model.fit(X_train, y_train)
        rows.append({
            "degree": deg,
            "train_mse": round(mean_squared_error(y_train, model.predict(X_train)), 4),
            "test_mse": round(mean_squared_error(y_test, model.predict(X_test)), 4),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = make_data()
    print(run_tradeoff(data).to_string(index=False))