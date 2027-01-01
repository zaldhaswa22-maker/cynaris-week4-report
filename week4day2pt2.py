import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def compare_models(seed=42):
    rng = np.random.default_rng(seed)
    x = np.linspace(-3, 3, 120)
    y = 0.5 * x**2 - x + rng.normal(0, 0.5, len(x))
    df = pd.DataFrame({"x": x, "y": y})

    X_train, X_test, y_train, y_test = train_test_split(
        df[["x"]], df["y"], test_size=0.25, random_state=seed
    )

    models = {
        "OLS": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.05, max_iter=10000),
    }

    results = []
    for name, reg in models.items():
        pipe = make_pipeline(PolynomialFeatures(10), StandardScaler(), reg)
        pipe.fit(X_train, y_train)
        results.append({
            "model": name,
            "train_mse": round(mean_squared_error(y_train, pipe.predict(X_train)), 4),
            "test_mse": round(mean_squared_error(y_test, pipe.predict(X_test)), 4),
        })
    return pd.DataFrame(results)


if __name__ == "__main__":
    print(compare_models().to_string(index=False))