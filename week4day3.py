import pickle
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def save_and_load_models(pickle_path="model.pkl", joblib_path="model.joblib"):
    X, y = make_classification(n_samples=120, n_features=4, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    model = LogisticRegression().fit(X_train, y_train)
    expected = model.predict(X_test)

    with open(pickle_path, "wb") as f:
        pickle.dump(model, f)
    joblib.dump(model, joblib_path)

    with open(pickle_path, "rb") as f:
        pkl_preds = pickle.load(f).predict(X_test)
    job_preds = joblib.load(joblib_path).predict(X_test)

    return pd.DataFrame({
        "matches_pickle": np.array_equal(expected, pkl_preds),
        "matches_joblib": np.array_equal(expected, job_preds),
    }, index=[0])


if __name__ == "__main__":
    print(save_and_load_models())