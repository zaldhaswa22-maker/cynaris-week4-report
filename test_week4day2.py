import unittest
from week4day2 import make_data, run_tradeoff
from week4day2pt2 import compare_models


class TestML(unittest.TestCase):
    def test_bias_variance_output(self):
        df = make_data(n=80)
        res = run_tradeoff(df)
        self.assertEqual(list(res["degree"]), [1, 3, 12])
        self.assertTrue((res["test_mse"] >= 0).all())

    def test_regularisation_output(self):
        res = compare_models()
        self.assertEqual(set(res["model"]), {"OLS", "Ridge", "Lasso"})
        self.assertTrue((res["test_mse"] >= 0).all())


if __name__ == "__main__":
    unittest.main()