import unittest
from week4day4 import Item, health, predict


class TestApp(unittest.TestCase):
    def test_endpoints(self):
        self.assertEqual(health(), {"status": "ok"})
        self.assertEqual(predict(Item(x=0.5))["prediction"], 0)
        self.assertEqual(predict(Item(x=4.5))["prediction"], 1)


if __name__ == "__main__":
    unittest.main()