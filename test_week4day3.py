import unittest
from pathlib import Path
import tempfile
from week4day3 import save_and_load_models


class TestSerialize(unittest.TestCase):
    def test_roundtrip_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkl_file = str(Path(tmp) / "m.pkl")
            job_file = str(Path(tmp) / "m.joblib")
            df = save_and_load_models(pkl_file, job_file)
            self.assertTrue(bool(df.loc[0, "matches_pickle"]))
            self.assertTrue(bool(df.loc[0, "matches_joblib"]))


if __name__ == "__main__":
    unittest.main()