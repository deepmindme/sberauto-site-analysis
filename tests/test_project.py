import json
import unittest
from pathlib import Path

import joblib
import pandas as pd
from fastapi.testclient import TestClient

from src.api import app
from src.data import SessionFeatureEngineer, get_feature_frame, parse_screen_resolution


ROOT = Path(__file__).resolve().parents[1]


class FeatureEngineeringTest(unittest.TestCase):
    def test_screen_resolution_is_robust(self):
        parsed = parse_screen_resolution(pd.Series(["360x720", "1920x1080", "bad", None]))
        self.assertEqual(parsed.loc[0, "screen_width"], 360)
        self.assertEqual(parsed.loc[1, "screen_height"], 1080)
        self.assertEqual(parsed.loc[2, "screen_ratio"], 0)
        self.assertEqual(parsed.loc[3, "screen_width"], 0)

    def test_feature_engineering_has_no_missing_values(self):
        raw = pd.DataFrame(
            [
                {
                    "visit_date": "2021-12-23",
                    "visit_time": "14:36:32",
                    "visit_number": 1,
                    "utm_source": "source",
                    "utm_medium": "organic",
                    "utm_campaign": None,
                    "utm_adcontent": None,
                    "utm_keyword": None,
                    "device_category": "mobile",
                    "device_os": "Android",
                    "device_brand": "Samsung",
                    "device_model": None,
                    "device_screen_resolution": "360x720",
                    "device_browser": "Chrome",
                    "geo_country": "Russia",
                    "geo_city": "Moscow",
                }
            ]
        )
        features = SessionFeatureEngineer(min_category_frequency=1).fit_transform(get_feature_frame(raw))
        self.assertFalse(features.isna().any().any())
        self.assertIn("screen_width", features.columns)
        self.assertIn("is_organic", features.columns)


class ArtifactTest(unittest.TestCase):
    def test_model_artifacts_exist_and_are_consistent(self):
        metadata_path = ROOT / "models" / "metadata.json"
        interpretation_path = ROOT / "models" / "interpretation.json"
        model_path = ROOT / "models" / "model.joblib"

        self.assertTrue(metadata_path.exists())
        self.assertTrue(interpretation_path.exists())
        self.assertTrue(model_path.exists())

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["sample_size"], None)
        self.assertGreater(metadata["n_rows"], 1_800_000)
        self.assertGreater(metadata["metrics"][metadata["model_name"]]["test_roc_auc"], 0.65)

        model = joblib.load(model_path)
        self.assertTrue(hasattr(model, "predict_proba"))


class ApiTest(unittest.TestCase):
    def test_predict_endpoint(self):
        payload = {
            "visit_date": "2021-12-23",
            "visit_time": "14:36:32",
            "visit_number": 1,
            "utm_source": "ZpYIoDJMcFzVoPFsHGJL",
            "utm_medium": "banner",
            "utm_campaign": "LEoPHuyFvzoNfnzGgfcd",
            "utm_adcontent": "vCIpmpaGBnIQhyYNkXqp",
            "utm_keyword": "puhZPIYqKXeFPaUviSjo",
            "device_category": "mobile",
            "device_os": "Android",
            "device_brand": "Huawei",
            "device_model": None,
            "device_screen_resolution": "360x720",
            "device_browser": "Chrome",
            "geo_country": "Russia",
            "geo_city": "Moscow",
        }

        with TestClient(app) as client:
            health = client.get("/health")
            prediction = client.post("/predict", json=payload)
            invalid = client.post("/predict", json={"visit_date": "2021-12-23"})

        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["model_loaded"])
        self.assertEqual(prediction.status_code, 200)
        body = prediction.json()
        self.assertGreaterEqual(body["target_probability"], 0)
        self.assertLessEqual(body["target_probability"], 1)
        self.assertIn(body["target_class"], [0, 1])
        self.assertEqual(invalid.status_code, 422)


if __name__ == "__main__":
    unittest.main()

