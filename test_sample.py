import unittest

from main import FeatureEngineeringPipeline


class TestSolution(unittest.TestCase):
    def test_pipeline_runs(self):
        rows = [{"user_id": 1, "purchase_amount": 100.0, "device_type": "iOS", "is_churned": 1}]
        result = FeatureEngineeringPipeline().fit_and_transform_training_data(rows)
        self.assertIn("device_risk_score", result[0])


if __name__ == "__main__":
    unittest.main()
