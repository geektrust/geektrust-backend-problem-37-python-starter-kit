import copy
import statistics

# ---- MEASUREMENT HELPER (Do not modify) ----


def count_label_leaks(pipeline_class, rows: list) -> int:
    """Flips each row's own churn label, one at a time, and counts the rows whose
    own device_risk_score changes. A feature that uses its own label is leaking."""
    baseline = pipeline_class().fit_and_transform_training_data(copy.deepcopy(rows))
    leaks = 0
    for i in range(len(rows)):
        flipped = copy.deepcopy(rows)
        flipped[i]["is_churned"] = 1 - flipped[i]["is_churned"]
        result = pipeline_class().fit_and_transform_training_data(flipped)
        if result[i]["device_risk_score"] != baseline[i]["device_risk_score"]:
            leaks += 1
    return leaks


# ---- THE FEATURE PIPELINE TO AUDIT AND REFACTOR ----

class FeatureEngineeringPipeline:
    def __init__(self):
        # Dictionary to store categorical encoding maps
        self.category_mean_map = {}
        # Variable to store global tracking metrics
        self.global_average_amount = 0.0

    def fit_and_transform_training_data(self, dataset: list) -> list:
        """Processes raw historical records to build features for offline training."""
        
        # Symptom: Statistical Distortion
        all_amounts = [row["purchase_amount"] for row in dataset if row["purchase_amount"] is not None]
        self.global_average_amount = statistics.mean(all_amounts)
        
        for row in dataset:
            if row["purchase_amount"] is None:
                row["purchase_amount"] = 0.0  

        # Symptom: Suspiciously Perfect Accuracy
        device_totals = {}
        device_counts = {}
        for row in dataset:
            dev = row["device_type"]
            device_totals[dev] = device_totals.get(dev, 0.0) + row["is_churned"]
            device_counts[dev] = device_counts.get(dev, 0) + 1
            
        for dev in device_totals:
            self.category_mean_map[dev] = device_totals[dev] / device_counts[dev]
            
        # Apply the feature map back to the dataset
        for row in dataset:
            row["device_risk_score"] = self.category_mean_map[row["device_type"]]
            
        return dataset

    def transform_inference_row(self, row: dict) -> dict:
        """Processes a single new incoming transaction live during model inference."""
        # Clean missing values using our saved historical fallback
        if row["purchase_amount"] is None:
            row["purchase_amount"] = self.global_average_amount
            
        # Symptom: Production Crashes
        row["device_risk_score"] = self.category_mean_map[row["device_type"]]
        
        return row


if __name__ == "__main__":
    # --- SETUP HISTORICAL TRAINING DATA ---
    mock_training_data = [
        {"user_id": 1, "purchase_amount": 100.0, "device_type": "iOS", "is_churned": 1},
        {"user_id": 2, "purchase_amount": 150.0, "device_type": "iOS", "is_churned": 0},
        {"user_id": 3, "purchase_amount": None,  "device_type": "Android", "is_churned": 0}, # Missing amount
        {"user_id": 4, "purchase_amount": 200.0, "device_type": "Android", "is_churned": 1},
        {"user_id": 5, "purchase_amount": None,  "device_type": "Android", "is_churned": 0}, # Missing amount
    ]
    
    print("Executing offline feature engineering training pipeline...")
    pristine_rows = copy.deepcopy(mock_training_data)
    pipeline = FeatureEngineeringPipeline()
    processed_training = pipeline.fit_and_transform_training_data(mock_training_data)
    
    print("\nProcessed Training Dataset:")
    print(processed_training)

    mean_amount = sum(r["purchase_amount"] for r in processed_training) / len(processed_training)
    print(f"\nMean purchase_amount: {mean_amount:.1f}")
    leaks = count_label_leaks(FeatureEngineeringPipeline, pristine_rows)
    print(f"Rows whose feature depends on their own label: {leaks}/{len(pristine_rows)}")
    
    # --- SETUP LIVE PRODUCTION INFERENCE ROW ---
    print("\nSimulating live production transaction inference...")
    live_incoming_row = {
        "user_id": 99, 
        "purchase_amount": 50.0, 
        "device_type": "SmartTV" # 🚨 New unseen class
    }
    
    try:
        engineered_row = pipeline.transform_inference_row(live_incoming_row)
        print(f"Success! Processed row: {engineered_row}")
    except Exception as e:
        print(f"❌ PRODUCTION INFERENCE CRASHED WITH ERROR: {type(e).__name__} - {e}")
