# Feature Engineering Pipeline Audit

We run a feature engineering pipeline that prepares churn-prediction data. It
executes, but three problems make it unfit for production.

## Your Task (25 Mins)

Audit the `FeatureEngineeringPipeline` class in `main.py` and fix the bugs that cause these three symptoms:

- **Suspiciously Perfect Accuracy:** the offline model evaluates at a fake ~99% accuracy, as if it were cheating during training.
- **Production Crashes:** testing against real-time live events crashes the application with a fatal runtime error.
- **Statistical Distortion:** the distribution of our numerical features looks completely warped compared to real-world values.

Your fixed pipeline must output mathematically sound feature vectors that preserve data distribution integrity without crashing in production.

### Rules

- Do **not** change the code under `if __name__ == "__main__":`.
- Do **not** modify the measurement helper `count_label_leaks`.
- Keep the class and method names and signatures unchanged.
- Standard library only.

### Baseline: what the original script prints

| Output | Original |
|---|---|
| `Mean purchase_amount` | 90.0 |
| `Rows whose feature depends on their own label` | 5/5 |
| Live inference on the unseen `SmartTV` device | `PRODUCTION INFERENCE CRASHED ... KeyError` |

### Expected output after your fix

| Output | Expected |
|---|---|
| `Mean purchase_amount` | 150.0 |
| `Rows whose feature depends on their own label` | 0/5 |
| Live inference on the unseen `SmartTV` device | `Success! Processed row: ...` |

---

## How to Run

```bash
./run.sh
```

---

## Run Tests

Unit tests are located in `test_sample.py`. Add your own cases there to check your work.

```bash
./run_unittests.sh
```

---

## Project Structure

```
├── main.py             # Write your solution here
├── test_sample.py      # Unit tests
├── run.sh              # Runs your solution
├── run_unittests.sh    # Runs all unit tests
└── README.md           # This file
```
