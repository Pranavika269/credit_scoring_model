"""Predict creditworthiness for a single applicant."""
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "credit_scoring_model.joblib"

def main():
    if not MODEL_PATH.exists():
        print("Model not found. Run: python train.py")
        return

    model = joblib.load(MODEL_PATH)

    # Edit these values to test another applicant.
    applicant = {
        "age": 29,
        "annual_income": 720000,
        "loan_amount": 180000,
        "outstanding_debt": 35000,
        "credit_history_years": 7,
        "missed_payments": 0,
        "on_time_payment_ratio": 0.98,
        "employment_years": 5,
        "loan_term_months": 36,
        "previous_defaults": 0,
        "employment_type": "Salaried",
        "education": "Graduate"
    }

    data = pd.DataFrame([applicant])
    data["debt_to_income"] = data["outstanding_debt"] / data["annual_income"].clip(lower=1)
    data["loan_to_income"] = data["loan_amount"] / data["annual_income"].clip(lower=1)

    prediction = int(model.predict(data)[0])
    probability = float(model.predict_proba(data)[0, 1])

    print("\nCREDIT SCORING RESULT")
    print("---------------------")
    print("Decision:", "Likely creditworthy" if prediction == 1 else "Higher credit risk")
    print(f"Estimated creditworthiness probability: {probability:.2%}")
    print("\nNote: This is an educational model, not a real lending decision.")

if __name__ == "__main__":
    main()
