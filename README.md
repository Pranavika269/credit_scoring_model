# Credit Scoring Model

## Objective
Predict an individual's creditworthiness using historical financial and repayment information. This project demonstrates classification using Logistic Regression, Decision Tree, and Random Forest.

## Project contents
- `data/credit_data.csv` — sample synthetic financial dataset
- `train.py` — preprocessing, feature engineering, training, model comparison, and evaluation
- `predict.py` — predicts the result for a sample loan applicant
- `models/` — trained model is saved here after training
- `outputs/` — comparison metrics, confusion matrix, and ROC curve are saved here

## Dataset columns
- `age`
- `annual_income`
- `loan_amount`
- `outstanding_debt`
- `credit_history_years`
- `missed_payments`
- `on_time_payment_ratio`
- `employment_years`
- `loan_term_months`
- `previous_defaults`
- `employment_type`
- `education`
- `creditworthy` — target: 1 = creditworthy, 0 = not creditworthy

**Important:** The included CSV is synthetic demonstration data, not real customer or bank data. Replace it with an appropriately authorized, legally obtained dataset for a real research study.

## Run in VS Code or PyCharm

### 1. Extract the ZIP
Extract `Credit_Scoring_Model.zip` and open the extracted folder in your IDE.

### 2. Create a virtual environment (recommended)
Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Train and evaluate
```bash
python train.py
```
This compares all three classifiers using Accuracy, Precision, Recall, F1-Score, and ROC-AUC. The model with the highest ROC-AUC is saved as `models/credit_scoring_model.joblib`.

### 5. Predict for an applicant
```bash
python predict.py
```
To test a different applicant, edit the values in the `applicant` dictionary inside `predict.py`.

## Evaluation metrics
- **Precision:** Of applicants predicted creditworthy, how many actually are creditworthy?
- **Recall:** Of all creditworthy applicants, how many did the model correctly identify?
- **F1-Score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Measures how well the model separates the two classes across thresholds.
- **Accuracy:** Overall proportion of correct predictions.

## Feature engineering
The project derives:
- `debt_to_income` = outstanding debt / annual income
- `loan_to_income` = loan amount / annual income

## Important limitations
This is an educational prototype. It must not be used to approve or reject real loan applicants. Real credit decisions require representative validated data, fairness and bias testing, explainability, security, regulatory review, and human oversight. Metrics on the synthetic sample do not establish real-world performance.
