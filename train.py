"""Train and evaluate credit scoring classification models."""
from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, f1_score, precision_score, recall_score,
    roc_auc_score, RocCurveDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "credit_data.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET = "creditworthy"

def add_features(data):
    """Create useful ratios from financial history."""
    data = data.copy()
    data["debt_to_income"] = data["outstanding_debt"] / data["annual_income"].clip(lower=1)
    data["loan_to_income"] = data["loan_amount"] / data["annual_income"].clip(lower=1)
    return data

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Dataset must contain target column '{TARGET}'.")

    X = add_features(df.drop(columns=[TARGET]))
    y = df[TARGET].astype(int)

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=8, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=10, min_samples_leaf=4,
            class_weight="balanced", random_state=42, n_jobs=-1
        )
    }

    results = []
    fitted_models = {}
    for name, classifier in candidates.items():
        pipeline = Pipeline([
            ("preprocessing", preprocessing),
            ("classifier", classifier)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        metrics = {
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1_score": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities)
        }
        results.append(metrics)
        fitted_models[name] = pipeline
        print(f"\n{name}")
        print(classification_report(
            y_test, predictions, target_names=["Not creditworthy", "Creditworthy"],
            zero_division=0
        ))

    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    best_model = fitted_models[best_name]
    joblib.dump(best_model, MODEL_DIR / "credit_scoring_model.joblib")
    with open(MODEL_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "target": TARGET}, f, indent=2)

    best_predictions = best_model.predict(X_test)
    best_probabilities = best_model.predict_proba(X_test)[:, 1]
    ConfusionMatrixDisplay.from_predictions(
        y_test, best_predictions,
        display_labels=["Not creditworthy", "Creditworthy"],
        cmap="Blues"
    )
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    RocCurveDisplay.from_predictions(y_test, best_probabilities)
    plt.title(f"ROC Curve - {best_name}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=150)
    plt.close()

    print(f"\nBest model: {best_name}")
    print(f"Saved model to: {MODEL_DIR / 'credit_scoring_model.joblib'}")
    print(f"Evaluation files saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
