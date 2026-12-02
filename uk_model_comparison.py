import pandas as pd
import joblib
import json
from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    train_test_split,
    cross_validate,
    StratifiedKFold
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "uk_accidents_cleaned.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

print("Loading UK collision dataset...")

df = pd.read_csv(DATA_FILE)

FEATURES = [
    "day_of_week",
    "speed_limit",
    "road_type",
    "weather_conditions",
    "light_conditions",
    "road_surface_conditions",
    "urban_or_rural_area",
    "junction_detail",
    "hour",
    "month",
    "is_weekend",
    "is_rush_hour",
    "is_night"
]

X = df[FEATURES].apply(
    pd.to_numeric, errors="coerce"
)

y = df["collision_severity"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Model configurations
models = {
    "Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest Original": RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Random Forest Unweighted": RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ),

    "Random Forest Alternative": RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

results = []
pipelines = {}

for name, classifier in models.items():

    print("\nEvaluating:", name, flush=True)

    steps = [
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        ))
    ]

    if name == "Logistic Regression":
        steps.append(
            ("scaler", StandardScaler())
        )

    steps.append(("classifier", classifier))

    pipeline = Pipeline(steps)

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy",
            "macro_f1": "f1_macro"
        },
        n_jobs=1,
        error_score="raise"
    )

    result = {
        "model": name,
        "accuracy": float(
            scores["test_accuracy"].mean()
        ),
        "balanced_accuracy": float(
            scores["test_balanced_accuracy"].mean()
        ),
        "macro_f1": float(
            scores["test_macro_f1"].mean()
        )
    }

    results.append(result)
    pipelines[name] = pipeline

    print(
        f"Accuracy: {result['accuracy']:.2%}"
    )
    print(
        f"Balanced Accuracy: "
        f"{result['balanced_accuracy']:.2%}"
    )
    print(
        f"Macro F1: {result['macro_f1']:.4f}"
    )

# Compare cross-validation results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="macro_f1",
    ascending=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    MODEL_DIR / "uk_model_comparison.csv",
    index=False
)

# Select best model using cross-validation
best_name = results_df.iloc[0]["model"]
best_model = pipelines[best_name]

print("\nBest Model:", best_name)
print("Training selected model...")

best_model.fit(X_train, y_train)

# Final held-out test evaluation
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

balanced_acc = balanced_accuracy_score(
    y_test, y_pred
)

macro_f1 = f1_score(
    y_test, y_pred, average="macro"
)

print("\nFINAL TEST RESULTS")

print(f"Accuracy: {accuracy:.2%}")
print(f"Balanced Accuracy: {balanced_acc:.2%}")
print(f"Macro F1 Score: {macro_f1:.4f}")

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=[1, 2, 3],
    target_names=["Fatal", "Serious", "Slight"],
    zero_division=0
))

classifier = best_model.named_steps["classifier"]

feature_importances = {}

if hasattr(classifier, "feature_importances_"):

    feature_importances = {
        name: float(value)
        for name, value in zip(
            FEATURES,
            classifier.feature_importances_
        )
    }

# Save new model separately
joblib.dump(
    best_model,
    MODEL_DIR / "uk_best_model.pkl"
)

metadata = {
    "model_name": best_name,
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced_acc),
    "macro_f1": float(macro_f1),
    "features": FEATURES,
    "total_records": len(df),
    "train_size": len(X_train),
    "test_size": len(X_test),
    "n_estimators": getattr(
        classifier, "n_estimators", None
    ),
    "classes": ["Fatal", "Serious", "Slight"],
    "feature_importances": feature_importances,
    "confusion_matrix": confusion_matrix(
        y_test,
        y_pred,
        labels=[1, 2, 3]
    ).tolist(),
    "model_comparison": results
}

with open(
    MODEL_DIR / "uk_best_model_meta.json",
    "w"
) as f:
    json.dump(metadata, f, indent=4)

print("\nBest model saved successfully!")
print("Model comparison completed!")