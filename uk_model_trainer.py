import pandas as pd
import joblib
import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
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

X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
y = df["collision_severity"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Build Random Forest pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

print("\nTraining UK Random Forest model...")

model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
balanced_acc = balanced_accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")

print("\nModel Evaluation")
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

# Feature importance
importance = model.named_steps[
    "classifier"
].feature_importances_

# Save model
MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(
    model,
    MODEL_DIR / "uk_rf_model.pkl"
)

metadata = {
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced_acc),
    "macro_f1": float(macro_f1),
    "features": FEATURES,
    "total_records": len(df),
    "train_size": len(X_train),
    "test_size": len(X_test),
    "n_estimators": 100,
    "classes": ["Fatal", "Serious", "Slight"],
    "feature_importances": {
        name: float(value)
        for name, value in zip(FEATURES, importance)
    },
    "confusion_matrix": confusion_matrix(
        y_test,
        y_pred,
        labels=[1, 2, 3]
    ).tolist()
}

with open(MODEL_DIR / "uk_model_meta.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\nUK model saved successfully!")
print("Training completed!")