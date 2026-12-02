import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "data" / "uk_collisions_2025.csv"

OUTPUT_FILE = BASE_DIR / "data" / "uk_accidents_cleaned.csv"

print("Loading UK road collision data...")

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("Original dataset:", df.shape)

# Select relevant columns
columns = [
    "collision_index",
    "collision_severity",
    "date",
    "time",
    "day_of_week",
    "speed_limit",
    "road_type",
    "weather_conditions",
    "light_conditions",
    "road_surface_conditions",
    "urban_or_rural_area",
    "junction_detail",
    "latitude",
    "longitude"
]

df = df[columns].copy()

# Remove duplicate collisions
df = df.drop_duplicates(subset="collision_index")

# Keep valid severity categories
df = df[df["collision_severity"].isin([1, 2, 3])]

# Convert date and time
df["date"] = pd.to_datetime(
    df["date"], dayfirst=True, errors="coerce"
)

df["hour"] = pd.to_datetime(
    df["time"], format="%H:%M", errors="coerce"
).dt.hour

df["month"] = df["date"].dt.month

# Handle missing and unknown values
df = df.replace(-1, pd.NA)

# Remove records with missing date or hour
df = df.dropna(subset=["date", "hour"])

# Feature engineering
df["is_weekend"] = (
    df["day_of_week"].isin([1, 7])
).astype(int)

df["is_rush_hour"] = (
    df["hour"].between(7, 9)
    | df["hour"].between(16, 18)
).astype(int)

df["is_night"] = (
    (df["hour"] < 6) | (df["hour"] >= 22)
).astype(int)

# Decode collision severity
df["severity_label"] = df["collision_severity"].map({
    1: "Fatal",
    2: "Serious",
    3: "Slight"
})

# Save cleaned dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\nData preprocessing completed!")
print("Cleaned dataset:", df.shape)

print("\nSeverity distribution:")
print(df["severity_label"].value_counts())

print("\nSaved to:", OUTPUT_FILE)