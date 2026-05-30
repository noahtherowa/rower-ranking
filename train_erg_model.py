"""
Ergometer (Indoor Rowing) Performance Predictor
================================================
Trains a model to predict a rower's Speed (meters/minute) from their
attributes: Age, Gender, Distance, Race Type, Verified status, and Year.

Usage:
    python train_erg_model.py --data erg.csv

Outputs:
    erg_model.pkl   – trained pipeline (preprocessing + model)
    metrics.txt     – evaluation report
"""

import argparse
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")


# ── 1. Configuration ──────────────────────────────────────────────────────────

FEATURES = ["Age", "Gender", "Distance", "Type", "Verified", "Year"]
TARGET = "Speed"          # metres per minute (derived: Distance / Time)

CATEGORICAL = ["Gender", "Type", "Verified"]
NUMERICAL   = ["Age", "Distance", "Year"]


# ── 2. Load & clean ───────────────────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Drop the 2 rows with missing Split (proxy: Speed also sanity-check)
    df = df.dropna(subset=["Split", "Speed"])

    # Remove extreme Speed outliers (e.g. data-entry errors)
    q_low  = df[TARGET].quantile(0.01)
    q_high = df[TARGET].quantile(0.99)
    df = df[(df[TARGET] >= q_low) & (df[TARGET] <= q_high)]

    print(f"Loaded {len(df):,} rows after cleaning.")
    return df


# ── 3. Build pipeline ─────────────────────────────────────────────────────────

def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )

    model = GradientBoostingRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
    )

    return Pipeline([("preprocessor", preprocessor), ("model", model)])


# ── 4. Train & evaluate ───────────────────────────────────────────────────────

def evaluate(pipeline, X_test, y_test) -> dict:
    y_pred = pipeline.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)
    return {"MAE (m/min)": round(mae, 3), "R²": round(r2, 4)}


def main(data_path: str, output_model: str = "erg_model.pkl",
         output_metrics: str = "metrics.txt"):

    # Load
    df = load_data(data_path)
    X = df[FEATURES]
    y = df[TARGET]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # Evaluate
    metrics = evaluate(pipeline, X_test, y_test)
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="r2")
    metrics["CV R² (mean ± std)"] = f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}"

    # Feature importance (model-level, after encoding)
    enc_cat_names = (
        pipeline.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .get_feature_names_out(CATEGORICAL)
    )
    feature_names = NUMERICAL + list(enc_cat_names)
    importances = pipeline.named_steps["model"].feature_importances_
    feat_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(10)
    )

    # Print results
    print("\n── Evaluation Metrics ───────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print("\n── Top-10 Feature Importances ───────────────────────")
    print(feat_df.to_string(index=False))

    # Save model
    with open(output_model, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"\nModel saved → {output_model}")

    # Save metrics
    with open(output_metrics, "w") as f:
        f.write("Erg Performance Model – Evaluation Report\n")
        f.write("=" * 45 + "\n\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
        f.write("\nTop-10 Feature Importances:\n")
        f.write(feat_df.to_string(index=False))
    print(f"Metrics saved → {output_metrics}")

    # ── 5. Example prediction ─────────────────────────────────────────────────
    example = pd.DataFrame([{
        "Age": 28,
        "Gender": "Women",
        "Distance": 2000,
        "Type": "R",
        "Verified": "Yes",
        "Year": 2023,
    }])
    pred_speed = pipeline.predict(example)[0]
    pred_time_sec = (2000 / pred_speed) * 60
    mins = int(pred_time_sec // 60)
    secs = pred_time_sec % 60
    print(f"\nExample prediction — 28-year-old woman, 2000m race (Ranked, Verified, 2023):")
    print(f"  Predicted Speed : {pred_speed:.1f} m/min")
    print(f"  Predicted Time  : {mins}:{secs:05.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train erg performance model.")
    parser.add_argument("--data",    default="erg.csv",       help="Path to CSV file")
    parser.add_argument("--model",   default="erg_model.pkl", help="Output model path")
    parser.add_argument("--metrics", default="metrics.txt",   help="Output metrics path")
    args = parser.parse_args()

    main(args.data, args.model, args.metrics)
