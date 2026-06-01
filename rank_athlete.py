"""
Erg Athlete Ranker
==================
Given an athlete's age, gender, distance, and actual speed (or time),
this script ranks them against all comparable athletes in the dataset
using the trained model's predicted speeds as a fair baseline.

Usage:
    python rank_athlete.py --age 28 --gender Women --distance 2000 --speed 295.5
    python rank_athlete.py --age 28 --gender Women --distance 2000 --time 6:45.0

Outputs:
    - Overall rank within gender + distance
    - Age group rank
    - Percentile
    - Closest athletes above and below
"""

import argparse
import pickle
import sys
import numpy as np
import pandas as pd

DATA_PATH  = "erg.csv"
MODEL_PATH = "erg_model.pkl"

AGE_GROUPS = [
    (0,  12,  "0-12"),
    (13, 18,  "13-18"),
    (19, 29,  "19-29"),
    (30, 39,  "30-39"),
    (40, 49,  "40-49"),
    (50, 54,  "50-54"),
    (55, 59,  "55-59"),
    (60, 64,  "60-64"),
    (65, 99,  "65+"),
]

def get_age_group(age: int) -> str:
    for lo, hi, label in AGE_GROUPS:
        if lo <= age <= hi:
            return label
    return "Unknown"

def parse_time(time_str: str) -> float:
    """Convert 'M:SS.s' string to total seconds."""
    try:
        parts = time_str.split(":")
        minutes = float(parts[0])
        seconds = float(parts[1])
        return minutes * 60 + seconds
    except Exception:
        raise ValueError(f"Invalid time format '{time_str}'. Use M:SS.s e.g. 6:45.0")

def speed_to_time(speed: float, distance: int) -> str:
    total_sec = (distance / speed) * 60
    mins = int(total_sec // 60)
    secs = total_sec % 60
    return f"{mins}:{secs:05.2f}"

def split_str(speed: float) -> str:
    split_sec = (500 / speed) * 60
    mins = int(split_sec // 60)
    secs = split_sec % 60
    return f"{mins}:{secs:05.2f} /500m"


def rank_athlete(age: int, gender: str, distance: int, speed: float):

    # ── Load data ──────────────────────────────────────────────────────────
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        sys.exit(f"Error: '{DATA_PATH}' not found. Place erg.csv in the same folder.")

    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
    except FileNotFoundError:
        sys.exit(f"Error: '{MODEL_PATH}' not found. Run train_erg_model.py first.")

    # ── Add model-predicted speed to every row ─────────────────────────────
    features = ["Age", "Gender", "Distance", "Type", "Verified", "Year"]
    df["PredictedSpeed"] = model.predict(df[features])

    # ── Compute residuals (actual - predicted) as fair performance score ───
    # Positive residual = faster than expected = better
    df["Residual"] = df["Speed"] - df["PredictedSpeed"]

    # ── Athlete's predicted speed & residual ──────────────────────────────
    athlete_input = pd.DataFrame([{
        "Age": age, "Gender": gender, "Distance": distance,
        "Type": "R", "Verified": "Yes", "Year": 2024,
    }])
    athlete_predicted = model.predict(athlete_input)[0]
    athlete_residual  = speed - athlete_predicted

    # ── Filter dataset to same gender + distance ───────────────────────────
    pool = df[(df["Gender"] == gender) & (df["Distance"] == distance)].copy()
    if pool.empty:
        sys.exit(f"No data found for {gender}, {distance}m.")

    # ── Overall rank (all ages, same gender + distance) ────────────────────
    overall_sorted = pool.sort_values("Residual", ascending=False).reset_index(drop=True)
    overall_rank   = int((overall_sorted["Residual"] > athlete_residual).sum()) + 1
    overall_total  = len(overall_sorted)
    percentile     = round(100 * (1 - (overall_rank - 1) / overall_total), 1)

    # ── Filter to same age group for fair neighbour comparison ────────────
    age_group = get_age_group(age)
    pool = pool[pool["Age_Group"] == age_group].copy()
    if pool.empty:
        sys.exit(f"No data found for {gender}, {distance}m, age group {age_group}.")

    # Sort age group pool by residual descending for ranking
    pool = pool.sort_values("Residual", ascending=False).reset_index(drop=True)
    pool["FairRank"] = pool.index + 1

    # ── Age group rank ─────────────────────────────────────────────────────
    ag_rank  = int((pool["Residual"] > athlete_residual).sum()) + 1
    ag_total = len(pool)

    # ── Nearest athletes by raw speed (same age group, most intuitive) ────
    speed_sorted = pool.sort_values("Speed", ascending=False).reset_index(drop=True)
    above = speed_sorted[speed_sorted["Speed"] > speed].tail(3).iloc[::-1]
    below = speed_sorted[speed_sorted["Speed"] < speed].head(3)

    # ── Print report ───────────────────────────────────────────────────────
    print()
    print("=" * 52)
    print("  ERG ATHLETE RANKING REPORT")
    print("=" * 52)
    print(f"  Athlete  : {age}yo {gender}, {distance:,}m")
    print(f"  Speed    : {speed:.1f} m/min")
    print(f"  Time     : {speed_to_time(speed, distance)}")
    print(f"  Split    : {split_str(speed)}")
    print(f"  Expected : {athlete_predicted:.1f} m/min  ({speed_to_time(athlete_predicted, distance)})")
    delta = speed - athlete_predicted
    sign  = "+" if delta >= 0 else ""
    print(f"  vs model : {sign}{delta:.1f} m/min  ({'above' if delta >= 0 else 'below'} expected)")
    print()
    print(f"  OVERALL RANK   : {overall_rank} / {overall_total}  (top {percentile}%)")
    print(f"  AGE GROUP RANK : {ag_rank} / {ag_total}  ({age_group})")
    print()

    if not above.empty:
        print("  Athletes just ahead of you:")
        for _, row in above.iterrows():
            print(f"    #{int(row['FairRank']):>3}  {row['Name']:<22} "
                  f"{row['Speed']:.1f} m/min  {speed_to_time(row['Speed'], distance)}")

    print(f"\n  ► YOU  ({age}yo {gender})  {speed:.1f} m/min  {speed_to_time(speed, distance)}\n")

    if not below.empty:
        print("  Athletes just behind you:")
        for _, row in below.iterrows():
            print(f"    #{int(row['FairRank']):>3}  {row['Name']:<22} "
                  f"{row['Speed']:.1f} m/min  {speed_to_time(row['Speed'], distance)}")

    print()
    print("=" * 52)
    print("  Note: ranking uses model-adjusted scores so athletes")
    print("  of different ages/years are compared fairly.")
    print("=" * 52)
    print()


def main():
    parser = argparse.ArgumentParser(description="Rank an erg athlete against the dataset.")
    parser.add_argument("--age",      type=int,   required=True, help="Athlete age")
    parser.add_argument("--gender",   type=str,   required=True, choices=["Men", "Women"], help="Men or Women")
    parser.add_argument("--distance", type=int,   required=True, choices=[2000, 6000, 10000], help="Distance in metres")
    parser.add_argument("--speed",    type=float, default=None,  help="Speed in m/min")
    parser.add_argument("--time",     type=str,   default=None,  help="Time as M:SS.s e.g. 6:45.0")
    args = parser.parse_args()

    if args.speed is None and args.time is None:
        sys.exit("Error: provide either --speed or --time.")
    if args.speed is not None and args.time is not None:
        sys.exit("Error: provide only one of --speed or --time, not both.")

    if args.time:
        total_sec = parse_time(args.time)
        speed = (args.distance / total_sec) * 60
    else:
        speed = args.speed

    rank_athlete(args.age, args.gender, args.distance, speed)


if __name__ == "__main__":
    main()