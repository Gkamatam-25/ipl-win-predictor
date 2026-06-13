"""
IPL Match Win Predictor — Model Training
Author: Gowthami Kamatam
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("Loading data...")
matches = pd.read_csv("data/matches.csv")
deliveries = pd.read_csv("data/deliveries.csv")

print(f"Matches loaded: {len(matches)} rows")
print(f"Deliveries loaded: {len(deliveries)} rows")

# ── 2. Debug — check what values look like ────────────────────────────────────
print("\nSample match results:")
print(matches[["id","team1","team2","winner","result","method","super_over"]].head(10))
print("\nUnique result values:", matches["result"].unique())
print("Unique super_over values:", matches["super_over"].unique())

# ── 3. Clean matches ──────────────────────────────────────────────────────────
matches_clean = matches.copy()

# Remove matches with no result
matches_clean = matches_clean.dropna(subset=["winner"])
matches_clean = matches_clean[matches_clean["winner"] != ""]

# Remove D/L method matches
matches_clean = matches_clean[matches_clean["method"].isna()].copy()

# Remove super overs
matches_clean = matches_clean[matches_clean["super_over"] == "N"].copy()

# Remove ties
matches_clean = matches_clean[matches_clean["result"] != "tie"].copy()
matches_clean = matches_clean[matches_clean["result"] != "no result"].copy()

print(f"\nMatches after cleaning: {len(matches_clean)} rows")
print("\nSample cleaned matches:")
print(matches_clean[["id","team1","team2","winner"]].head(5))

# ── 4. Get valid match IDs ────────────────────────────────────────────────────
valid_match_ids = matches_clean["id"].tolist()

# Filter deliveries to only valid matches
deliveries_clean = deliveries[deliveries["match_id"].isin(valid_match_ids)].copy()
print(f"\nDeliveries after filtering: {len(deliveries_clean)} rows")

# ── 5. Check team name consistency ───────────────────────────────────────────
print("\nSample batting teams from deliveries:")
print(sorted(deliveries_clean["batting_team"].unique()))
print("\nSample winners from matches:")
print(sorted(matches_clean["winner"].unique()))

# ── 6. Merge deliveries with match info ───────────────────────────────────────
ball_by_ball = deliveries_clean.merge(
    matches_clean[["id", "venue", "team1", "team2",
                   "toss_winner", "toss_decision",
                   "winner", "target_runs"]],
    left_on="match_id",
    right_on="id",
    how="inner"
)

print(f"\nAfter merge: {len(ball_by_ball)} rows")

# ── 7. Second innings only ────────────────────────────────────────────────────
ball_by_ball = ball_by_ball[ball_by_ball["inning"] == 2].copy()
print(f"Second innings rows: {len(ball_by_ball)}")

# ── 8. Verify winner matching ─────────────────────────────────────────────────
print("\nSample check — batting_team vs winner:")
sample = ball_by_ball[["match_id","batting_team","bowling_team","winner"]].drop_duplicates("match_id").head(10)
print(sample)

# ── 9. Sort and build cumulative features ─────────────────────────────────────
ball_by_ball = ball_by_ball.sort_values(["match_id","over","ball"]).copy()

# Cumulative score
ball_by_ball["current_score"] = ball_by_ball.groupby("match_id")["total_runs"].cumsum()

# Wickets
ball_by_ball["wickets_fallen"] = ball_by_ball.groupby("match_id")["is_wicket"].cumsum()

# Balls
ball_by_ball["balls_bowled"] = ball_by_ball.groupby("match_id").cumcount() + 1
ball_by_ball["overs_completed"] = (ball_by_ball["balls_bowled"] // 6).astype(int)

# Target
ball_by_ball["target"] = ball_by_ball["target_runs"]

# Remaining
ball_by_ball["runs_remaining"] = ball_by_ball["target"] - ball_by_ball["current_score"]
ball_by_ball["balls_remaining"] = 120 - ball_by_ball["balls_bowled"]

# Run rates
ball_by_ball["current_rr"] = (
    ball_by_ball["current_score"] /
    (ball_by_ball["balls_bowled"] / 6).replace(0, 0.1)
)
ball_by_ball["required_rr"] = (
    ball_by_ball["runs_remaining"] /
    (ball_by_ball["balls_remaining"] / 6).replace(0, 0.1)
)

# ── 10. Target variable ───────────────────────────────────────────────────────
ball_by_ball["batting_team_won"] = (
    ball_by_ball["batting_team"].str.strip() == ball_by_ball["winner"].str.strip()
).astype(int)

print(f"\nTarget distribution BEFORE filtering:")
print(ball_by_ball["batting_team_won"].value_counts())

# ── 11. Filter meaningful states ─────────────────────────────────────────────
df = ball_by_ball[ball_by_ball["overs_completed"] >= 5].copy()
df = df[df["balls_remaining"] > 0].copy()
df = df[df["runs_remaining"] > 0].copy()
df = df[df["target"].notna()].copy()
df = df[df["required_rr"] < 36].copy()
df = df[df["runs_remaining"] < 200].copy()

print(f"\nFinal dataset: {len(df)} rows")
print(f"Target distribution AFTER filtering:")
print(df["batting_team_won"].value_counts())

# ── 12. Safety check ──────────────────────────────────────────────────────────
if df["batting_team_won"].nunique() < 2:
    print("\n❌ ERROR: Only one class in target. Debugging...")
    print("Sample rows:")
    print(ball_by_ball[["batting_team","winner","batting_team_won"]].drop_duplicates().head(20))
    print("\nThis means batting_team and winner column values don't match.")
    print("Check the sample above to see the mismatch.")
    exit(1)

# ── 13. Encode features ───────────────────────────────────────────────────────
teams = sorted(list(set(
    df["batting_team"].unique().tolist() +
    df["bowling_team"].unique().tolist()
)))
venues = sorted(df["venue"].unique().tolist())

team_encoder = LabelEncoder()
team_encoder.fit(teams)
venue_encoder = LabelEncoder()
venue_encoder.fit(venues)

os.makedirs("model", exist_ok=True)
joblib.dump(team_encoder, "model/team_encoder.pkl")
joblib.dump(venue_encoder, "model/venue_encoder.pkl")
joblib.dump(teams, "model/teams.pkl")
joblib.dump(venues, "model/venues.pkl")

df["batting_team_enc"] = team_encoder.transform(df["batting_team"])
df["bowling_team_enc"] = team_encoder.transform(df["bowling_team"])
df["venue_enc"] = venue_encoder.transform(df["venue"])

# ── 14. Features ─────────────────────────────────────────────────────────────
features = [
    "batting_team_enc",
    "bowling_team_enc",
    "venue_enc",
    "current_score",
    "wickets_fallen",
    "overs_completed",
    "runs_remaining",
    "balls_remaining",
    "current_rr",
    "required_rr",
    "target"
]

X = df[features]
y = df["batting_team_won"]

# ── 15. Train/test split ──────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")

# ── 16. Train models ──────────────────────────────────────────────────────────
print("\nTraining models...")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42
    )
}

best_model = None
best_acc = 0
best_name = ""

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"  ✅ {name}: {acc:.4f} accuracy")
    if acc > best_acc:
        best_acc = acc
        best_model = model
        best_name = name

print(f"\n🏆 Best model: {best_name} with {best_acc:.4f} accuracy")
print("\nClassification Report:")
print(classification_report(y_test, best_model.predict(X_test)))

# ── 17. Save model ────────────────────────────────────────────────────────────
joblib.dump(best_model, "model/ipl_win_predictor.pkl")
joblib.dump(features, "model/features.pkl")
print(f"\n✅ Model saved!")
print("🎉 Training complete!")
