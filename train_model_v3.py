import pandas as pd
import sqlite3
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# DB
conn = sqlite3.connect("epl.db")

df = pd.read_sql(
    "SELECT * FROM matches",
    conn
)

df["MatchDate"] = pd.to_datetime(df["MatchDate"])
df = df.sort_values(by="MatchDate").reset_index(drop=True)

# Load ELO ratings
ratings = joblib.load(
    "models/team_ratings.pkl"
)

# ---------- BUILD FEATURES ----------

home_elo = []
away_elo = []
elo_diff = []
home_win_rate = []
away_win_rate = []
home_recent_form = []
away_recent_form = []
home_gd_avg = []
away_gd_avg = []

# Track team histories for form calculation
team_results = {}  # team -> list of recent results (1=win, 0.5=draw, 0=loss)
team_gd = {}       # team -> list of recent goal differences

FORM_WINDOW = 6  # Look at last 6 matches

for idx, row in df.iterrows():

    home = row["HomeTeam"]
    away = row["AwayTeam"]

    h = ratings.get(home, 1500)
    a = ratings.get(away, 1500)

    home_elo.append(h)
    away_elo.append(a)
    elo_diff.append(h - a)

    # Home team form
    if home in team_results and len(team_results[home]) > 0:
        recent = team_results[home][-FORM_WINDOW:]
        home_recent_form.append(sum(recent) / len(recent))
    else:
        home_recent_form.append(0.5)

    # Away team form
    if away in team_results and len(team_results[away]) > 0:
        recent = team_results[away][-FORM_WINDOW:]
        away_recent_form.append(sum(recent) / len(recent))
    else:
        away_recent_form.append(0.5)

    # Home GD average
    if home in team_gd and len(team_gd[home]) > 0:
        recent_gd = team_gd[home][-FORM_WINDOW:]
        home_gd_avg.append(sum(recent_gd) / len(recent_gd))
    else:
        home_gd_avg.append(0)

    # Away GD average
    if away in team_gd and len(team_gd[away]) > 0:
        recent_gd = team_gd[away][-FORM_WINDOW:]
        away_gd_avg.append(sum(recent_gd) / len(recent_gd))
    else:
        away_gd_avg.append(0)

    # Calculate overall win rates
    if home in team_results and len(team_results[home]) > 0:
        all_results = team_results[home]
        home_win_rate.append(sum(1 for r in all_results if r == 1) / len(all_results))
    else:
        home_win_rate.append(0.33)

    if away in team_results and len(team_results[away]) > 0:
        all_results = team_results[away]
        away_win_rate.append(sum(1 for r in all_results if r == 1) / len(all_results))
    else:
        away_win_rate.append(0.33)

    # Update histories AFTER building features
    result = row["FullTimeResult"]
    gd_home = row["FullTimeHomeGoals"] - row["FullTimeAwayGoals"]

    if home not in team_results:
        team_results[home] = []
        team_gd[home] = []
    if away not in team_results:
        team_results[away] = []
        team_gd[away] = []

    if result == "H":
        team_results[home].append(1)
        team_results[away].append(0)
    elif result == "A":
        team_results[home].append(0)
        team_results[away].append(1)
    else:
        team_results[home].append(0.5)
        team_results[away].append(0.5)

    team_gd[home].append(gd_home)
    team_gd[away].append(-gd_home)


df["HomeELO"] = home_elo
df["AwayELO"] = away_elo
df["ELODiff"] = elo_diff
df["HomeRecentForm"] = home_recent_form
df["AwayRecentForm"] = away_recent_form
df["HomeWinRate"] = home_win_rate
df["AwayWinRate"] = away_win_rate
df["HomeGDAvg"] = home_gd_avg
df["AwayGDAvg"] = away_gd_avg

# Shot accuracy features
df["HomeShotAccuracy"] = df["HomeShotsOnTarget"] / df["HomeShots"].clip(lower=1)
df["AwayShotAccuracy"] = df["AwayShotsOnTarget"] / df["AwayShots"].clip(lower=1)

# Features
feature_cols = [
    "HomeELO",
    "AwayELO",
    "ELODiff",
    "HomeShots",
    "AwayShots",
    "HomeShotsOnTarget",
    "AwayShotsOnTarget",
    "HomeShotAccuracy",
    "AwayShotAccuracy",
    "HomeRecentForm",
    "AwayRecentForm",
    "HomeWinRate",
    "AwayWinRate",
    "HomeGDAvg",
    "AwayGDAvg"
]

X = df[feature_cols]

# Target
y = df["FullTimeResult"]

# Temporal split: train on first 80% of matches, test on last 20%
split_idx = int(len(df) * 0.8)
X_train = X.iloc[:split_idx]
X_test = X.iloc[split_idx:]
y_train = y.iloc[:split_idx]
y_test = y.iloc[split_idx:]

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Gradient Boosting Classifier
model = GradientBoostingClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.08,
    subsample=0.8,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)

print(f"\nModel V3 Accuracy: {acc:.3f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred))

# Feature importance
importances = model.feature_importances_
feat_imp = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance:")
print(feat_imp)

# Save
joblib.dump(
    model,
    "models/match_predictor_v3.pkl"
)

joblib.dump(
    scaler,
    "models/scaler_v3.pkl"
)

# Save feature columns for reference
joblib.dump(
    feature_cols,
    "models/feature_cols_v3.pkl"
)

print("\nGradient Boosting Match Predictor V3 saved!")

conn.close()
