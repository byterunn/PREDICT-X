import pandas as pd
import sqlite3
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# DB
conn = sqlite3.connect("epl.db")

df = pd.read_sql(
    "SELECT * FROM matches",
    conn
)

# Load ELO ratings
ratings = joblib.load(
    "models/team_ratings.pkl"
)

# Build ELO features
home_elo = []
away_elo = []
elo_diff = []

for _, row in df.iterrows():

    home = row["HomeTeam"]
    away = row["AwayTeam"]

    h = ratings.get(home,1500)
    a = ratings.get(away,1500)

    home_elo.append(h)
    away_elo.append(a)
    elo_diff.append(h-a)

df["HomeELO"] = home_elo
df["AwayELO"] = away_elo
df["ELODiff"] = elo_diff

# Features
X = df[[
    "HomeELO",
    "AwayELO",
    "ELODiff",
    "HomeShots",
    "AwayShots",
    "HomeShotsOnTarget",
    "AwayShotsOnTarget"
]]

# Scale features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Target
y = df["FullTimeResult"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Better logistic setup
model = LogisticRegression(
    max_iter=5000,
    solver="lbfgs"
)

model.fit(
    X_train,
    y_train
)

acc = model.score(
    X_test,
    y_test
)

print(
    f"\nModel Accuracy: {acc:.3f}"
)

# Save BOTH model + scaler
joblib.dump(
    model,
    "models/match_predictor_v2.pkl"
)

joblib.dump(
    scaler,
    "models/scaler_v2.pkl"
)

print(
    "\nELO Match Predictor V2 saved!"
)

conn.close()