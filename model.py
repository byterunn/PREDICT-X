import pandas as pd
import sqlite3
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib

# Connect DB
conn = sqlite3.connect("epl.db")

# Load matches
df = pd.read_sql("SELECT * FROM matches", conn)

# Create goal difference feature
df["GoalDiff"] = (
    df["FullTimeHomeGoals"]
    - df["FullTimeAwayGoals"]
)

# Features
X = df[[
    "HomeShots",
    "AwayShots",
    "HomeShotsOnTarget",
    "AwayShotsOnTarget",
    "HomeFouls",
    "AwayFouls"
]]

# Target
y = df["FullTimeResult"]

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Logistic model
model = LogisticRegression(
    max_iter=1000
)

model.fit(X_train, y_train)

# Save
joblib.dump(
    model,
    "models/match_predictor.pkl"
)

print("Match probability model trained!")

conn.close()