import pandas as pd
import sqlite3
import joblib
import random

# Load model
model = joblib.load("models/match_predictor.pkl")

# Connect DB
conn = sqlite3.connect("epl.db")

# Load data
df = pd.read_sql("SELECT * FROM matches", conn)

# Latest season
latest = sorted(df["Season"].unique())[-1]
season_df = df[df["Season"] == latest]

# Teams
teams = pd.concat([
    season_df["HomeTeam"],
    season_df["AwayTeam"]
]).unique()

# Sim count (start smaller)
SIMULATIONS = 100

results = {
    team: {
        "points": [],
        "titles": 0,
        "top4": 0,
        "relegated": 0
    }
    for team in teams
}

print("Running simulations...")

# ---------------- SIMULATION ----------------

for sim in range(SIMULATIONS):

    points = {
        team: 0
        for team in teams
    }

    for _, row in season_df.iterrows():

        features = pd.DataFrame(
            [[
                row["HomeShots"],
                row["AwayShots"],
                row["HomeShotsOnTarget"],
                row["AwayShotsOnTarget"],
                row["HomeFouls"],
                row["AwayFouls"]
            ]],
            columns=[
                "HomeShots",
                "AwayShots",
                "HomeShotsOnTarget",
                "AwayShotsOnTarget",
                "HomeFouls",
                "AwayFouls"
            ]
        )

        probs = model.predict_proba(
            features
        )[0]

        classes = model.classes_

        result = random.choices(
            classes,
            weights=probs,
            k=1
        )[0]

        home = row["HomeTeam"]
        away = row["AwayTeam"]

        if result == "H":
            points[home] += 3

        elif result == "A":
            points[away] += 3

        else:
            points[home] += 1
            points[away] += 1

    table = sorted(
        points.items(),
        key=lambda x: x[1],
        reverse=True
    )

    for pos, (team, pts) in enumerate(table):

        results[team]["points"].append(pts)

        if pos == 0:
            results[team]["titles"] += 1

        if pos < 4:
            results[team]["top4"] += 1

        if pos >= len(table)-3:
            results[team]["relegated"] += 1

# ---------------- FINAL ----------------

forecast = []

for team in teams:

    avg_points = sum(
        results[team]["points"]
    ) / SIMULATIONS

    title = (
        results[team]["titles"]
        / SIMULATIONS
    ) * 100

    top4 = (
        results[team]["top4"]
        / SIMULATIONS
    ) * 100

    releg = (
        results[team]["relegated"]
        / SIMULATIONS
    ) * 100

    forecast.append([
        team,
        round(avg_points,1),
        round(title,1),
        round(top4,1),
        round(releg,1)
    ])

forecast_df = pd.DataFrame(
    forecast,
    columns=[
        "Team",
        "AvgPoints",
        "Title%",
        "Top4%",
        "Relegation%"
    ]
)

forecast_df = forecast_df.sort_values(
    by="AvgPoints",
    ascending=False
)

print("\nPREDICT-X FORECAST\n")
print(forecast_df)

conn.close()