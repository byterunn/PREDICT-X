import pandas as pd
import sqlite3
import joblib
import random

def run_forecast():

    # Load models
    model = joblib.load(
        "models/match_predictor_v2.pkl"
    )

    scaler = joblib.load(
        "models/scaler_v2.pkl"
    )

    ratings = joblib.load(
        "models/team_ratings.pkl"
    )

    # Connect DB
    conn = sqlite3.connect(
        "epl.db"
    )

    df = pd.read_sql(
        "SELECT * FROM matches",
        conn
    )

    # Latest season
    latest = sorted(
        df["Season"].unique()
    )[-1]

    season_df = df[
        df["Season"] == latest
    ]

    # Teams
    teams = pd.concat([
        season_df["HomeTeam"],
        season_df["AwayTeam"]
    ]).unique()

    SIMULATIONS = 40

    # Storage
    results = {
        team: {
            "points": [],
            "titles": 0,
            "top4": 0,
            "relegated": 0
        }
        for team in teams
    }

    print(
        "Running V2 simulations..."
    )

    # ---------------- SIMULATION ----------------

    for sim in range(SIMULATIONS):

        points = {
            team: 0
            for team in teams
        }

        for _, row in season_df.iterrows():

            home = row["HomeTeam"]
            away = row["AwayTeam"]

            home_elo = ratings.get(
                home,
                1500
            )

            away_elo = ratings.get(
                away,
                1500
            )

            elo_diff = home_elo - away_elo

            # Feature dataframe
            features = pd.DataFrame(
                [[
                    home_elo,
                    away_elo,
                    elo_diff,
                    row["HomeShots"],
                    row["AwayShots"],
                    row["HomeShotsOnTarget"],
                    row["AwayShotsOnTarget"]
                ]],
                columns=[
                    "HomeELO",
                    "AwayELO",
                    "ELODiff",
                    "HomeShots",
                    "AwayShots",
                    "HomeShotsOnTarget",
                    "AwayShotsOnTarget"
                ]
            )

            # Scale
            features = scaler.transform(
                features
            )

            # Predict probabilities
            probs = model.predict_proba(
                features
            )[0]

            classes = model.classes_

            result = random.choices(
                classes,
                weights=probs,
                k=1
            )[0]

            # Points
            if result == "H":
                points[home] += 3

            elif result == "A":
                points[away] += 3

            else:
                points[home] += 1
                points[away] += 1

        # Sort table
        table = sorted(
            points.items(),
            key=lambda x: x[1],
            reverse=True
        )

        for pos, (team, pts) in enumerate(table):

            results[team]["points"].append(
                pts
            )

            if pos == 0:
                results[team]["titles"] += 1

            if pos < 4:
                results[team]["top4"] += 1

            if pos >= len(table) - 3:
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
            round(avg_points, 1),
            round(title, 1),
            round(top4, 1),
            round(releg, 1)
        ])

    forecast_df = pd.DataFrame(
        forecast,
        columns=[
            "Team",
            "AvgPoints",
            "Title",
            "Top4",
            "Relegation"
        ]
    )

    forecast_df = forecast_df.sort_values(
        by="AvgPoints",
        ascending=False
    )

    print(
        "\nPREDICT-X V2 FORECAST\n"
    )

    print(
        forecast_df
    )

    conn.close()
    return forecast_df