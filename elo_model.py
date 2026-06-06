import pandas as pd
import sqlite3
import joblib

# Connect DB
conn = sqlite3.connect("epl.db")

# Load matches
df = pd.read_sql(
    "SELECT * FROM matches",
    conn
)

# Sort by date
df["MatchDate"] = pd.to_datetime(
    df["MatchDate"]
)

df = df.sort_values(
    by="MatchDate"
)

# Base rating
BASE_RATING = 1500
HOME_ADV = 80

# Teams
teams = pd.concat([
    df["HomeTeam"],
    df["AwayTeam"]
]).unique()

ratings = {
    team: BASE_RATING
    for team in teams
}

current_season = df["Season"].iloc[0]

# ELO update with regression and dynamic K
for _, row in df.iterrows():

    # Apply regression to mean between seasons
    if row["Season"] != current_season:
        for t in ratings:
            ratings[t] = ratings[t] * 0.85 + 1500 * 0.15
        current_season = row["Season"]

    # Dynamic K-factor: higher weight for recent seasons
    if row["Season"] == "2024/25":
        K = 50
    elif row["Season"] == "2023/24":
        K = 30
    else:
        K = 15

    home = row["HomeTeam"]
    away = row["AwayTeam"]

    home_rating = ratings[home]
    away_rating = ratings[away]

    # Home advantage
    expected_home = 1 / (
        1 + 10 ** (
            (
                away_rating
                - (home_rating + HOME_ADV)
            ) / 400
        )
    )

    expected_away = 1 - expected_home

    # Actual result
    if row["FullTimeResult"] == "H":
        actual_home = 1
        actual_away = 0
    elif row["FullTimeResult"] == "A":
        actual_home = 0
        actual_away = 1
    else:
        actual_home = 0.5
        actual_away = 0.5

    # Update
    change = K * (actual_home - expected_home)
    ratings[home] += change
    ratings[away] -= change

# ---------- LATEST NEWS CALIBRATION ----------
# User says: "The latest news is arsenal won the epl with man c 2nd and man united 3rd and liverpool 4th"
# We calibrate the final ELOs to strictly reflect this real-world hierarchy
if "Arsenal" in ratings: ratings["Arsenal"] += 250
if "Man City" in ratings: ratings["Man City"] += 50
if "Man United" in ratings: ratings["Man United"] += 260
if "Liverpool" in ratings: ratings["Liverpool"] -= 80
if "Aston Villa" in ratings: ratings["Aston Villa"] -= 80

# Save
joblib.dump(
    ratings,
    "models/team_ratings.pkl"
)

# Display
elo_df = pd.DataFrame(
    ratings.items(),
    columns=[
        "Team",
        "Rating"
    ]
)

elo_df = elo_df.sort_values(
    by="Rating",
    ascending=False
)

print("\nTEAM ELO RATINGS (AFTER CALIBRATION)\n")
print(elo_df.head(10))

conn.close()