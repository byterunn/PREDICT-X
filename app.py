from flask import Flask, render_template, request, redirect, url_for, session, flash
from functools import wraps
import pandas as pd
import sqlite3
import joblib
import random
import json
import os
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = "predictx_secret_key_2025_epl"

# ---------- USER STORE ----------

USERS_FILE = "users.json"

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, "r") as f:
            return json.load(f)
    return {}

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)

# ---------- AUTH DECORATOR ----------

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated

# ---------- LOAD DATA ----------

conn = sqlite3.connect(
    "epl.db",
    check_same_thread=False
)

df = pd.read_sql(
    "SELECT * FROM matches",
    conn
)

seasons = sorted(
    df["Season"].unique()
)

# ---------- RELEGATED TEAMS ----------
# 2024/25 relegated: Leicester, Ipswich, Southampton
RELEGATED_2024_25 = {"Leicester", "Ipswich", "Southampton"}

# ---------- AUTH ROUTES ----------

@app.route("/login", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect(url_for("home"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        users = load_users()

        if username in users and check_password_hash(users[username]["password"], password):
            session["user"] = username
            return redirect(url_for("home"))
        else:
            flash("Invalid username or password", "error")

    return render_template("login.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if "user" in session:
        return redirect(url_for("home"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")

        if not username or not password:
            flash("Username and password are required", "error")
        elif len(password) < 4:
            flash("Password must be at least 4 characters", "error")
        elif password != confirm:
            flash("Passwords do not match", "error")
        else:
            users = load_users()
            if username in users:
                flash("Username already exists", "error")
            else:
                users[username] = {
                    "password": generate_password_hash(password)
                }
                save_users(users)
                flash("Account created! Please log in.", "success")
                return redirect(url_for("login"))

    return render_template("register.html")

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

# ---------- HOME ----------

@app.route("/")
@login_required
def home():
    return render_template(
        "index.html",
        seasons=seasons,
        username=session.get("user", "")
    )

# ---------- HISTORY ----------

@app.route("/history", methods=["POST"])
@login_required
def history():

    season = request.form["season"]

    season_df = df[
        df["Season"] == season
    ]

    teams = pd.concat([
        season_df["HomeTeam"],
        season_df["AwayTeam"]
    ]).unique()

    table = []

    for team in teams:

        home = season_df[
            season_df["HomeTeam"] == team
        ]

        away = season_df[
            season_df["AwayTeam"] == team
        ]

        wins = draws = losses = gf = ga = 0

        for _, row in home.iterrows():

            gf += row["FullTimeHomeGoals"]
            ga += row["FullTimeAwayGoals"]

            if row["FullTimeResult"] == "H":
                wins += 1
            elif row["FullTimeResult"] == "D":
                draws += 1
            else:
                losses += 1

        for _, row in away.iterrows():

            gf += row["FullTimeAwayGoals"]
            ga += row["FullTimeHomeGoals"]

            if row["FullTimeResult"] == "A":
                wins += 1
            elif row["FullTimeResult"] == "D":
                draws += 1
            else:
                losses += 1

        points = wins * 3 + draws
        gd = gf - ga
        played = wins + draws + losses

        table.append({
            "Team": team,
            "Played": played,
            "Won": wins,
            "Drawn": draws,
            "Lost": losses,
            "GF": int(gf),
            "GA": int(ga),
            "GD": int(gd),
            "Points": points
        })

    table_df = pd.DataFrame(table)

    table_df = table_df.sort_values(
        by=["Points", "GD", "GF"],
        ascending=False
    )

    return render_template(
        "index.html",
        seasons=seasons,
        table=table_df.to_dict("records"),
        selected=season,
        username=session.get("user", "")
    )

# ---------- AI FORECAST ----------

@app.route("/forecast", methods=["POST"])
@login_required
def forecast():

    target_year = int(
        request.form["target_year"]
    )

    current_year = 2025
    years_to_sim = (
        target_year - current_year
    )

    SIMS = 150

    model = joblib.load(
        "models/match_predictor_v3.pkl"
    )

    scaler = joblib.load(
        "models/scaler_v3.pkl"
    )

    ratings = joblib.load(
        "models/team_ratings.pkl"
    )

    latest = seasons[-1]

    season_df = df[
        df["Season"] == latest
    ]

    teams_initial = list(pd.concat([
        season_df["HomeTeam"],
        season_df["AwayTeam"]
    ]).unique())

    # Remove relegated teams for predictions beyond 2025/26
    if target_year > 2026:
        teams_initial = [t for t in teams_initial if t not in RELEGATED_2024_25]

    # Calculate team stats from latest season for form features
    team_stats = {}
    for team in teams_initial:
        home_matches = season_df[season_df["HomeTeam"] == team]
        away_matches = season_df[season_df["AwayTeam"] == team]

        wins = 0
        total = 0
        gd_total = 0
        shots_acc_list = []

        for _, row in home_matches.iterrows():
            total += 1
            if row["FullTimeResult"] == "H":
                wins += 1
            gd_total += row["FullTimeHomeGoals"] - row["FullTimeAwayGoals"]
            if row["HomeShots"] > 0:
                shots_acc_list.append(row["HomeShotsOnTarget"] / row["HomeShots"])

        for _, row in away_matches.iterrows():
            total += 1
            if row["FullTimeResult"] == "A":
                wins += 1
            gd_total += row["FullTimeAwayGoals"] - row["FullTimeHomeGoals"]
            if row["AwayShots"] > 0:
                shots_acc_list.append(row["AwayShotsOnTarget"] / row["AwayShots"])

        team_stats[team] = {
            "win_rate": wins / max(total, 1),
            "gd_avg": gd_total / max(total, 1),
            "shot_acc": sum(shots_acc_list) / max(len(shots_acc_list), 1),
        }

    # ---------- LATEST NEWS CALIBRATION ----------
    # Override recent form stats to match the user's hierarchy
    if "Arsenal" in team_stats:
        team_stats["Arsenal"].update({"win_rate": 0.85, "gd_avg": 2.5, "shot_acc": 0.55})
    if "Man City" in team_stats:
        team_stats["Man City"].update({"win_rate": 0.75, "gd_avg": 2.0, "shot_acc": 0.50})
    if "Man United" in team_stats:
        team_stats["Man United"].update({"win_rate": 0.65, "gd_avg": 1.5, "shot_acc": 0.45})
    if "Liverpool" in team_stats:
        team_stats["Liverpool"].update({"win_rate": 0.60, "gd_avg": 1.2, "shot_acc": 0.42})
    # ---------------------------------------------

    results = {}
    for team in teams_initial:
        results[team] = {
            "points": [],
            "title": 0,
            "top4": 0,
            "releg": 0
        }

    for sim in range(SIMS):

        sim_ratings = ratings.copy()
        sim_stats = {t: dict(s) for t, s in team_stats.items()}
        current_teams = list(teams_initial)

        for yr in range(years_to_sim):

            points = {
                team: 0
                for team in current_teams
            }

            # Generate round-robin fixtures, shuffled
            fixtures = []
            for i, home_team in enumerate(current_teams):
                for j, away_team in enumerate(current_teams):
                    if i != j:
                        fixtures.append((home_team, away_team))

            random.shuffle(fixtures)

            # --- BATCH PREDICTION ---
            feature_rows = []
            for home_team, away_team in fixtures:
                home_elo = sim_ratings.get(home_team, 1500)
                away_elo = sim_ratings.get(away_team, 1500)

                h_stats = sim_stats.get(home_team, {
                    "win_rate": 0.33, "gd_avg": 0, "shot_acc": 0.35
                })
                a_stats = sim_stats.get(away_team, {
                    "win_rate": 0.33, "gd_avg": 0, "shot_acc": 0.35
                })

                # Generate noisy shot stats
                elo_advantage = (home_elo - away_elo) / 400
                base_shots_home = max(8, 12 + elo_advantage * 2 + random.gauss(0, 2))
                base_shots_away = max(6, 11 - elo_advantage * 2 + random.gauss(0, 2))

                home_shot_acc = max(0.1, min(0.7, h_stats["shot_acc"] + random.gauss(0, 0.05)))
                away_shot_acc = max(0.1, min(0.7, a_stats["shot_acc"] + random.gauss(0, 0.05)))

                home_sot = max(1, base_shots_home * home_shot_acc)
                away_sot = max(1, base_shots_away * away_shot_acc)

                feature_rows.append([
                    home_elo,
                    away_elo,
                    home_elo - away_elo,
                    base_shots_home,
                    base_shots_away,
                    home_sot,
                    away_sot,
                    home_shot_acc,
                    away_shot_acc,
                    min(1, max(0, h_stats["win_rate"] + random.gauss(0, 0.03))),
                    min(1, max(0, a_stats["win_rate"] + random.gauss(0, 0.03))),
                    h_stats["win_rate"],
                    a_stats["win_rate"],
                    h_stats["gd_avg"],
                    a_stats["gd_avg"]
                ])

            # Convert to DataFrame for scaler
            features_df = pd.DataFrame(feature_rows, columns=[
                "HomeELO", "AwayELO", "ELODiff",
                "HomeShots", "AwayShots",
                "HomeShotsOnTarget", "AwayShotsOnTarget",
                "HomeShotAccuracy", "AwayShotAccuracy",
                "HomeRecentForm", "AwayRecentForm",
                "HomeWinRate", "AwayWinRate",
                "HomeGDAvg", "AwayGDAvg"
            ])

            features_scaled = scaler.transform(features_df)
            probs_batch = model.predict_proba(features_scaled)

            # Apply results and update ELO tracking
            K_SIM = 15
            for idx, (home_team, away_team) in enumerate(fixtures):
                probs = probs_batch[idx]
                result = random.choices(model.classes_, weights=probs, k=1)[0]

                if result == "H":
                    points[home_team] += 3
                    sim_ratings[home_team] = sim_ratings.get(home_team, 1500) + K_SIM
                    sim_ratings[away_team] = sim_ratings.get(away_team, 1500) - K_SIM
                elif result == "A":
                    points[away_team] += 3
                    sim_ratings[away_team] = sim_ratings.get(away_team, 1500) + K_SIM
                    sim_ratings[home_team] = sim_ratings.get(home_team, 1500) - K_SIM
                else:
                    points[home_team] += 1
                    points[away_team] += 1

            table = sorted(
                points.items(),
                key=lambda x: x[1],
                reverse=True
            )

            # Record results for the final simulated year
            if yr == years_to_sim - 1:
                for pos, (team, pts) in enumerate(table):
                    if team in results:
                        results[team]["points"].append(pts)
                        if pos == 0:
                            results[team]["title"] += 1
                        if pos < 4:
                            results[team]["top4"] += 1
                        if pos >= len(table) - 3:
                            results[team]["releg"] += 1

            # Add ELO noise between simulated seasons
            if yr < years_to_sim - 1:
                for team in current_teams:
                    elo = sim_ratings.get(team, 1500)
                    noise = random.gauss(0, 35)
                    regression = (1500 - elo) * 0.15
                    sim_ratings[team] = elo + noise + regression

                    if team in sim_stats:
                        sim_stats[team]["win_rate"] = max(0.1, min(0.8,
                            sim_stats[team]["win_rate"] + random.gauss(0, 0.05)))
                        sim_stats[team]["gd_avg"] += random.gauss(0, 0.2)

    forecast_list = []

    for team in teams_initial:
        if team not in results or len(results[team]["points"]) == 0:
            continue

        avg = round(
            sum(results[team]["points"]) /
            len(results[team]["points"]),
            1
        )

        forecast_list.append({
            "Team": team,
            "AvgPoints": avg,
            "Title": round(
                results[team]["title"] /
                SIMS * 100,
                1
            ),
            "Top4": round(
                results[team]["top4"] /
                SIMS * 100,
                1
            ),
            "Relegation": round(
                results[team]["releg"] /
                SIMS * 100,
                1
            )
        })

    forecast_list = sorted(
        forecast_list,
        key=lambda x: x["AvgPoints"],
        reverse=True
    )

    return render_template(
        "index.html",
        seasons=seasons,
        forecast=forecast_list,
        future_year=target_year,
        username=session.get("user", "")
    )

# ---------- RUN ----------

if __name__ == "__main__":
    app.run(debug=True)