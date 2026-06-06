import pandas as pd
import sqlite3

# Read CSV file
df = pd.read_csv("dataset/epl_final.csv")

# Create SQLite database
conn = sqlite3.connect("epl.db")

# Store data into SQL table
df.to_sql("matches", conn, if_exists="replace", index=False)

print("Dataset loaded into SQL successfully!")

# Verify data
query = "SELECT * FROM matches LIMIT 5"
result = pd.read_sql(query, conn)

print(result)

conn.close()