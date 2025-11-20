from meteostat import Point, Daily
from datetime import datetime
import pandas as pd

print("Downloading weather data...")

start = datetime(2015, 1, 1)
end   = datetime(2024, 12, 31)

# Coordinates (example: Bangalore) — change if needed
location = Point(12.9716, 77.5946)

data = Daily(location, start, end).fetch().reset_index()
data.to_csv("weather.csv", index=False)

print("weather.csv created successfully!")
print(data.head())
