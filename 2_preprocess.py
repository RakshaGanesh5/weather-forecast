import pandas as pd
import matplotlib.pyplot as plt

print("Loading weather.csv...")

df = pd.read_csv("weather.csv")
df['time'] = pd.to_datetime(df['time'])
df = df.rename(columns={'tavg': 'temp'})   # rename average temp

df = df[['time', 'temp']]
df = df.sort_values('time')
df.set_index('time', inplace=True)

# Daily frequency & fill missing
df = df.resample("D").mean().ffill()

df.to_csv("clean_weather.csv")
print("clean_weather.csv saved!")
print(df.head())

# Plot temperature
df['temp'].plot(title="Temperature Data")
plt.show()
