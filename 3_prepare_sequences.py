import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

print("Preparing sequences...")

df = pd.read_csv("clean_weather.csv", parse_dates=['time'], index_col='time')
values = df[['temp']].values

# scale 0–1
scaler = MinMaxScaler()
scaled = scaler.fit_transform(values)

joblib.dump(scaler, "scaler.pkl")   # save for later

# Create sequences: 30 days → predict next day
def create_sequences(data, steps=30):
    X, y = [], []
    for i in range(len(data) - steps):
        X.append(data[i:i+steps])
        y.append(data[i+steps])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled, 30)

# Train/test split
N = len(X)
train_end = int(N * 0.8)

X_train, X_test = X[:train_end], X[train_end:]
y_train, y_test = y[:train_end], y[train_end:]

# Save
np.save("X_train.npy", X_train)
np.save("y_train.npy", y_train)
np.save("X_test.npy",  X_test)
np.save("y_test.npy",  y_test)

print("Sequences prepared and saved!")
print("X_train:", X_train.shape, "y_train:", y_train.shape)
print("X_test:", X_test.shape, "y_test:", y_test.shape)
