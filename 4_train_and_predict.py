import numpy as np
import joblib
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("Training LSTM...")

# Load data
X_train = np.load("X_train.npy")
y_train = np.load("y_train.npy")
X_test  = np.load("X_test.npy")
y_test  = np.load("y_test.npy")

# Reshape
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test  = X_test.reshape((X_test.shape[0],  X_test.shape[1],  1))

# Build model
model = Sequential([
    LSTM(64, input_shape=(30, 1)),
    Dense(32, activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
model.summary()

# Train
history = model.fit(X_train, y_train, epochs=30, batch_size=32,
                    validation_split=0.1)

# 🔥 SAVE MODEL in modern Keras format
model.save("weather_lstm.keras")
print("Model saved as weather_lstm.keras")

# Predictions
y_pred = model.predict(X_test)

# Inverse scaling
scaler = joblib.load("scaler.pkl")

y_test_real = scaler.inverse_transform(y_test)
y_pred_real = scaler.inverse_transform(y_pred)

# Metrics
mae = mean_absolute_error(y_test_real, y_pred_real)
mse = mean_squared_error(y_test_real, y_pred_real)
rmse = mse ** 0.5

print("MAE:", mae)
print("RMSE:", rmse)

# Plot
plt.figure(figsize=(10,5))
plt.plot(y_test_real, label="Actual")
plt.plot(y_pred_real, label="Predicted")
plt.legend()
plt.show()

# Predict tomorrow
last_30 = X_test[-1].reshape(1, 30, 1)
next_scaled = model.predict(last_30)
next_temp = scaler.inverse_transform(next_scaled)

print("Tomorrow's predicted temperature:", next_temp[0][0])
