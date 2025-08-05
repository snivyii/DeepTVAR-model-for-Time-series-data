import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# --- Load và xử lý dữ liệu ---
file_path = 'TexasTurbine.csv'
df = pd.read_csv(file_path, index_col=0, parse_dates=True)
df = df.dropna()
df[df.columns] = df[df.columns].apply(pd.to_numeric, errors='coerce')
df = df.dropna()
df = df[(df != 0).all(axis=1)]

# Xử lý outliers
z_scores = np.abs(stats.zscore(df.select_dtypes(include=[np.number])))
df = df[(z_scores < 3).all(axis=1)]

# Làm mượt dữ liệu
df_smooth = df.rolling(window=3, min_periods=1).mean()
df = df_smooth.copy()

def check_stationarity_and_diff(data):
    for col in data.columns:
        adf_test = adfuller(data[col].dropna())
        p_value = adf_test[1]
        if p_value > 0.05:
            print(f"{col} is not stationary, applying differencing.")
            data[col] = data[col].diff()
        else:
            print(f"{col} is stationary.")
    return data.dropna()

df = check_stationarity_and_diff(df)

# Normalize
scaler = StandardScaler()
data_scaled = scaler.fit_transform(df)

# --- Tạo dữ liệu có lag ---
def create_lagged_dataset(data, lag):
    X, y = [], []
    for i in range(lag, len(data)):
        X.append(data[i - lag:i])
        y.append(data[i])
    return np.array(X), np.array(y)

# --- Hàm tạo LSTM model ---
def build_lstm_model(input_shape, output_dim):
    model = Sequential()
    model.add(LSTM(64, activation='tanh', input_shape=input_shape))
    model.add(Dense(output_dim))
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return model

# --- Tìm lag tốt nhất ---
def find_best_lag_with_lstm(data, max_lag=10):
    tscv = TimeSeriesSplit(n_splits=3)
    scores = []

    for lag in range(1, max_lag + 1):
        X, y = create_lagged_dataset(data, lag)
        fold_errors = []

        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model = build_lstm_model(input_shape=(lag, data.shape[1]), output_dim=data.shape[1])
            early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

            model.fit(X_train, y_train, validation_data=(X_val, y_val),
                      epochs=50, batch_size=32, verbose=0, callbacks=[early_stop])

            y_pred = model.predict(X_val, verbose=0)
            error = mean_squared_error(y_val, y_pred)
            fold_errors.append(np.sqrt(error))

        avg_score = np.mean(fold_errors)
        scores.append((lag, avg_score))
        print(f"Lag {lag}: RMSE = {avg_score:.4f}")

    best_lag = min(scores, key=lambda x: x[1])[0]
    print(f"\n✅ Best lag selected (with LSTM): {best_lag}")
    return best_lag

# --- Chạy tìm lag ---
best_lag = find_best_lag_with_lstm(data_scaled, max_lag=10)
