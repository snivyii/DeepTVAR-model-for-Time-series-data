import pandas as pd
import numpy as np
import random
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from statsmodels.tsa.stattools import adfuller
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# ============== CÀI ĐẶT SEED ==============
SEED = 12
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ============== TIỀN XỬ LÝ DỮ LIỆU ==============
def preprocess_data(file_path):
    # Load data
    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    
    # Chuyển đổi sang số và xử lý missing values
    df = df.apply(pd.to_numeric, errors='coerce')
    df.fillna(df.median(), inplace=True)
    df = df.dropna()

    # Xử lý outliers bằng IQR
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 3*IQR
        upper_bound = Q3 + 3*IQR
        df[col] = np.where((df[col] < lower_bound) | (df[col] > upper_bound), df[col].median(), df[col])

    # Làm mượt bằng Gaussian filter
    for col in numeric_cols:
        df[col] = gaussian_filter1d(df[col], sigma=5)

    # Thêm nhiễu ngẫu nhiên
    for col in numeric_cols:
        noise = np.random.normal(0, 0.1*df[col].std(), size=len(df))
        df[col] += noise

    # Kiểm tra tính dừng
    for col in df.columns:
        result = adfuller(df[col].dropna())
        if result[1] > 0.05:
            df[col] = df[col].diff()
    df = df.dropna()

    # Loại bỏ hàng có giá trị 0
    df = df[(df != 0).all(axis=1)]
    
    return df

# ============== CHUẨN HÓA DỮ LIỆU ==============
def normalize_data(df, method='z-score'):
    if method == 'z-score':
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler()
    
    scaled_data = scaler.fit_transform(df)
    return scaled_data, scaler

# ============== TẠO DỮ LIỆU THEO LAG ==============
def create_lagged_dataset(data, lag):
    X, y = [], []
    for i in range(lag, len(data)):
        X.append(data[i-lag:i])
        y.append(data[i])
    return np.array(X), np.array(y)

# ============== MÔ HÌNH LSTM ==============
def build_lstm_model(input_shape, output_dim):
    tf.keras.utils.set_random_seed(SEED)  # Fix seed cho model
    model = Sequential([
        LSTM(64, activation='tanh', input_shape=input_shape),
        Dense(output_dim)
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return model

# ============== TÌM LAG TỐI ƯU ==============
def find_best_lag_with_lstm(data, max_lag=30, base_seed=42, verbose=True):
    """
    Tìm độ trễ tối ưu sử dụng LSTM với cross-validation (phiên bản không phụ thuộc Streamlit)
    """
    tf.keras.utils.set_random_seed(base_seed)

    if not isinstance(data, (np.ndarray, pd.DataFrame)) or len(data) == 0:
        print("❌ Dữ liệu đầu vào không hợp lệ")
        return None

    if isinstance(data, pd.DataFrame):
        data_values = data.values
        n_features = data.shape[1]
    else:
        data_values = data
        n_features = data.shape[1]

    tscv = TimeSeriesSplit(n_splits=3)
    scores = []

    for lag in range(1, max_lag + 1):
        if verbose:
            print(f"⏳ Đang kiểm tra độ trễ {lag}/{max_lag}...")

        try:
            X, y = create_lagged_dataset(data_values, lag)
            if len(X) < 10:
                continue

            fold_errors = []

            for train_idx, val_idx in tscv.split(X):
                tf.keras.backend.clear_session()

                model = Sequential([
                    LSTM(64, activation='tanh', input_shape=(lag, n_features)),
                    Dense(n_features)
                ])

                model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
                early_stop = EarlyStopping(
                    monitor='val_loss', patience=5, restore_best_weights=True
                )

                model.fit(
                    X[train_idx], y[train_idx],
                    validation_data=(X[val_idx], y[val_idx]),
                    epochs=100,
                    batch_size=32,
                    verbose=0,
                    callbacks=[early_stop],
                    shuffle=False
                )

                y_pred = model.predict(X[val_idx], verbose=0)
                rmse = np.sqrt(mean_squared_error(y[val_idx], y_pred))
                fold_errors.append(rmse)

            if fold_errors:
                avg_score = np.mean(fold_errors)
                scores.append((lag, avg_score))
                if verbose:
                    print(f"✅ Độ trễ {lag}: RMSE = {avg_score:.4f}")

        except Exception as e:
            print(f"⚠️ Lỗi ở độ trễ {lag}: {str(e)}")
            continue

    if scores:
        scores.sort(key=lambda x: (x[1], x[0]))  # Ưu tiên RMSE thấp, nếu bằng nhau chọn lag nhỏ
        best_lag = scores[0][0]
        print(f"\n🏁 Độ trễ tối ưu: {best_lag}")
        return best_lag

    print("❌ Không tìm được độ trễ tối ưu")
    return None

    

# ============== CHẠY TOÀN BỘ QUY TRÌNH ==============
if __name__ == "__main__":
    # Tiền xử lý
    df = preprocess_data('NFLX.csv')
    
    # Chuẩn hóa
    data_scaled, scaler = normalize_data(df, method='z-score')  # Có thể đổi sang 'min-max'
    
    # Tìm lag
    best_lag = find_best_lag_with_lstm(data_scaled, max_lag=30, base_seed=12)
    
    # In kết quả cuối cùng
    print(f"\n[KẾT QUẢ] Độ trễ tốt nhất cho mô hình là: {best_lag}")