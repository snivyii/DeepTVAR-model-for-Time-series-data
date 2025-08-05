import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.stattools import adfuller

# ==== Đọc và chuẩn bị dữ liệu ====
file_path = 'powerconsumption.csv'
df = pd.read_csv(file_path, index_col=0, parse_dates=True)

# chuyển các giá trị không hợp lệ thành NaN, sau đó loại bỏ các dòng có NaN
df[df.columns] = df[df.columns].apply(pd.to_numeric, errors='coerce')
df = df.dropna()

# loại bỏ các dòng có giá trị bằng 0 ở bất kỳ cột nào (có thể điều chỉnh nếu muốn giữ lại các cột như 'Volume')
df = df[(df != 0).all(axis=1)]

# xử lý outliers bằng z-score (loại bỏ các giá trị có z-score > 3 hoặc < -3)
z_scores = np.abs(stats.zscore(df.select_dtypes(include=[np.number])))
df = df[(z_scores < 3).all(axis=1)]

# làm mượt dữ liệu (ví dụ dùng rolling mean)
# rolling window = 3 ngày, có thể điều chỉnh tùy độ nhiễu
df_smooth = df.rolling(window=3, min_periods=1).mean()

# cập nhật lại df đã được xử lý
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

# ==== Chuẩn hóa dữ liệu ====
scaler = StandardScaler()
data_scaled = scaler.fit_transform(df)

# ==== Tạo dữ liệu dạng supervised ====
def create_lagged_data(data, lags=4):
    X, y = [], []
    for t in range(lags, len(data)):
        X.append(data[t-lags:t])
        y.append(data[t])
    return np.array(X), np.array(y)

lags = 28 # Bậc của mô hình VAR
X, y = create_lagged_data(data_scaled, lags=lags)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# ==== Chuyển sang Tensor ====
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32)

train_ds = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

# ==== Xây dựng mô hình TVVAR-LSTM ====
class TVVAR_LSTM(nn.Module):
    def __init__(self, input_size, output_size, hidden_size=64, num_layers=1):
        super(TVVAR_LSTM, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM để học các đặc trưng thời gian
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        
        # Layer để sinh ma trận A(t) từ hidden state của LSTM
        self.A_matrix_layer = nn.Linear(hidden_size, output_size * output_size * lags)
        
        # Layer bias
        self.bias_layer = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # LSTM để học đặc trưng thời gian
        lstm_out, _ = self.lstm(x)
        lstm_features = lstm_out[:, -1, :]  # Lấy hidden state cuối cùng
        
        # Tạo ma trận A(t) từ LSTM output
        A_flat = self.A_matrix_layer(lstm_features)
        A_matrices = A_flat.view(batch_size, self.output_size, self.output_size * lags)
        
        # Tạo bias
        bias = self.bias_layer(lstm_features)
        
        # Reshape input để tính toán
        x_reshaped = x.view(batch_size, -1)  # [batch_size, input_size * lags]
        
        # Tính toán dự đoán: y(t) = A(t) * x(t) + bias
        y_pred = torch.bmm(A_matrices, x_reshaped.unsqueeze(2)).squeeze(2) + bias
        
        return y_pred

# Khởi tạo mô hình
n_features = X.shape[2]  # Số lượng biến trong chuỗi thời gian
model = TVVAR_LSTM(input_size=n_features, 
                  output_size=n_features, 
                  hidden_size=64, 
                  num_layers=1)

# ==== Huấn luyện mô hình ====
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
epochs = 100

train_losses = []
test_losses = []

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    train_losses.append(total_loss / len(train_loader))
    
    # Đánh giá trên tập test
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test_t)
        test_loss = criterion(test_preds, y_test_t)
        test_losses.append(test_loss.item())
    
    print(f'Epoch {epoch+1}/{epochs}, Train Loss: {train_losses[-1]:.4f}, Test Loss: {test_losses[-1]:.4f}')


# ==== Dự báo trên tập test ====
model.eval()
with torch.no_grad():
    y_pred_test = model(X_test_t).numpy()

# Đưa dữ liệu về scale ban đầu
y_pred_inv = scaler.inverse_transform(y_pred_test)
y_test_inv = scaler.inverse_transform(y_test)

# ==== Tính các độ đo đánh giá ====
mae = mean_absolute_error(y_test_inv, y_pred_inv)
rmse = mean_squared_error(y_test_inv, y_pred_inv, squared=False)

def mean_absolute_percentage_error(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) # Thêm 1e-10 để tránh chia cho 0

mape = mean_absolute_percentage_error(y_test_inv, y_pred_inv)
cv_rmse = np.std(y_test_inv - y_pred_inv) / np.mean(y_test_inv)

print(f'MAE: {mae:.4f}')
print(f'RMSE: {rmse:.4f}')
print(f'MAPE: {mape:.4f}')
print(f'CV(RMSE): {cv_rmse:.4f}')

# ==== Tính MSE cho từng biến ====
print("\nMSE cho từng biến:")
for i, col in enumerate(df.columns):
    mse_i = mean_squared_error(y_test_inv[:, i], y_pred_inv[:, i])
    print(f"{col}: {mse_i:.4f}")

# ==== Vẽ kết quả cho từng biến ====
cols = df.columns.tolist()
for i, col in enumerate(cols):
    plt.figure(figsize=(12, 5))
    plt.plot(df.index[-len(y_test):], y_test_inv[:, i], label='Actual')
    plt.plot(df.index[-len(y_test):], y_pred_inv[:, i], label='TVVAR-LSTM Predicted')
    plt.title(f'TVVAR-LSTM Forecast vs Actual - {col}')
    plt.xlabel('Date')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()