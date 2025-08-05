import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.stattools import adfuller

# ==== Đọc và chuẩn bị dữ liệu ====
file_path = 'wind_dataset.csv'
df = pd.read_csv(file_path, index_col=0, parse_dates=True).dropna()
df[df.columns] = df[df.columns].apply(pd.to_numeric, errors='coerce')
df = df.dropna()
df = df[(df != 0).all(axis=1)]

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
def create_lagged_data(data, lags=2):
    X, y = [], []
    for t in range(lags, len(data)):
        X.append(data[t-lags:t])
        y.append(data[t])
    return np.array(X), np.array(y)

lags = 2
X, y = create_lagged_data(data_scaled, lags=lags)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# ==== Chuyển sang Tensor ====
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32)

train_ds = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

# ==== Lớp TVVAR với MLP ====
class TVVAR(nn.Module):
    def __init__(self, input_size, output_size, hidden_dim=32):
        super(TVVAR, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_size * output_size)
        self.fc_bias = nn.Linear(input_size, output_size)

    def forward(self, x, prev_state):
        hidden = self.relu(self.fc1(x))
        lambda_t = self.fc2(hidden).view(-1, prev_state.shape[1], prev_state.shape[1])
        bias_t = self.fc_bias(x)
        return torch.bmm(lambda_t, prev_state.unsqueeze(2)).squeeze(2) + bias_t

# ==== Mô hình DeepTVAR ====
class DeepTVAR(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super(DeepTVAR, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.tvvar = TVVAR(hidden_size, output_size)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_out = lstm_out[:, -1, :]
        y_pred = self.tvvar(lstm_out, x[:, -1, :])
        return y_pred

model = DeepTVAR(input_size=X.shape[2], hidden_size=64, output_size=y.shape[1])

# ==== Huấn luyện mô hình ====
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
epochs = 50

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
    print(f'Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}')

# ==== Dự báo trên tập test ====
model.eval()
with torch.no_grad():
    y_pred_test = model(X_test_t).numpy()

# ==== Đưa dữ liệu dự báo về scale ban đầu ====
y_pred_inv = y_pred_test * scaler.scale_ + scaler.mean_
y_test_inv = y_test * scaler.scale_ + scaler.mean_

# ==== Tính các độ đo đánh giá ====
mae = mean_absolute_error(y_test_inv, y_pred_inv)
rmse = mean_squared_error(y_test_inv, y_pred_inv, squared=False)

def mean_absolute_percentage_error(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true))

mape = mean_absolute_percentage_error(y_test_inv, y_pred_inv)
cv_rmse = np.std(y_test_inv - y_pred_inv) / np.mean(y_test_inv)

print(f'MAE: {mae:.4f}')
print(f'RMSE: {rmse:.4f}')
print(f'MAPE: {mape:.4f}')
print(f'CV(RMSE): {cv_rmse:.4f}')

# ==== Vẽ kết quả ====
cols = df.columns.tolist()
for i, col in enumerate(cols):
    plt.figure(figsize=(12, 5))
    plt.plot(df.index[-len(y_pred_test):], y_test_inv[:, i], label='Actual')
    plt.plot(df.index[-len(y_pred_test):], y_pred_inv[:, i], label='DeepTVAR Predicted')
    plt.title(f'DeepTVAR Forecast vs Actual - {col}')
    plt.xlabel('Date')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
