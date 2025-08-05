import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller

# ==================== 1. Đọc và tiền xử lý dữ liệu ====================
file_path = 'NFLX.csv'
df = pd.read_csv(file_path, index_col=0, parse_dates=True).dropna()
df = df[(df != 0).all(axis=1)]

# Kiểm tra tính dừng
def check_stationarity_and_diff(data):
    for col in data.columns:
        adf_result = adfuller(data[col].dropna())
        if adf_result[1] > 0.05:
            data[col] = data[col].diff().dropna()
    return data.dropna()

df = check_stationarity_and_diff(df)

# Chuẩn hóa dữ liệu
scaler = StandardScaler()
data_scaled = scaler.fit_transform(df)
data_scaled = pd.DataFrame(data_scaled, columns=df.columns)

# ==================== 2. Tạo Time Features ====================
def create_time_features(length):
    t = np.arange(length)
    return np.column_stack([
        t / length,
        (t**2) / (length**2),
        (t**3) / (length**3),
        1/(t+1e-6),
        1/((t+1e-6)**2),
        1/((t+1e-6)**3)
    ]).astype(np.float32)

time_features = create_time_features(len(data_scaled))

# ==================== 3. Chuẩn bị DataLoader ====================
sequence_length = 24  # Độ dài cửa sổ thời gian
X, y = [], []

for i in range(len(data_scaled) - sequence_length):
    X.append(time_features[i:i+sequence_length])
    y.append(data_scaled.iloc[i+sequence_length].values)

X = torch.tensor(np.array(X))
y = torch.tensor(np.array(y)).float()

dataset = TensorDataset(X, y)
train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

# ==================== 4. Định nghĩa mô hình DeepTVAR ====================
class DeepTVAR(nn.Module):
    def __init__(self, input_size, hidden_dim, output_size, order):
        super().__init__()
        self.order = order
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_dim,
            batch_first=True
        )
        self.A_layer = nn.Linear(hidden_dim, output_size * output_size * order)
        self.Sigma_layer = nn.Linear(hidden_dim, output_size * (output_size + 1) // 2)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_dim)
        A_params = self.A_layer(lstm_out)  # (batch, seq_len, m*m*order)
        Sigma_params = self.Sigma_layer(lstm_out)  # (batch, seq_len, m(m+1)/2)
        return A_params, Sigma_params

# Tham số mô hình
m = data_scaled.shape[1]
model = DeepTVAR(
    input_size=6, 
    hidden_dim=64,
    output_size=m,
    order=2
)

# ==================== 5. Hàm mất mát tối ưu ====================
def negative_log_likelihood(y_true, A_params, Sigma_params):
    batch_size, seq_len = y_true.shape[:2]
    total_loss = 0.0
    count = 0  # Đếm số bước hợp lệ
    
    for t in range(seq_len):
        if t < model.order:
            continue  # Bỏ qua vì chưa đủ lag
        
        A_t = A_params[:, t].view(batch_size, m, m * model.order)
        
        # Xây dựng ma trận hiệp phương sai
        L = torch.zeros(batch_size, m, m, device=y_true.device)
        tril_indices = torch.tril_indices(row=m, col=m, offset=0)
        for b in range(batch_size):
            L[b, tril_indices[0], tril_indices[1]] = Sigma_params[b, t]
        Sigma = torch.bmm(L, L.transpose(1, 2))
        
        # Lấy dữ liệu lag
        lagged = y_true[:, t - model.order:t].flatten(start_dim=1).unsqueeze(-1)
        
        # Dự đoán và residual
        pred = torch.bmm(A_t, lagged).squeeze(-1)
        residual = y_true[:, t] - pred
        
        # Tính log-likelihood
        log_det = torch.logdet(Sigma + 1e-6 * torch.eye(m, device=y_true.device))
        inv_Sigma = torch.inverse(Sigma + 1e-6 * torch.eye(m, device=y_true.device))
        quad_form = torch.bmm(residual.unsqueeze(1), torch.bmm(inv_Sigma, residual.unsqueeze(-1))).squeeze()
        
        total_loss += 0.5 * (log_det + quad_form).mean()
        count += 1
    
    return total_loss / count


# ==================== 6. Huấn luyện mô hình ====================
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(100):
    epoch_loss = 0.0
    for X_batch, y_batch in train_loader:
        A_params, Sigma_params = model(X_batch)
        loss = negative_log_likelihood(y_batch.unsqueeze(1), A_params, Sigma_params)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
    
    print(f"Epoch {epoch+1}, Loss: {epoch_loss/len(train_loader):.4f}")

# ==================== 7. Dự báo và đánh giá ====================
def forecast(model, initial_data, steps):
    model.eval()
    predictions = []
    current_seq = initial_data.clone()
    
    with torch.no_grad():
        for _ in range(steps):
            A_params, Sigma_params = model(current_seq)
            last_A = A_params[:, -1].view(1, m, m*model.order)
            last_lagged = current_seq[:, -model.order:].flatten().unsqueeze(0).unsqueeze(-1)
            next_pred = torch.bmm(last_A, last_lagged).squeeze().numpy()
            predictions.append(next_pred)
            
            # Cập nhật sequence
            new_time_feat = create_time_features(current_seq.shape[1] + 1)[-1:]
            new_seq = torch.cat([
                current_seq[:, 1:], 
                torch.cat([torch.tensor(new_time_feat), torch.tensor(next_pred).unsqueeze(0)], dim=1)
            ], dim=1)
            current_seq = new_seq
    
    return np.array(predictions)

# Tạo dự báo
test_steps = len(data_scaled) - sequence_length
initial_data = X[0].unsqueeze(0)
predictions = forecast(model, initial_data, test_steps)

# Inverse scaling
predictions = scaler.inverse_transform(predictions)
actual = scaler.inverse_transform(data_scaled.values[sequence_length:])

# Tính toán metrics
mae = np.mean(np.abs(predictions - actual))
rmse = np.sqrt(np.mean((predictions - actual)**2))
mape = np.mean(np.abs((predictions - actual) / (actual + 1e-6)))
cv_rmse = rmse / np.mean(actual)

print(f"\nĐánh giá hiệu quả:")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAPE: {mape:.2f}%")
print(f"CV(RMSE): {cv_rmse:.4f}")