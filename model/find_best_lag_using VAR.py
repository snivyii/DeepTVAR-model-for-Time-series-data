import pandas as pd
from statsmodels.tsa.api import VAR
import warnings

file_path = 'NFLX.csv'
df = pd.read_csv(file_path, index_col=0, parse_dates=True).dropna()
df[df.columns] = df[df.columns].apply(pd.to_numeric, errors='coerce')
df = df.dropna()
df = df[(df != 0).all(axis=1)]

model = VAR(df)

# Tính toán độ trễ tối ưu với các tiêu chí AIC, BIC, FPE
lag_order = model.select_order(maxlags=15)

# Lấy độ trễ tối ưu dựa trên tiêu chí BIC
optimal_lag_bic = lag_order.bic

print(f"Độ trễ tối ưu (BIC) là: {optimal_lag_bic}")