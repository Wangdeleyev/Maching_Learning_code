"""第 7 页 · 加利福尼亚房价岭回归。"""
from pathlib import Path

from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

folder = Path(__file__).resolve().parents[1] / 'data' / 'sklearn'
data = fetch_california_housing(data_home=folder)
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
y_pred = ridge.predict(X_test)
print('MSE', mean_squared_error(y_test, y_pred))
print('R2', r2_score(y_test, y_pred))
