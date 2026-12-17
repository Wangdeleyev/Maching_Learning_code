"""第 7 页 · Lasso 特征选择与普通线性回归对比。"""
import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_regression(n_samples=100, n_features=80, noise=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=20, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred1 = lr.predict(X_test)

lasso = Lasso(alpha=1.0, max_iter=10000)
lasso.fit(X_train, y_train)
y_pred2 = lasso.predict(X_test)

# 用非零系数对应的列筛选原始特征
selected = np.where(lasso.coef_ != 0)[0]
X_new = X[:, selected]
print('选中的特征', selected)
print('特征数量', len(selected))
print('筛选后的数据形状', X_new.shape)

print('线性回归 MSE', mean_squared_error(y_test, y_pred1))
print('线性回归 R2', r2_score(y_test, y_pred1))
print('Lasso 回归 MSE', mean_squared_error(y_test, y_pred2))
print('Lasso 回归 R2', r2_score(y_test, y_pred2))
